"""Admission to a straight traffic lane from a stopped passenger pull-in."""

import math
from collections import deque
from dataclasses import dataclass

LAUNCH_S = 1.4
ROLL_DELAY = 0.35
ROLL_ACCEL = 2.0
ROLL_SPEED = 3.4
ROLL_COMMAND = 4.2


@dataclass(frozen=True)
class MergeGap:
    reason: str
    horizon: float
    front_margin: float | None
    rear_margin: float | None
    # True when another vehicle is passing or closing from behind.
    moving: bool
    rear_speed: float | None = None


def launch_envelope(distance, velocity=0.0, elapsed=0.0):
    """Time to cover distance and worst rear closure under a bounded launch.

    The simulated vehicle coasts during actuation delay, then accelerates
    to a conservative along-lane speed. The follower keeps its measured
    speed plus a reserve. Test the speed match as well as both endpoints.
    """
    v = min(ROLL_SPEED, max(0.0, velocity))
    delay = max(0.0, ROLL_DELAY - elapsed)
    if v:
        delay = min(delay, distance / v)
    left = max(0, distance - delay * v)
    peak = min(ROLL_SPEED, math.sqrt(v * v + 2 * ROLL_ACCEL * left))
    ramp = (peak - v) / ROLL_ACCEL
    coast = max(0, left - (v + peak) * ramp / 2) / ROLL_SPEED
    horizon = delay + ramp + coast

    def closure(speed):
        dt = min(ramp, max(0, speed - v) / ROLL_ACCEL)
        loss = (speed - v) * (delay + dt) - ROLL_ACCEL * dt**2 / 2
        return max(0, loss, speed * horizon - distance)

    return horizon, closure


def assess_merge(
    road_point, position, yaw, body, boxes, distance, cap, *, rolling_speed=None, elapsed=0.0
):
    """Check the space between projected bumpers over the return, in metres.

    Boxes are observed world (x, y, heading, half length, half width, vx, vy).
    Reserve space for the leader to stop immediately. For following traffic
    extrapolate observed speed. Ego waits through launch, then advances at a
    conservative tracking speed. The smallest clearance on each linear segment
    occurs at one of its ends. Separate collision checks still run in motion.
    """
    rolling = rolling_speed is not None
    if not (distance > 0 and cap > 0 and math.isfinite(distance + cap)) or (
        rolling and (cap < ROLL_COMMAND or not math.isfinite(rolling_speed) or rolling_speed < 0)
    ):
        return MergeGap("merge_unavailable", 0, None, None, False)
    angle = math.radians(road_point[3])
    c, s = math.cos(angle), math.sin(angle)
    ox, oy, _, hl, hw = body
    advance = ox * math.cos(yaw - angle) - oy * math.sin(yaw - angle)
    ego = math.hypot(hl, hw)
    launch = LAUNCH_S
    horizon = launch + distance / (0.67 * min(cap, 2.0))
    if rolling:
        horizon, closure = launch_envelope(distance, rolling_speed, elapsed)
    front = rear = math.inf
    moving = False
    rear_speed = None
    for x, y, a, length, width, vx, vy in boxes:
        if not all(math.isfinite(v) for v in (x, y, a, length, width, vx, vy)):
            return MergeGap("merge_unavailable", horizon, None, None, False)
        ca, sa = abs(math.cos(a - angle)), abs(math.sin(a - angle))
        across = (y - road_point[1]) * c - (x - road_point[0]) * s
        if abs(across) > road_point[7] / 2 + width * ca + length * sa:
            continue
        along = (x - position[0]) * c + (y - position[1]) * s - advance
        speed = vx * c + vy * s
        gap = abs(along) - ego - length * ca - width * sa
        if along >= 0:
            stop = ROLL_COMMAND**2 / 5 + 0.25 * ROLL_COMMAND if rolling else 0
            front = min(front, gap - distance - 2 - stop + min(0, speed) * horizon)
        else:
            closing = max(0, speed)
            consumption = max(closing * launch, closing * horizon - distance)
            if rolling:
                closing += 0.5
                consumption = closure(closing)
            margin = gap - consumption - 2 - 0.8 * closing
            if margin < rear:
                rear, rear_speed = margin, float(closing)
        moving |= speed > 0.3
    reason = "short_rear_gap" if rear < 0 else "short_front_gap" if front < 0 else "gap_available"
    return MergeGap(
        reason,
        horizon,
        None if math.isinf(front) else float(front),
        None if math.isinf(rear) else float(rear),
        bool(moving),
        rear_speed,
    )


class MergeGate:
    """Require consecutive fresh approvals before entering moving traffic."""

    def __init__(self):
        self.since = self.last = None
        self.traffic = False
        self.history = deque()
        self.shrinking = False

    def allow(self, now, gap, clear, *, launch=LAUNCH_S):
        self.traffic |= gap.moving
        if self.last is None or not 0 < now - self.last <= 0.11:
            self.since = None
            self.history.clear()
        self.last = now
        self.shrinking = False
        if gap.rear_speed is None:
            self.history.clear()
        else:
            # Extrapolate only the loss of reserve beyond the expected
            # approach at steady speed. Reject a transient opening if this
            # loss would consume the margin within the launch interval.
            self.history.append((now, gap.rear_margin))
            while now - self.history[0][0] > 0.35 + 1e-8:
                self.history.popleft()
            t, margin = self.history[0]
            if now - t >= 0.25 and gap.rear_margin >= 0:
                excess = (margin - gap.rear_margin) / (now - t) - gap.rear_speed
                self.shrinking = gap.rear_margin < excess * launch
        if not clear or gap.reason != "gap_available" or self.shrinking:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return not self.traffic or now - self.since >= 0.35 - 1e-8
