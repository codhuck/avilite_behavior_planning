"""Short-horizon conflict review for forward maneuvers on surveyed roads."""

from dataclasses import dataclass

import numpy as np

from .behavior_policy import BehaviorAction, BehaviorDecision


@dataclass(frozen=True)
class Conflict:
    key: int
    seconds: float
    vx: float
    vy: float


def forecast(pose, lateral, target, tracks, now, horizon=4.0):
    """Compare simultaneous swept bounds over each 100 ms interval.

    Coordinates are road station and lateral offset. Forecast motion of
    measured returns, not privileged actor centers. This supplements the
    occupancy and braking tests for fixed obstructions.
    """
    s, d, yaw, v = pose
    t = np.linspace(0, horizon, int(np.ceil(horizon * 10)) + 1)
    # Allow for starting from rest and for steering into the next lane.
    a = 3.5 if target >= v else -4.0
    ramp = np.minimum(t, (target - v) / a)
    x = s + v * ramp + 0.5 * a * ramp**2 + target * (t - ramp)
    y = np.array([lateral(value) for value in x], dtype=float)
    y += (d - y[0]) * np.clip(1 - (x - s) / 6, 0, 1)
    heading = np.arctan2(np.diff(y), np.diff(x))
    heading[0] = yaw
    # Rotated ego rectangle with a margin for tracking error.
    side = 1.14 + 1.95 * np.abs(np.sin(heading))
    best = None
    changing = abs(y[-1] - d) > 0.2
    for o in tracks:
        age = now - o.stamp
        if not 0 <= age <= 0.65:
            continue
        vx, vy = o.vx, o.vy
        if abs(vy) < 0.38:
            vy = 0.0
        if abs(vx) < 0.65:
            vx = 0.0
        # During a lane change also guard fixed obstacles between lane centres.
        fixed = vx == vy == 0
        if fixed and (not changing or abs(o.y - d) > 6):
            continue
        if o.x + o.half_x < s - 2.5 and vx <= v:
            continue
        if o.x + min(0, vx) * (horizon + age) > x[-1] + 6:
            continue
        if min(abs(o.y - d), abs(o.y - y[-1])) > 9 and abs(vy) < 0.8:
            continue
        # A crossing vehicle can accelerate out of a slow turn. Check the
        # measured motion and a bounded faster crossing at the same time.
        crossing = abs(vy) > 0.8 and abs(vy) > abs(vx)
        # An approaching road user already encroaching on the lane can
        # turn across it even if the measured lateral speed is small.
        # A slow oncoming vehicle can begin turning before the short track
        # provides a stable lateral velocity. Reserve extra space when its
        # centre has already drifted inside the opposing lane centreline.
        turning = (
            -6.0 <= vx < -1.3
            and abs(o.y - d) < 3.4
            and abs(o.y - d) - o.half_y < 2.65
            and o.half_y >= 0.45
        )
        intrusion = (
            vx < -1.3
            and o.x > s
            and abs(o.y - d) < 4.0
            and (turning or vy * (d - o.y) > 0 or abs(o.y - d) - o.half_y < 2.35)
        )
        acceleration = np.sign(d - o.y) * 2.5 if intrusion else np.sign(vy) * 2.5
        for accel in (0.0, acceleration) if crossing or intrusion else (0.0,):
            u = t + age
            ox = o.x + vx * u
            ramp_time = np.minimum(u, 2)
            oy = o.y + vy * u + accel * ramp_time * (u - 0.5 * ramp_time)
            dx = ox - x
            dy = oy - y
            uncertainty = np.minimum(0.0 if fixed else 0.65, 0.16 * u)
            # Projected extents overlap at interval endpoints or in between.
            # Bounding the relative sweep covers pass-through between samples.
            rx = 2.25 + max(o.half_x, 0.4) + uncertainty[1:]
            ry = side + max(o.half_y, 0.35) + uncertainty[1:]
            overlap = (
                (np.minimum(dx[:-1], dx[1:]) <= rx)
                & (np.maximum(dx[:-1], dx[1:]) >= -rx)
                & (np.minimum(dy[:-1], dy[1:]) <= ry)
                & (np.maximum(dy[:-1], dy[1:]) >= -ry)
            )
            idx = np.flatnonzero(overlap)
            if idx.size and (best is None or t[idx[0]] < best.seconds):
                best = Conflict(o.key, float(t[idx[0]]), o.vx, o.vy)
    return best


class PredictiveReview:
    """Veto a moving proposal before committing it. Recheck on every fresh scan."""

    def __init__(self):
        self.paused = False
        self.clear = 0
        self.last = None
        self.suspect = None
        self.count = 0

    def review(self, proposal, conflict, stamp, *, maneuver=True):
        if stamp is None or self.last is None or not 0 < stamp - self.last <= 0.051:
            self.count = 0
            self.clear = 0
        self.last = stamp
        key = conflict.key if conflict is not None else None
        self.count = self.count + 1 if key is not None and self.suspect == key else 1
        self.suspect = key
        if proposal.action in (BehaviorAction.WAIT, BehaviorAction.YIELD):
            self.clear = 0
            return proposal
        if stamp is None:
            return BehaviorDecision(BehaviorAction.WAIT, "observation_unavailable")
        # Only on straight travel, confirm distant warnings for 200 ms.
        # Imminent risks, lateral movement and stops have no debounce.
        if conflict and (maneuver or self.paused or conflict.seconds <= 1.8 or self.count >= 5):
            self.paused = True
            self.clear = 0
            return BehaviorDecision(BehaviorAction.YIELD, "predicted_conflict")
        if self.paused:
            self.clear += 1
            if self.clear < 5:
                return BehaviorDecision(BehaviorAction.WAIT, "confirm_clearance")
            self.paused = False
        return proposal
