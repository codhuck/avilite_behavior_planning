"""Route-relative restrictions for offline shuttle behavior evaluation."""

import math
from dataclasses import dataclass

from .behavior_policy import BehaviorAction, BehaviorDecision


@dataclass(frozen=True)
class Approach:
    """Signed distance to the target, positive upstream, with a route-relative offset."""

    distance: float
    lateral: float
    heading_error: float

    def valid(self) -> bool:
        return all(math.isfinite(v) for v in (self.distance, self.lateral, self.heading_error))

    def matches(self, half_width: float) -> bool:
        return (
            self.valid()
            and abs(self.lateral) <= half_width
            and math.cos(self.heading_error) >= math.cos(math.radians(45))
        )


@dataclass(frozen=True)
class Restriction:
    """A stop target can be active before the vehicle needs to yield or wait."""

    reason: str
    distance: float
    action: BehaviorAction | None = None
    assistance: bool = False


def apply_restrictions(
    decision: BehaviorDecision, restrictions: list[Restriction]
) -> BehaviorDecision:
    """Never lift a sensor hold or replace an existing wait/yield with motion."""
    if decision.action in (BehaviorAction.WAIT, BehaviorAction.YIELD):
        return decision
    active = [r for r in restrictions if r.action is not None]
    if not active:
        return decision
    nearest = min(active, key=lambda r: r.distance)
    return BehaviorDecision(nearest.action, nearest.reason)


class ServiceStop:
    """One requested visit. Count only uninterrupted, stationary observations in the bay."""

    def __init__(self, tolerance: float, dwell: float, half_width: float):
        if not all(math.isfinite(v) and v > 0 for v in (tolerance, dwell, half_width)):
            raise ValueError("Invalid service stop")
        self.tolerance = tolerance
        self.dwell = dwell
        self.half_width = half_width
        self.served = False
        self.missed = False
        self.since = None
        self.last = None

    def update(
        self, now: float, pose: Approach | None, speed: float, braking: float
    ) -> Restriction | None:
        if self.served or self.missed:
            return None
        if self.last is not None and not 0 < now - self.last <= 0.15:
            self.since = None
        if (
            pose is None
            or not pose.valid()
            or not all(math.isfinite(v) and v >= 0 for v in (speed, braking))
            or not math.isfinite(now)
            or (self.last is not None and now <= self.last)
        ):
            self.since = None
            return Restriction("service_unobserved", 0, BehaviorAction.WAIT)
        self.last = now
        if not pose.matches(self.half_width):
            self.since = None
            return None
        d = pose.distance
        if d < -self.tolerance:
            self.missed = True
            self.since = None
            return None
        if abs(d) <= self.tolerance and speed < 0.1:
            if self.since is None:
                self.since = now
            if now - self.since >= self.dwell:
                self.served = True
                return None
            return Restriction("service_dwell", d, BehaviorAction.WAIT)
        self.since = None
        action = BehaviorAction.WAIT if d <= braking + self.tolerance else None
        return Restriction("service_stop", d, action)


class PriorityZone:
    """Distinguish a downstream stop target from an immediate hold at a conflict."""

    def __init__(self, name: str, half_width: float, downstream: float):
        if not all(math.isfinite(v) and v > 0 for v in (half_width, downstream)):
            raise ValueError("Invalid conflict zone")
        self.name = name
        self.half_width = half_width
        self.downstream = downstream
        self.unknown_since = None
        self.last = None

    def update(
        self, now: float, pose: Approach | None, status: str, braking: float
    ) -> Restriction | None:
        if (
            pose is None
            or not pose.valid()
            or not math.isfinite(now)
            or not math.isfinite(braking)
            or braking < 0
            or (self.last is not None and now <= self.last)
        ):
            return Restriction(f"{self.name}_unobserved", 0, BehaviorAction.WAIT)
        # Missing observations must not postpone escalation indefinitely. Only
        # the evidence guard needs a new run of clear frames after a gap.
        self.last = now
        d = pose.distance
        if not pose.matches(self.half_width) or d < -self.downstream or status == "clear":
            self.unknown_since = None
            return None
        hold = d <= braking + 1.0
        if status != "occupied":
            status = "unknown"
        if hold and status == "unknown":
            if self.unknown_since is None:
                self.unknown_since = now
        else:
            self.unknown_since = None
        return Restriction(
            f"{self.name}_{status}",
            d,
            BehaviorAction.YIELD if hold else None,
            self.unknown_since is not None and (d <= 0 or now - self.unknown_since >= 3.0),
        )
