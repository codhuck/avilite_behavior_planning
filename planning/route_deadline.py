"""Optional scheduling of an already admissible forward gap."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LaunchDecision:
    stamp: float
    remaining: float
    travel_seconds: float
    slack: float
    gap_margin: float | None
    reason: str

    @property
    def launch(self) -> bool:
        return self.reason in {"recover", "limited_time", "closing_gap", "wait_limit"}


def schedule_launch(
    *,
    stamp: float,
    deadline: float,
    distance: float,
    speed: float,
    gap_margin: float | None,
    stable_seconds: float,
    recovering: bool,
) -> LaunchDecision:
    """Budget discretionary waiting only. Never grant motion permission here."""
    if not all(math.isfinite(x) for x in (stamp, deadline, distance, speed, stable_seconds)) or (
        distance < 0
        or speed <= 0
        or deadline <= 0
        or stable_seconds < 0
        or (gap_margin is not None and (not math.isfinite(gap_margin) or gap_margin <= 0))
    ):
        raise ValueError("Expected a finite mission and an open gap")
    remaining = deadline - stamp
    # Nominal arrival includes launch and settling. This is a scheduling
    # estimate, not the conservative occupancy bound used by the gap guard.
    travel = distance / speed + 3.0
    slack = remaining - travel
    # Reserve one interruption and a second launch before spending time waiting.
    reserve = 5.0 + 1.5 + 0.8 + speed / 2
    if recovering:
        reason = "recover"
    elif remaining < distance / speed:
        reason = "insufficient_time"
    elif slack <= reserve:
        reason = "limited_time"
    elif gap_margin is not None and gap_margin <= 2.0:
        reason = "closing_gap"
    elif stable_seconds >= travel:
        reason = "wait_limit"
    else:
        reason = "observe_blocker"
    return LaunchDecision(stamp, remaining, travel, slack, gap_margin, reason)
