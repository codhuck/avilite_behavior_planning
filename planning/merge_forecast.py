"""Estimate the delay at a two-lane return before choosing a bypass.

This forecast only changes the scheduling cost. Execution still checks the
destination lane with fresh scans. All times are relative to this decision.
"""

from dataclasses import dataclass
from math import isfinite

from .fork_selector import Ranking

REAR = 8.0
FRONT = 13.0
APPROACH = 5.0
CLEAR_SCANS = 6

# Free bypass from the previous Town10 calibration (72 m, early start).
# 46 m to the gate took 18.20 s. The remaining 26 m took 11.35 s.
FREE_SPEED = 2.79
LAUNCH_S = 18.20 - 46 / FREE_SPEED
TAIL_S = 11.35
LEAD_LENGTH = 4.0


@dataclass(frozen=True)
class MergeForecast:
    arrival_s: float
    rear_at_gate_m: float
    conflict: bool
    clearance_s: float | None
    delay_s: float | None
    free_branch_s: float
    branch_s: float | None
    road: str


def predict_return(
    ranking: Ranking,
    *,
    rear: float,
    speed: float,
    sigma: float,
    gate: float,
    distance: float,
    budget: float,
    dt: float,
) -> MergeForecast:
    """Project one admitted lead track through the approach and return gate.

    The signed separation is affine over the approach. Its endpoint extrema
    detect overlap even when the lead leaves the window before the gate.
    A stationary obstacle in the window has no predicted clearance time.
    """
    values = (rear, speed, sigma, gate, distance, budget, dt, ranking.wait_s, ranking.main_s)
    if (
        not all(map(isfinite, values))
        or distance < APPROACH
        or dt <= 0
        or sigma < 0
        or ranking.wait_s < 0
        or speed < -0.12
        or speed > 3.5
    ):
        raise ValueError("Invalid merge forecast inputs")
    velocity = speed if speed > 0.15 else 0.0
    arrival = ranking.wait_s + LAUNCH_S + distance / FREE_SPEED
    at_gate = rear + velocity * arrival
    end = at_gate - gate
    start = end + APPROACH * (1 - velocity / FREE_SPEED)
    pad = 2 * sigma
    conflict = min(start, end) <= FRONT + pad and max(start, end) + LEAD_LENGTH >= -REAR - pad
    free = arrival + TAIL_S
    clearance = delay = 0.0
    if conflict:
        if not velocity:
            return MergeForecast(arrival, at_gate, True, None, None, free, None, "main")
        clearance = max(0.0, (gate + FRONT + pad - rear) / velocity)
        hold = max(0.0, clearance + (CLEAR_SCANS - 1) * dt - arrival)
        # Account for the speed lost while yielding. A short wait only
        # costs part of a standing start. Preparation was charged at arrival.
        delay = hold + min(hold, LAUNCH_S)
    branch = free + delay
    turn = ranking.main_s > budget and (branch <= budget or branch + 0.25 < ranking.main_s)
    return MergeForecast(
        arrival, at_gate, conflict, clearance, delay, free, branch, "branch" if turn else "main"
    )
