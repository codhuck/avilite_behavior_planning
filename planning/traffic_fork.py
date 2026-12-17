"""A stopped road choice and a deadline monitor for surveyed low-speed routes."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoadChoice:
    road: str
    reason: str
    main_eta: float | None
    branch_eta: float


class TravelProfile:
    """Forecast travel time from local curvature, cruise speed and terminal braking.

    This is a schedule estimate, separate from the motion admission checks.
    A 0.7 s allowance represents launch, controller lag and the stopped handshake.
    """

    def __init__(self, path):
        points = np.asarray(path, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected a finite surveyed path")
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.min(length) < 1e-5 or np.max(length) > 0.5:
            raise ValueError("Route samples must be distinct and at most 0.5 m apart")
        self.arc = np.r_[0.0, np.cumsum(length)]
        dx, dy = np.gradient(points, self.arc, axis=0).T
        heading = np.unwrap(np.arctan2(dy, dx))
        curvature = np.abs(np.gradient(heading, self.arc))
        velocity = np.minimum(3.0, np.sqrt(0.5 / np.maximum(1e-6, curvature)))
        # Integrate to the brake trigger using the same endpoint envelope
        # as the local planner. The final stopped dwell is part of the allowance.
        left = self.arc[-1] - self.arc[:-1]
        distance = np.minimum(length, np.maximum(0.0, left - 0.68))
        brake = np.sqrt(0.8**2 + 2 * np.maximum(0.0, left - 0.15)) - 0.8
        duration = distance / np.maximum(0.05, np.minimum(velocity[:-1], brake))
        self.times = np.r_[np.cumsum(duration[::-1])[::-1], 0.0]

    def duration(self, progress):
        if not math.isfinite(progress) or not 0 <= progress <= self.arc[-1] + 1e-6:
            raise ValueError("Invalid progress")
        return float(np.interp(progress, self.arc, self.times)) + 0.7


def choose_road(
    tracks,
    side,
    clear,
    certified,
    elapsed,
    remaining,
    branch_duration,
    deadline=None,
    mode="adaptive",
):
    """ETA is a scheduling heuristic. Neither the timer nor an ETA grants clearance."""
    if mode not in ("adaptive", "main", "branch") or side not in (-1, 1):
        raise ValueError("Unknown policy or traffic side")
    times = (elapsed, remaining, branch_duration)
    if deadline is not None:
        times += (deadline,)
    if not all(math.isfinite(x) and x >= 0 for x in times):
        raise ValueError("Invalid distance or time")
    # Account for a stopped handover, launch and the terminal stop.
    branch_eta = elapsed + branch_duration
    main_eta = elapsed + remaining / 3 + 3.4
    leaders = [t for t in tracks if t["lane"] * side > 0]
    if len(leaders) != 1:
        return RoadChoice("main", "ambiguous_lead", None, branch_eta)
    t = leaders[0]
    if not (
        t["age"] == 0
        and t["hits"] >= 6
        and 0 <= t["sigma"] <= 0.2
        and -0.12 <= t["speed"] <= 3.5
        and math.isfinite(t["position"])
    ):
        return RoadChoice("main", "uncertain_lead", None, branch_eta)
    if t["speed"] <= 0.15:
        main_eta = None
    else:
        # Leader must clear the last potential conflict before the final
        # ~21 m of the bend. No departure time or future motion is available.
        main_eta = max(main_eta, elapsed + max(0, 22 - t["position"]) / t["speed"] + 21 / 3 + 1)

    def main(reason):
        return RoadChoice("main", reason, main_eta, branch_eta)

    if mode == "main":
        return main("fixed_main")
    if not certified:
        return main("geometry")
    if not clear:
        return main("entry_unconfirmed")
    if mode == "branch":
        return RoadChoice("branch", "fixed_if_clear", main_eta, branch_eta)
    if deadline is not None and main_eta is not None and main_eta <= deadline:
        return main("main_on_schedule")
    if main_eta is not None and branch_eta + 0.25 >= main_eta:
        return main("no_time_gain")
    reason = "deadline_risk"
    if deadline is None:
        reason = "stopped_lead" if main_eta is None else "shorter_eta"
    return RoadChoice("branch", reason, main_eta, branch_eta)


def schedule_risk(choice, branch, deadline):
    """Unknown clearance time means risk, not impossibility."""
    if deadline is None:
        return False
    eta = choice.branch_eta if branch else choice.main_eta
    return eta is None or eta > deadline


def deadline_missed(now, position, goal, deadline, cap=3.0, tolerance=0.8):
    """A one-sided certificate using only current pose and maximum speed."""
    if deadline is None:
        return False
    if not (
        len(position) == len(goal) == 2
        and all(math.isfinite(v) for v in (*position, *goal, now, deadline, cap, tolerance))
        and cap > 0
        and min(now, deadline, tolerance) >= 0
    ):
        raise ValueError("Invalid time, pose or speed cap")
    return now + max(0.0, math.dist(position, goal) - tolerance) / cap > deadline + 1e-6


def lane_margin(points, gate, tracks):
    """Worst route clearance to the two forward sweeps, including tracking error."""
    path = np.asarray(points)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        return None
    uv = (path - gate.center) @ gate.axes
    padding = np.linalg.norm(np.diff(uv, axis=0), axis=1).max() / 2
    if (
        not np.isfinite(uv).all()
        or padding > 0.25
        or len(tracks) != 2
        or len({t["id"] for t in tracks}) != 2
        or {t["lane"] for t in tracks} != {-3.25, 3.25}
    ):
        return None
    margins = []
    for t in tracks:
        if not (
            t["age"] == 0
            and t["hits"] >= 6
            and 0 <= t["sigma"] <= 0.2
            and -0.12 <= t["speed"] <= 3.5
            and 0 < t["length"] <= 4.5
            and math.isfinite(t["position"])
        ):
            return None
        rear = t["position"] - max(4.0, t["length"]) / 2 - 2 * t["sigma"]
        d = np.hypot(np.maximum(0, rear - uv[:, 0]), np.maximum(0, abs(uv[:, 1] - t["lane"]) - 1.1))
        margins.append(float(d.min() - math.hypot(2, 1) - 0.5 - padding))
    return min(margins)
