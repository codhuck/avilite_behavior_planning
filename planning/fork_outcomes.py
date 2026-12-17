"""Read-only outcome forecasts at a stopped fork and on the final approach.

All durations are relative to the current observation, in simulation seconds.
Only the surveyed 3 m/s fork with a 45 second observation horizon is supported.
"""

import math
from dataclasses import dataclass

import numpy as np

from .traffic_fork import choose_road

HORIZON = 45.0
LANDMARKS = (5.0, 2.0, 1.0, 0.68)


@dataclass(frozen=True)
class Interval:
    p10: float
    median: float
    p90: float


def interval(values):
    if not values:
        return None
    return Interval(*map(float, np.quantile(values, (0.1, 0.5, 0.9))))


@dataclass(frozen=True)
class Candidate:
    road: str
    moving: bool
    nominal: float
    clearance: float | None
    ready_in: float


def candidates(tracks, side, clear, certified, remaining, branch_duration, preparation):
    """Use the existing fork's observation checks, without choosing an action."""
    if not math.isfinite(preparation) or preparation < 0:
        raise ValueError("Invalid preparation time")
    pair = choose_road(
        tracks, side, clear, certified, 0.0, remaining, branch_duration, mode="branch"
    )
    if pair.reason in ("ambiguous_lead", "uncertain_lead"):
        return {}
    lead = next(t for t in tracks if t["lane"] * side > 0)
    moving = pair.main_eta is not None
    clearance = None
    if moving:
        clearance = max(0.0, 22 - lead["position"]) / lead["speed"]
    main = Candidate("main", moving, pair.main_eta or remaining / 3 + 3.4, clearance, 0.0)
    options = {"main": main}
    if pair.road == "branch":
        options["branch"] = Candidate(
            "branch", moving, pair.branch_eta + preparation, None, preparation
        )
    return options


@dataclass(frozen=True)
class Observation:
    road: str
    moving: bool
    finish_residual: float | None
    clearance_residual: float | None
    safe: bool


@dataclass(frozen=True)
class Forecast:
    support: int
    finished: int
    finish_s: Interval | None
    p_finish: float
    p_success_by_deadline: float | None
    clearance_s: Interval | None
    p_clear: float | None
    finish_band: tuple[float, float] | None
    clearance_band: tuple[float, float] | None


@dataclass(frozen=True)
class StopSample:
    landmark: float
    distance: float
    speed: float
    rest: float
    complete: float


@dataclass(frozen=True)
class StopForecast:
    support: int
    rest_s: Interval
    complete_s: Interval


class ForkOutcomes:
    """Empirical residuals stratified by action and observed leader motion.

    A failed or timed-out action contributes to probability denominators only.
    The independent road has its own pool, irrespective of the leader's speed.
    """

    def __init__(self, observations, stops, radii=None):
        self.radii = dict(radii or {})
        if any(
            k not in ("finish", "clearance") or not math.isfinite(v) or v < 0
            for k, v in self.radii.items()
        ):
            raise ValueError("Invalid calibration radius")
        self.observations = tuple(observations)
        self.stops = tuple(stops)
        for o in self.observations:
            if o.road not in ("main", "branch") or any(
                v is not None and not math.isfinite(v)
                for v in (o.finish_residual, o.clearance_residual)
            ):
                raise ValueError("Invalid recorded outcome")
        for s in self.stops:
            if s.landmark not in LANDMARKS or not (
                0 <= s.distance <= s.landmark
                and 0 <= s.speed <= 3
                and 0 <= s.rest <= s.complete <= HORIZON
            ):
                raise ValueError("Invalid terminal sample")

    def predict(self, candidate, now, deadline):
        if not 0 <= now <= HORIZON or (deadline is not None and not 0 <= deadline <= HORIZON):
            raise ValueError("Time outside the recording horizon")
        main = candidate.road == "main"
        pool = [
            o
            for o in self.observations
            if o.road == candidate.road and (not main or o.moving == candidate.moving)
        ]
        if not pool:
            return None
        finishes, clearances = [], []
        success = 0
        for o in pool:
            if main and o.clearance_residual is not None:
                release = max(0.0, (candidate.clearance or 0.0) + o.clearance_residual)
                if now + release <= HORIZON + 1e-6:
                    clearances.append(release)
            if o.finish_residual is None:
                continue
            duration = max(candidate.ready_in, candidate.nominal + o.finish_residual)
            if now + duration > HORIZON + 1e-6:
                continue
            finishes.append(duration)
            if deadline is not None and o.safe and now + duration <= deadline + 1e-6:
                success += 1

        # Jeffreys smoothing avoids claiming certainty from tiny control groups.
        def probability(count):
            return (count + 0.5) / (len(pool) + 1)

        def band(key, estimate, minimum=0.0):
            if estimate is None or key not in self.radii:
                return None
            radius = self.radii[key]
            return (
                max(minimum, estimate.median - radius),
                min(HORIZON - now, estimate.median + radius),
            )

        finish, clearance = interval(finishes), interval(clearances)
        return Forecast(
            len(pool),
            len(finishes),
            finish,
            probability(len(finishes)),
            probability(success) if deadline is not None else None,
            clearance,
            probability(len(clearances)) if main else None,
            band("finish", finish, candidate.ready_in),
            band("clearance", clearance),
        )

    def terminal(self, landmark, distance, speed):
        """One observation per drive at the first crossing of each distance gate."""
        if landmark not in LANDMARKS or not (0 <= distance <= landmark and 0 <= speed <= 3):
            raise ValueError("Invalid terminal query")
        pool = [s for s in self.stops if s.landmark == landmark]
        if not pool:
            return None
        # Compensate for the distance travelled between 50 ms samples.
        # Keep the measured controller and confirmation delays together.
        rest, complete = [], []
        for s in pool:
            delta = (distance - s.distance) / max(0.5, (speed + s.speed) / 2)
            rest.append(max(0.0, s.rest + delta))
            complete.append(max(0.0, s.complete + delta))
        return StopForecast(len(pool), interval(rest), interval(complete))
