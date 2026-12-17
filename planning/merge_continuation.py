"""Offline sensitivity analysis for an already moving shuttle at a merge."""

import math
from dataclasses import dataclass

from ..perception.sector_visibility import SectorEvidence, SectorMonitor
from .route_obligations import Approach
from .route_stopping import cancellation_estimate


@dataclass(frozen=True)
class MergeAdvice:
    limited: bool
    reason: str
    margin_m: float | None = None
    critical_speed_mps: float | None = None


class MergeContinuation:
    """Keep a confirmed merge only while a hidden approach stays outside a stop envelope.

    The local frame has the entry line at x=0. The approach distance is
    measured from the front bumper. Use one instance per zone and visit.
    This does not establish right of way or authorize a start.
    """

    interval = 0.15
    age_limit = 0.1

    def __init__(
        self,
        monitor: SectorMonitor,
        length: float,
        width: float,
        hidden_speed_mps: float | None,
        *,
        reserve_m: float = 0.5,
        acceleration_mps2: float = 1.0,
    ):
        if not all(
            math.isfinite(v) and v > 0 for v in (length, width, reserve_m, acceleration_mps2)
        ):
            raise ValueError("Invalid geometry or motion bounds")
        if hidden_speed_mps is not None and not (0 < hidden_speed_mps < math.inf):
            raise ValueError("Invalid approach speed bound")
        self.monitor = monitor
        self.length = length
        self.radius = math.hypot(length, width) / 2
        self.reserve = reserve_m
        self.acceleration = acceleration_mps2
        self.bound = hidden_speed_mps
        self.last = None
        self.previous_distance = None
        self.blind = None

    def update(
        self,
        now: float,
        pose: Approach,
        speed: float,
        evidence: SectorEvidence,
        guard: str,
        *,
        unobstructed: bool,
    ) -> MergeAdvice:
        """Evaluate one tick. A veto consumes the previous confirmation."""
        previous, blind = self.previous_distance, self.blind
        self.previous_distance = self.blind = None
        if not math.isfinite(now) or (self.last is not None and now <= self.last):
            return MergeAdvice(False, "invalid_time")
        consecutive = self.last is not None and now - self.last <= self.interval
        self.last = now
        if self.bound is None:
            return MergeAdvice(False, "unknown_speed_bound")
        if (
            not unobstructed
            or self.monitor.last != now
            or evidence.observed_at != now
            or evidence.missing_now is None
            or evidence.source_count < 4
            or evidence.returns
            or evidence.upstream
            or evidence.status not in ("clear", "unknown")
        ):
            return MergeAdvice(False, "sensor_or_route_veto")
        if (
            not pose.matches(3.0)
            or not -self.length < pose.distance < 0
            or not math.isfinite(speed)
            or speed <= 0.1
        ):
            return MergeAdvice(False, "outside_moving_merge")
        missing = evidence.missing_now
        count = len(self.monitor.grid)
        if (
            not missing
            and evidence.covered == count
            and evidence.status == "clear"
            and guard == "clear"
        ):
            self.previous_distance = pose.distance
            return MergeAdvice(False, "confirmed")
        if previous is None or not consecutive or pose.distance >= previous:
            return MergeAdvice(False, "no_continuous_entry")
        if guard not in ("clear", "unobserved", "confirming") or len(missing) > 1:
            return MergeAdvice(False, "coverage_veto")
        # Keep bounding the same sector through re-confirmation. An additional
        # loss, even if the first sector just came back, requires a new release.
        index = missing[0] if missing else blind
        if (
            index is None
            or not self.monitor.count <= index < count
            or (blind is not None and index != blind)
            or evidence.covered < count - len(missing)
        ):
            return MergeAdvice(False, "coverage_veto")
        x0, y0, x1, y1 = self.monitor.grid[index]
        if not (
            math.isfinite(x0)
            and math.isfinite(x1)
            and math.isfinite(y0)
            and math.isfinite(y1)
            and x0 < x1
            and y0 < y1
        ):
            return MergeAdvice(False, "bad_geometry")
        x, y = -pose.distance - self.length / 2, -pose.lateral
        gap = math.hypot(max(x0 - x, x - x1, 0), max(y0 - y, y - y1, 0))
        # Discs bound arbitrary headings. Allow acceleration through the age
        # of the oldest input and one more update before the stop model.
        dt = self.interval + self.age_limit
        v = speed + self.acceleration * dt
        stop_m, stop_s = cancellation_estimate(v)
        travel = (speed + v) * dt / 2 + stop_m
        available = gap - self.radius - self.reserve - travel
        critical = available / (dt + stop_s)
        margin = available - self.bound * (dt + stop_s)
        if not math.isfinite(margin) or margin <= 0:
            return MergeAdvice(False, "insufficient_margin", margin, critical)
        self.previous_distance, self.blind = pose.distance, index
        return MergeAdvice(True, "bounded_continuation", margin, critical)
