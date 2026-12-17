"""Simulated availability of a surveyed road while the vehicle is yielding."""

import math
from dataclasses import asdict, dataclass, replace

from .traffic_fork import ForkCase, ForkTrial
from .traffic_fork import cases as roads


@dataclass(frozen=True)
class PreparationCase(ForkCase):
    prefetch: bool = False


def cases():
    pool = {
        c.name.removesuffix("-adaptive"): PreparationCase(**asdict(c))
        for c in roads()
        if c.strategy == "adaptive"
    }
    # First confirm the four reference comparisons at a 500 ms wait.
    # Then vary readiness, traffic and obstruction independently.
    for i, (name, delay) in enumerate(
        [
            ("early", 0.5),
            ("queue", 0.5),
            ("restart", 0.5),
            ("reserve-lead", 0.5),
            ("early", 1.0),
            ("queue", 1.0),
            ("restart", 1.0),
            ("reserve-lead", 1.0),
            ("moving", 0.5),
            ("blocked", 0.5),
            ("late", 0.5),
            ("sensor", 0.5),
            ("waiting", 0.5),
            ("seen", 0.5),
            ("mirror", 0.5),
            ("blind", 0.5),
        ]
    ):
        group = f"{name}-{round(1000 * delay)}"
        for prefetch in (False, True) if i % 2 == 0 else (True, False):
            yield replace(
                pool[name],
                name=group + ("-warm" if prefetch else "-cold"),
                prefetch=prefetch,
                preparation=delay,
                split="schedule",
            )


def may_prepare(tracks, side, streak):
    """Allow speculative work only. This predicate never authorizes motion."""
    return streak >= 3 and any(
        t["lane"] * side > 0
        and t["age"] == 0
        and t["hits"] >= 3
        and 0 <= t["sigma"] <= 0.3
        and math.isfinite(t["position"])
        and -1 <= t["position"] <= 10
        and -0.12 <= t["speed"] <= 3.5
        for t in tracks
    )


class PreparationTrial(ForkTrial):
    """Only the simulated readiness of a static centreline can be reused."""

    started = None
    remaining = None

    def choose(self, row):
        case = self.spec
        now = row["time"]
        if (
            case.prefetch
            and self.started is None
            and self.proposal is None
            and may_prepare(self.sensor.tracks, case.side, self.sensor.streak)
        ):
            self.started = now
        # Expose only outstanding latency to the existing scheduling policy.
        # Both arms still run every live entry, stop and trajectory check.
        left = (
            case.preparation
            if self.started is None
            else max(0.0, self.started + case.preparation - now)
        )
        self.spec = replace(case, preparation=left)
        try:
            super().choose(row)
        finally:
            self.spec = case
        if self.proposal and self.remaining is None:
            self.remaining = left
            if self.proposal["road"] == "branch" and self.started is None:
                self.started = now
        row.update(build_start=self.started, outstanding=self.remaining)
