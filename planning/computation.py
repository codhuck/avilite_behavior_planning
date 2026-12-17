"""Runtime-aware choice of a future handover, search effort and approach speed.

Distances are along a surveyed, straight approach. Runtime observations use wall
seconds; motion and mission deadlines use simulation seconds. Callers must supply
an explicit clock ratio. This is an experimental finite-action scheduler, not a
road-safety certificate or a general motion planner.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeSample:
    effort: str
    seconds: float
    completed: bool

    def __post_init__(self):
        if self.effort not in {"coarse", "full"}:
            raise ValueError("Unknown search effort")
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Runtime must be positive wall seconds")
        if not isinstance(self.completed, bool):
            raise ValueError("Completion indicator must be boolean")


class RuntimeModel:
    """Kaplan–Meier completion-time quantiles with an explicit unresolved tail.

    A killed worker is right-censored, never recorded as a quick completion.
    The tail fallback is a planning heuristic, not a confidence guarantee.
    Calibration must use the same machine, process startup and effort definitions.
    """

    def __init__(self, samples=(), fallback=5.0):
        if not math.isfinite(fallback) or fallback <= 0:
            raise ValueError("Fallback must be positive")
        self.samples = list(samples)
        if not all(isinstance(s, RuntimeSample) for s in self.samples):
            raise TypeError("Expected RuntimeSample observations")
        if len(self.samples) > 4096:
            raise ValueError("Runtime calibration is limited to 4096 samples")
        self.fallback = float(fallback)

    def add(self, sample):
        if not isinstance(sample, RuntimeSample):
            raise TypeError("Expected RuntimeSample observation")
        self.samples.append(sample)
        del self.samples[:-4096]

    def estimate(self, effort, probability=0.9, elapsed=0.0):
        """Return (remaining wall seconds, quantile identified from observations).

        For a running job use the conditional tail T | T > elapsed. Ties count
        completions before censor removals. A sample at elapsed is already past.
        """
        if effort not in {"coarse", "full"}:
            raise ValueError("Unknown search effort")
        if not 0 < probability < 1 or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid quantile or elapsed time")
        rows = [s for s in self.samples if s.effort == effort and s.seconds > elapsed]
        risk, survival = len(rows), 1.0
        groups = {}
        for row in rows:
            events, count = groups.get(row.seconds, (0, 0))
            groups[row.seconds] = (events + int(row.completed), count + 1)
        for duration, (events, count) in sorted(groups.items()):
            survival *= 1 - events / risk
            if 1 - survival >= probability - 1e-12:
                return duration - elapsed, True
            risk -= count
        # Preserve long censored observations; do not infer completion at timeout.
        largest = max((s.seconds for s in rows), default=elapsed)
        return max(self.fallback, largest - elapsed), False

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                {
                    "schema": 1,
                    "fallback": self.fallback,
                    "samples": [asdict(s) for s in self.samples],
                },
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["schema"] != 1:
            raise ValueError("Unsupported runtime model")
        return cls([RuntimeSample(**s) for s in data["samples"]], data["fallback"])


@dataclass(frozen=True)
class HandoverOption:
    name: str
    entry: float
    maneuver_seconds: float
    efforts: tuple[str, ...] = ("coarse", "full")

    def __post_init__(self):
        if not self.name or not math.isfinite(self.entry):
            raise ValueError("Named finite handover required")
        if not math.isfinite(self.maneuver_seconds) or self.maneuver_seconds <= 0:
            raise ValueError("Positive maneuver estimate required")
        if not self.efforts or any(e not in {"coarse", "full"} for e in self.efforts):
            raise ValueError("Invalid effort options")


@dataclass(frozen=True)
class ComputeDecision:
    option: str
    effort: str
    speed: float
    ready_seconds: float
    arrival_seconds: float
    estimated_finish: float
    runtime_identified: bool
    score: float
    motion_mode: str = "approach"


def approach_time(distance, velocity, cruise, acceleration=1.0, brake=1.5):
    """Bounded trapezoidal-profile estimate, including stopping at the handover."""
    if not all(math.isfinite(v) for v in (distance, velocity, cruise, acceleration, brake)):
        raise ValueError("Motion arguments must be finite")
    if velocity < 0 or cruise <= 0 or acceleration <= 0 or brake <= 0:
        raise ValueError("Invalid forward motion limits")
    if distance < velocity * velocity / (2 * brake) - 1e-8:
        return math.inf
    if distance <= 0:
        return 0.0
    if velocity > cruise:
        decel_distance = (velocity * velocity - cruise * cruise) / (2 * brake)
        return (velocity - cruise) / brake + approach_time(
            distance - decel_distance, cruise, cruise, acceleration, brake
        )
    peak = math.sqrt(
        (2 * distance + velocity * velocity / acceleration) / (1 / acceleration + 1 / brake)
    )
    peak = min(cruise, peak)
    rising = (peak * peak - velocity * velocity) / (2 * acceleration)
    falling = peak * peak / (2 * brake)
    return (
        (peak - velocity) / acceleration
        + peak / brake
        + max(0.0, distance - rising - falling) / peak
    )


class JointComputeScheduler:
    """Enumerate a bounded set of motion/compute pairs; time out to a stop.

    Cost is estimated mission time plus a stationary-wait penalty. It therefore
    prefers slowing over waiting only when this does not endanger the deadline.
    The model does not know a job's future realized runtime or success.
    """

    def __init__(
        self, runtime, speeds=(0.6, 1.2, 2.0), wait_weight=0.3, overhead_budget=0.02, max_options=24
    ):
        if (
            not speeds
            or len(speeds) > 16
            or any(not math.isfinite(v) or v <= 0 for v in speeds)
            or not math.isfinite(wait_weight)
            or wait_weight < 0
            or not math.isfinite(overhead_budget)
            or overhead_budget <= 0
            or not 1 <= max_options <= 128
        ):
            raise ValueError("Invalid scheduler limits")
        self.runtime, self.speeds = runtime, tuple(sorted(set(speeds)))
        self.wait_weight, self.overhead_budget = wait_weight, overhead_budget
        self.max_options = max_options
        self.last_overhead = 0.0

    def choose(
        self, options, position, velocity, remaining, sim_per_wall=1.0, policy="joint", excluded=()
    ):
        if policy not in {"joint", "early", "stop", "slow", "compute_only"}:
            raise ValueError("Unknown scheduling policy")
        if len(options) > self.max_options or len({o.name for o in options}) != len(options):
            raise ValueError("Option count exceeds bound or names repeat")
        if not all(math.isfinite(v) for v in (position, velocity, remaining, sim_per_wall)):
            raise ValueError("Invalid scheduling state")
        if velocity < 0 or remaining <= 0 or sim_per_wall <= 0:
            raise ValueError("Invalid scheduling state")
        started = time.perf_counter()
        decisions = []
        candidates = sorted(options, key=lambda o: (o.entry, o.name))
        # Every baseline has the same stopping-distance guard and can fall back
        # to another site after an infeasible search. Do not manufacture gains
        # by disabling recovery or basic feasibility in a comparator.
        candidates = [
            o
            for o in candidates
            if math.isfinite(approach_time(o.entry - position, velocity, self.speeds[-1]))
            and any((o.name, e) not in excluded for e in o.efforts)
        ]
        if policy in {"early", "stop", "slow"}:
            candidates = candidates[:1]
        for option in candidates:
            for effort in option.efforts:
                if (option.name, effort) in excluded:
                    continue
                ready_wall, identified = self.runtime.estimate(effort)
                ready = ready_wall * sim_per_wall
                for speed in self.speeds if policy in {"joint", "slow"} else self.speeds[-1:]:
                    arrival = approach_time(option.entry - position, velocity, speed)
                    finish = arrival + ready if policy == "stop" else max(arrival, ready)
                    finish += option.maneuver_seconds
                    if policy == "compute_only":
                        # Ablation deliberately does not score motion feasibility.
                        score = ready + option.maneuver_seconds
                    else:
                        score = finish + self.wait_weight * max(0, ready - arrival)
                    if policy in {"early", "stop", "slow"}:
                        # Matched baseline: nearest site, full effort when offered.
                        preferred = [e for e in option.efforts if (option.name, e) not in excluded]
                        if effort != preferred[-1]:
                            continue
                    if (policy == "compute_only" or math.isfinite(arrival)) and finish <= remaining:
                        decisions.append(
                            ComputeDecision(
                                option.name,
                                effort,
                                speed,
                                ready,
                                arrival,
                                finish,
                                identified,
                                score,
                            )
                        )
                    if time.perf_counter() - started > self.overhead_budget:
                        self.last_overhead = time.perf_counter() - started
                        return None
        self.last_overhead = time.perf_counter() - started
        return min(
            decisions, key=lambda d: (d.score, d.ready_seconds, -d.speed, d.option), default=None
        )
