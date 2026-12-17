"""Opt-in closed-loop road choice on the fixed CARLA fork."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns

from shapely.geometry import Point

from ..planning.fork_selector import view
from .async_fork import AsyncCase, AsyncForkTrial
from .async_fork import cases as async_cases


@dataclass(frozen=True)
class SelectorCase(AsyncCase):
    policy: str = "learned"


def cases():
    base = SelectorCase(**asdict(next(c for c in async_cases() if c.name == "early-early")))
    for i, (key, updates) in enumerate(
        (
            ("rolling", dict(departure=0.0, cruise=1.45, deadline=26.0)),
            (
                "coast",
                dict(departure=0.0, cruise=1.65, deadline=25.0, side=-1, build_mode="requested"),
            ),
            ("moving", dict(departure=0.0, cruise=2.55, deadline=25.0)),
            (
                "queue",
                dict(departure=7.25, cruise=1.85, deadline=27.0, side=-1, build_mode="requested"),
            ),
            ("closed", dict(departure=4.5, cruise=2.1, deadline=29.0, obstruction=13.0)),
            (
                "late",
                dict(
                    departure=6.0,
                    cruise=2.15,
                    deadline=26.0,
                    obstruction=21.0,
                    obstacle_at=4.25,
                    remove_at=12.5,
                ),
            ),
        )
    ):
        for policy in ("rules", "learned") if i % 2 == 0 else ("learned", "rules"):
            yield replace(
                base,
                **updates,
                name=f"{key}-{policy}",
                seed=98120 + i,
                split="selector",
                policy=policy,
            )


class SelectorTrial(AsyncForkTrial):
    """The learned policy may request a road. Only the parent can install it."""

    def __init__(self, case, observer, selector):
        if case.policy not in ("rules", "learned") or case.speed != 3 or case.deadline is None:
            raise ValueError("Unsupported selector experiment")
        super().__init__(case, observer)
        self.selector = selector

    def choose(self, row):
        original = self.spec
        try:
            super().choose(row)
        finally:
            self.spec = original

    def _wants_branch(self, row):
        s = self.sensor
        if (
            row["action"] != "yield"
            or row["state"] != "RUNNING"
            or s.hold
            or self.committed
            or not self.task.stopped(self.ex)
            or not s.tracks
            or not -12.5 <= s.u < -9
            or abs(s.speed) > 0.02
        ):
            return False
        point = Point(row["x"], row["y"])
        start = perf_counter_ns()
        state = self.job.state
        scene = view(
            s.tracks,
            s.side,
            s.streak,
            s.matches,
            row["time"],
            self.line.length - self.line.project(point),
            self.profile.duration(self.branch_line.project(point)),
            self.spec.deadline,
        )
        result = self.selector.select(scene, state)
        row["selection"] = dict(
            job=state,
            score=asdict(result) if result else None,
            inference_ns=perf_counter_ns() - start,
        )
        # Both arms compute the ranking. Only the learned arm requests a fixed
        # road for this one poll. ForkTrial rechecks the scan and the geometry.
        if self.spec.policy == "rules":
            return super()._wants_branch(row)
        road = result.road if result else "main"
        self.spec = replace(self.spec, strategy=road)
        return road == "branch"
