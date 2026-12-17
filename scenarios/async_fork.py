"""Run the same stopped fork choice with inline, requested or early route construction."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns

from shapely.geometry import Point

from ..planning.branch_preparation import BranchInput, BranchJob
from ..planning.traffic_fork import choose_road
from .fork_outcomes import ForecastTrial
from .fork_preparation import may_prepare
from .rule_behavior import route_plan
from .traffic_fork import ForkCase, ForkTrial
from .traffic_fork import cases as fork_cases

MODES = ("inline", "requested", "early")


@dataclass(frozen=True)
class AsyncCase(ForkCase):
    build_mode: str = "early"


def cases():
    pool = {c.name.removesuffix("-adaptive"): c for c in fork_cases() if c.strategy == "adaptive"}
    pool["gate"] = replace(pool["early"], obstruction=12.0, obstacle_at=2.30, remove_at=6.0)
    for i, name in enumerate(("early", "queue", "moving", "blocked", "sensor", "late", "gate")):
        for mode in MODES[i % 3 :] + MODES[: i % 3]:
            base = AsyncCase(**asdict(pool[name]))
            yield replace(base, name=f"{name}-{mode}", build_mode=mode, split="async")


class AsyncForkTrial(ForecastTrial):
    """Only static work leaves the control thread. Recheck the choice on every poll."""

    def __init__(self, case, model):
        if case.build_mode not in MODES or case.preparation != 0 or case.strategy != "adaptive":
            raise ValueError("Expected measured preparation and adaptive choice")
        super().__init__(case, model)
        self.job = BranchJob(route_plan, inline=case.build_mode == "inline")
        self.request = self.submission = None
        self.waiting = False
        self.validation_ns = None

    def snapshot(self):
        return BranchInput.capture(
            self.sensor.scan.path,
            self.network,
            self.ex.pm.ego_vehicle,
            self.spec.speed,
            self.skills.clearance,
        )

    def context(self, ex):
        base = super().context(ex)
        return replace(base, yield_required=True) if getattr(self, "waiting", False) else base

    def _start(self, row):
        self.submission = row["time"]
        self.job.start(self.snapshot())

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
        choice = choose_road(
            s.tracks,
            s.side,
            s.streak >= 6,
            s.matches >= 6,
            row["time"],
            self.line.length - self.line.project(point),
            self.profile.duration(self.branch_line.project(point)),
            self.spec.deadline,
        )
        return choice.road == "branch"

    def choose(self, row):
        s = self.sensor
        start = perf_counter_ns()
        now = row["time"]
        self.job.poll()
        if self.pick is None:
            if (
                self.spec.build_mode == "early"
                and self.job.state == "idle"
                and may_prepare(s.tracks, s.side, s.streak)
            ):
                self._start(row)
            if self._wants_branch(row):
                if self.request is None:
                    self.request = now
                    self.job.timing["requested_ns"] = perf_counter_ns()
                if self.job.state == "idle":
                    self._start(row)
                # A missing result never licenses a turn. The watchdog only
                # abandons the build, it cannot make the route ready.
                self.waiting = self.job.poll() == "pending" and now - self.request < 1.0
            else:
                self.waiting = False
        if not self.waiting:
            super().choose(row)
        row.update(
            deferred=self.waiting,
            job_state=self.job.state,
            choice_ns=perf_counter_ns() - start,
            submitted=self.submission,
            requested=self.request,
        )

    def install_branch(self):
        started = perf_counter_ns()
        try:
            return self._admit()
        finally:
            self.validation_ns = perf_counter_ns() - started

    def _admit(self):
        if self.job.state == "pending":
            return "timeout"
        s = self.sensor
        if (
            s.streak < 6
            or s.matches < 6
            or s.hold
            or not s.frame
            or s.last_frame is None
            or s.last_frame != s.frame.get("frame")
            or not self.task.stopped(self.ex)
        ):
            return "unconfirmed"
        plan = self.job.take(self.snapshot())
        if plan is None:
            return self.job.state
        sk = self.skills
        prior = sk.drivable
        sk.drivable = self.network
        try:
            # Same live checks as ForkTrial.install_branch, including the
            # original main-road context before the route is changed.
            status = sk._route_check(
                self.ex, self.action, proposal=plan, context=super(ForkTrial, self).context(self.ex)
            )
        finally:
            sk.drivable = prior
        if status != "clear":
            return status
        self.area = sk.drivable = self.network
        sk.routes[self.action] = plan
        sk.lines[self.action] = self.branch_line
        s.branch = True
        return "clear"

    def tick(self, **kwargs):
        start = perf_counter_ns()
        row = super().tick(**kwargs)
        row["tick_ns"] = perf_counter_ns() - start
        return row
