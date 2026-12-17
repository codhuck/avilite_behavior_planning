"""CARLA comparison of waiting and a stopped, forward-only road change."""

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
from shapely.geometry import LineString, Point

from ..perception.fork_entry import BranchScan
from ..perception.fork_obstruction import ObstructionScan
from ..planning.fork_recovery import RecoveryGate, return_path
from ..planning.route_stopping import cancellation_speed_limit
from ..planning.traffic_fork import lane_margin
from .curve_refresh import CurveFixture
from .rule_behavior import route_plan
from .traffic_fork import ForkCase, ForkTask, ForkTrial
from .traffic_fork import cases as previous


@dataclass(frozen=True)
class ReturnCase(ForkCase):
    policy: str = "recover"
    link: bool = False


def cases():
    base = {
        c.name.removesuffix("-adaptive"): ReturnCase(**asdict(c))
        for c in previous()
        if c.strategy == "adaptive"
    }
    block = base["persistent"]
    late = replace(block, obstacle_at=7.0)
    for name, case in {
        "persistent": block,
        "connector": replace(late, link=True),
        "island": late,
        **{f"onset-{i}": replace(block, obstacle_at=i / 10) for i in (45, 50, 55, 60, 65)},
        "mirror": replace(block, side=1),
        "busy": replace(block, departure=60.0),
        "loss": replace(block, outage="cloud", lost_at=14.0, restore_at=17.0),
        "temporary": base["late"],
        "return-loss": replace(block, outage="cloud", lost_at=21.0, restore_at=22.0),
        "sensor": base["sensor"],
        "open": base["queue"],
    }.items():
        yield replace(case, name=f"{name}-recover")
        if name.startswith("onset-"):
            continue
        yield replace(case, name=f"{name}-wait", policy="wait")
        if name in ("persistent", "connector", "island", "temporary"):
            yield replace(case, name=f"{name}-fixed", policy="wait", strategy="branch")
        if name == "persistent":
            yield replace(case, name=f"{name}-look", policy="look")


class ReturnTask(ForkTask, abstract=True):
    """Limit propulsion on the tighter path without relaxing the branch interlock."""

    cap = None
    return_limit = None

    def filter_command(self, ex, command, dt):
        command = super().filter_command(ex, command, dt)
        if self.cap is None or command is None or self.governor is None:
            return command
        speed, rise = self.governor["speed"], self.governor["rise"]
        bound = max(0.0, 1.44 + 2 * (self.cap - 0.10 - speed) - 0.45 * rise)
        self.return_limit = dict(bound=bound, cap=self.cap)
        return replace(command, acceleration=min(command.acceleration, bound))


class ReturnTrial(ForkTrial):
    def __init__(self, case):
        super().__init__(case)
        if case.policy not in ("recover", "look", "wait"):
            raise ValueError("Unknown recovery policy")
        if case.link:
            # Fixed before either arm starts. Never widen the road after a veto.
            center = np.array([(5, 5), (9, 7), (14, 6.5), (23, 3.5)]) * [1, case.side]
            self.network = self.network.union(LineString(center).buffer(4.0))
        self.task = ReturnTask(self.skills)
        self.ex.task_runner.tasks[0] = self.task
        self.gate = RecoveryGate()
        self.anchor = None
        self.exit_scan = None
        self.returned = False
        self.log = {}

    def install_branch(self):
        status = super().install_branch()
        if status == "clear" and self.spec.policy != "wait":
            self.sensor.scan = ObstructionScan(self.sensor.scan.path)
        return status

    def context(self, ex):
        if not getattr(self, "returned", False):
            return super().context(ex)
        ego = ex.pm.ego_vehicle
        off = self.sensor.branch_line.distance(Point(ego.x, ego.y)) > 0.5
        return replace(CurveFixture.context(self, ex), yield_required=self.sensor.streak < 6 or off)

    def _prepare(self, pose):
        if self.anchor is not None and math.dist(self.anchor, pose) < 0.02:
            return
        self.gate.clear = 0
        self.anchor = pose
        self.exit_scan = None
        path = return_path(pose, self.nominal, self.sensor.side, self.network)
        if path is None:
            return
        cap = cancellation_speed_limit(
            path, self.ex.pm.ego_vehicle, self.spec.speed, self.skills.clearance, self.network
        )
        if cap is not None:
            self.exit_scan = BranchScan(path)
            self.exit_cap = cap

    def choose(self, row):
        was_active = self.sensor.branch
        super().choose(row)
        s = self.sensor
        if not was_active or self.returned or self.spec.policy != "recover":
            return
        f = s.frame
        blocked = s.last_frame == f["frame"] and s.entry.status == "occupied"
        stopped = (
            row["action"] == "yield"
            and row["state"] == "RUNNING"
            and self.task.stopped(self.ex)
            and abs(s.speed) <= 0.02
        )
        self.log.update(blocked=blocked, stopped=stopped, source=asdict(s.entry))
        identity = ()
        clear = False
        if blocked and stopped:
            self._prepare((row["x"], row["y"], float(self.ex.ego_state.theta)))
            scan = self.exit_scan
            if scan is None:
                self.log.update(reason="no_permitted_return")
            else:
                observation = scan.measure(f["cloud"], f["mount"])
                # Five seconds at the admission speed followed by a full
                # retained-steering stop. The live scan continues after release.
                horizon = 5.8 * self.exit_cap + self.exit_cap**2 / 4
                end = np.searchsorted(scan.arc, horizon) + 1
                margin = lane_margin(scan.path[:end], s.gate, s.tracks)
                clear = (
                    observation.status == "clear"
                    and margin is not None
                    and margin >= 1
                    and not s.memory.unresolved
                    and not s.veto
                )
                identity = tuple(sorted((t["lane"], t["id"]) for t in s.tracks))
                self.log.update(candidate=asdict(observation), margin=margin, cap=self.exit_cap)
        else:
            self.anchor = None
        ready = self.gate.update(
            f["frame"], blocked=blocked, stopped=stopped, clear=clear, identity=identity
        )
        self.log.update(occupied=self.gate.occupied, clear=self.gate.clear)
        if not ready:
            return
        # Leave headroom for measured first-gear overshoot.
        plan = route_plan(scan.path, self.exit_cap - 0.10)
        sk = self.skills
        status = sk._route_check(self.ex, self.action, proposal=plan, context=self.context(self.ex))
        self.log.update(reason=status)
        if status != "clear":
            return
        line = LineString(scan.path)
        sk.routes[self.action] = plan
        # branch_line stays fixed for actor placement, even after a return.
        sk.lines[self.action] = s.branch_line = line
        s.scan, s.entry, s.streak = scan, observation, self.gate.clear
        self.task.cap = self.exit_cap
        self.returned = True
        self.log.update(switched=True)

    def tick(self, **kwargs):
        self.log = {}
        self.task.return_limit = None
        row = super().tick(**kwargs)
        row.update(recovery=self.log, returned=self.returned, return_limit=self.task.return_limit)
        if self.returned:
            row["branch_error"] = self.sensor.branch_line.distance(Point(row["x"], row["y"]))
        return row
