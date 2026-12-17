"""Opt-in fork before the queue. Both surveyed routes end at the same pose."""

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.optimize import brentq
from shapely.geometry import LineString, Point, box

from ..execution.mission_runtime import hold_motion
from ..perception.fork_entry import BranchScan
from ..planning.route_stopping import cancellation_speed_limit
from ..planning.traffic_fork import (
    TravelProfile,
    choose_road,
    deadline_missed,
    lane_margin,
    schedule_risk,
)
from .curve_refresh import CurveFixture
from .rule_behavior import route_plan
from .traffic_divergence import DivergenceObservations
from .traffic_recovery import FollowingTask
from .traffic_shortcut import ShortcutCase, ShortcutTrial
from .traffic_shortcut import cases as previous


@dataclass(frozen=True)
class ForkCase(ShortcutCase):
    strategy: str = "adaptive"
    deadline: float | None = None
    obstruction: float | None = None
    obstacle_at: float = 1.45
    remove_at: float = 60.0
    visible_from_start: bool = False
    preparation: float = 0.0
    split: str = "development"


def cases():
    # Preserve the timed fork benchmark separately from unscheduled missions.
    pool = {
        c.name[:-5]: ForkCase(**asdict(c), deadline=24.0) for c in previous() if c.mode == "pace"
    }
    controls = {
        "seen": replace(pool["early"], visible_from_start=True),
        "seen-mirror": replace(pool["queue"], visible_from_start=True),
        "mirror": replace(pool["early"], side=-1),
        "blocked": replace(pool["early"], obstruction=13.5),
        "late": replace(pool["queue"], obstruction=23.0, obstacle_at=4.0, remove_at=11.0),
        "urgent": replace(pool["early"], deadline=15.0),
        "sensor": replace(pool["queue"], lost_at=5.0, restore_at=6.0, outage="cloud"),
    }
    # Different configurations reserved for the final audit. No map transfer claim.
    rolling = replace(pool["early"], departure=0.0, cruise=1.2)
    stress = {
        "persistent": replace(pool["reserve-lead"], obstruction=22.0, obstacle_at=4.0),
        "closed": replace(pool["restart"], obstruction=10.0),
        "blind": replace(pool["early"], lost_at=1.9, restore_at=2.7, outage="cloud"),
        "transient": replace(pool["queue"], obstruction=12.0, obstacle_at=2.65, preparation=1.0),
        "slow-ready": replace(rolling, preparation=0.5, deadline=26.0),
        "slow-delay": replace(rolling, preparation=5.0, deadline=26.0),
        "slow-mirror": replace(rolling, side=-1, preparation=5.0, deadline=26.0),
        "fast": replace(pool["moving"], side=-1, cruise=2.85),
        "front": replace(pool["restart"], visible_from_start=True, preparation=0.5),
        "wait-delay": replace(pool["waiting"], preparation=2.0),
        "stalled": replace(
            pool["early"], lost_at=9.0, restore_at=10.2, outage="cloud", deadline=28.0
        ),
    }
    for group, case in {**pool, **controls, **stress}.items():
        if group in stress:
            case = replace(case, split="stress")
        strategies = ("main", "adaptive", "branch")
        if case.preparation:
            strategies += ("unpriced",)
        for strategy in strategies:
            yield replace(case, name=f"{group}-{strategy}", strategy=strategy)


def branch_path(nominal, side):
    """Integrate curvature ramps then join the terminal arc at a common tangent."""
    if side not in (-1, 1) or not np.allclose(nominal[-1] * [1, side], [44.2065475, 24.77553937]):
        raise ValueError("Expected the surveyed shallow bend")
    goal = nominal[-1] * [1, side]
    ds = 0.025
    s = np.arange(ds / 2, 31, ds)

    def ramp(at):
        return np.clip(0.5 + (s - at) / 0.8, 0, 1)

    def turn(end):
        q = 0.45 + 3.9 * 1.20
        u = q + 2.0
        k = (ramp(0.45) - ramp(q)) / 3.9 - (ramp(u) - ramp(u + 18.2 * (1.20 - end))) / 18.2
        angles = ds * (np.cumsum(k) - 0.5 * k)
        return np.vstack(
            ([0.0, 0.0], np.cumsum(np.column_stack((np.cos(angles), np.sin(angles))), axis=0) * ds)
        )

    def tail(end):
        a = np.linspace(0.92, end, 512)
        return goal + 4.2 * (
            np.column_stack((np.sin(a), -np.cos(a))) - [math.sin(0.92), -math.cos(0.92)]
        )

    def offset(end):
        return (tail(end)[-1] - turn(end)[-1]) @ [-math.sin(end), math.cos(end)]

    angle = brentq(offset, 0.01, 0.8)
    points = np.vstack((turn(angle), tail(angle)[::-1]))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0, arc[-1], math.ceil(arc[-1] / 0.16) + 1)
    return np.column_stack([np.interp(grid, arc, x) for x in points.T]) * [1, side]


class ForkObservations(DivergenceObservations, abstract=True):
    branch = False
    streak = 0
    matches = 0
    last_frame = None

    def perceive(self, perception_model=None, sensors=None):
        super().perceive(perception_model, sensors)
        f = self.frame
        self.entry = self.scan.measure(f["cloud"], f["mount"])
        if self.last_frame is not None and self.last_frame + 1 != f["frame"]:
            self.streak = self.matches = 0
        self.last_frame = f["frame"]
        self.streak = self.streak + 1 if self.entry.status == "clear" else 0
        self.margin = None
        if not self.branch:
            self.margin = lane_margin(self.scan.path, self.gate, self.tracks)
            self.matches = self.matches + 1 if self.margin is not None and self.margin >= 1 else 0
        else:
            # This road never merges into the lead vehicle's lane.
            self.limit = self.ceiling = None


class ForkTask(FollowingTask, abstract=True):
    previous_speed = None
    governor = None
    interlock = None

    def filter_command(self, ex, command, dt):
        command = super().filter_command(ex, command, dt)
        speed = float(ex.pm.ego_vehicle.velocity)
        previous = self.previous_speed
        self.previous_speed = speed
        if not ex.perception.branch or command is None:
            return command
        # Perception runs after the behavior task's before_step. Never let
        # an old throttle request survive a new veto for one control tick.
        sensor = ex.perception
        ego = ex.pm.ego_vehicle
        if (
            sensor.streak < 6
            or sensor.last_frame != sensor.frame["frame"]
            or sensor.branch_line.distance(Point(ego.x, ego.y)) > 0.5
        ):
            self.interlock = float(command.acceleration)
            return replace(command, acceleration=min(command.acceleration, -3.0))
        if ex.motion_holds:
            return command
        # CARLA's first gear still accelerates briefly after a throttle cut.
        rise = 0.0 if previous is None else max(0.0, (speed - previous) / dt)
        bound = max(0.0, 1.44 + 2 * (2.966 - speed) - 0.35 * rise)
        self.governor = dict(
            request=float(command.acceleration), speed=speed, rise=rise, bound=bound
        )
        return replace(command, acceleration=min(command.acceleration, bound))


class ForkSkills(ShortcutTrial.skill_type):
    """Latch terminal braking before a second throttle pulse on the last waypoint."""

    arrival = False

    def before_step(self, ex, request):
        super().before_step(ex, request)
        if self.active not in self.routes:
            return
        ego = ex.pm.ego_vehicle
        point = Point(ego.x, ego.y)
        line = self._active_line
        # Same check on both roads. Start the brake 0.18 m earlier for actuator
        # lag. The AVLite completion test still requires a stop within 0.8 m.
        if (
            line.length - line.project(point) <= 0.68
            and point.distance(Point(self._active_route.path[-1])) <= 0.68
        ):
            self.arrival = True
            hold_motion(ex, self, "route_arrival")


class ForkTrial(ShortcutTrial):
    skill_type = ForkSkills

    def __init__(self, case):
        if (
            case.speed != 3
            or case.layout != "pull"
            or case.mode != "pace"
            or not math.isfinite(case.preparation)
            or case.preparation < 0
            or (
                case.deadline is not None
                and (not math.isfinite(case.deadline) or case.deadline < 0)
            )
        ):
            raise ValueError("Invalid fork experiment")
        super().__init__(case)
        s = ForkObservations(self.ex.pm)
        prior = self.sensor
        s.memory = prior.memory
        s.gate, s.guard, s.tracker, s.follow = prior.gate, prior.guard, prior.tracker, prior.follow
        s.longitudinal, s.side, s.enabled = True, case.side, True
        s.stable, s.hold, s.limit = True, True, None
        s.scan = BranchScan(branch_path(self.nominal, case.side))
        self.sensor = self.ex.perception = s
        self.branch_line = s.branch_line = LineString(s.scan.path)
        apron = box(-3, 1, 6, 12) if case.side == 1 else box(-3, -12, 6, -1)
        self.network = self.area.union(self.branch_line.buffer(4.0)).union(apron)
        self.profile = TravelProfile(s.scan.path)
        self.proposal = None
        self.risk = None
        self.pick = None
        self.missed = None
        self.task = ForkTask(self.skills)
        self.ex.task_runner.tasks[0] = self.task

    def actors_at(self, now):
        c = self.spec
        actors = super().actors_at(now)
        if c.visible_from_start and not actors and now < 1.45:
            # Continue the same two lane tracks back to the initial scan.
            lead, far = super().actors_at(1.45)
            x, y = self.sensor.gate.center + self.sensor.gate.axes @ [
                3 + 1.45 * (now - 1.45),
                -3.25 * c.side,
            ]
            actors = [lead, replace(far, x=x, y=y)]
        if c.obstruction is not None and c.obstacle_at - 1e-8 <= now < c.remove_at - 1e-8:
            p = self.branch_line.interpolate(c.obstruction)
            q = self.branch_line.interpolate(c.obstruction + 0.1)
            actors.append(
                replace(
                    self.car(48, 0, 0, 5),
                    x=p.x,
                    y=p.y,
                    theta=math.atan2(q.y - p.y, q.x - p.x),
                    length=4.0,
                    width=1.8,
                )
            )
        return actors

    def context(self, ex):
        if not getattr(self.sensor, "branch", False):
            base = super().context(ex)
            if self.proposal is not None and self.pick is None:
                return replace(base, yield_required=True)
            return base
        car = ex.pm.ego_vehicle
        off = self.branch_line.distance(Point(car.x, car.y)) > 0.5
        return replace(CurveFixture.context(self, ex), yield_required=self.sensor.streak < 6 or off)

    def install_branch(self):
        sk = self.skills
        path = self.sensor.scan.path
        cap = cancellation_speed_limit(
            path, self.ex.pm.ego_vehicle, self.spec.speed, sk.clearance, self.network
        )
        if cap != self.spec.speed:
            return "cancellation"
        plan = route_plan(path, self.spec.speed)
        prior = sk.drivable
        sk.drivable = self.network
        try:
            status = sk._route_check(
                self.ex, self.action, proposal=plan, context=super().context(self.ex)
            )
        finally:
            sk.drivable = prior
        if status != "clear":
            return status
        self.area = sk.drivable = self.network
        sk.routes[self.action] = plan
        sk.lines[self.action] = self.branch_line
        self.sensor.branch = True
        return "clear"

    def choose(self, row):
        s = self.sensor
        if self.pick is None:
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
                return
            if self.proposal is not None and row["time"] + 1e-6 < self.proposal["ready_at"]:
                return
            p = Point(row["x"], row["y"])
            delay = self.spec.preparation if self.proposal is None else 0.0
            unpriced = self.spec.strategy == "unpriced"
            choice = choose_road(
                s.tracks,
                s.side,
                s.streak >= 6,
                s.matches >= 6,
                row["time"],
                self.line.length - self.line.project(p),
                self.profile.duration(self.branch_line.project(p)) + (0.0 if unpriced else delay),
                self.spec.deadline,
                "adaptive" if unpriced else self.spec.strategy,
            )
            if self.proposal is None:
                self.proposal = dict(
                    time=row["time"],
                    ready_at=row["time"] + (delay if choice.road == "branch" else 0.0),
                    **asdict(choice),
                )
                if self.risk is None and schedule_risk(
                    choice, choice.road == "branch", self.spec.deadline
                ):
                    self.risk = row["time"]
                if self.proposal["ready_at"] > row["time"]:
                    return
            self.pick = dict(time=row["time"], **asdict(choice))
            if choice.road == "branch":
                self.pick["install"] = self.install_branch()
            if self.risk is None and schedule_risk(choice, s.branch, self.spec.deadline):
                self.risk = row["time"]
        # The optional inside bend exists only to meet a schedule.
        if not s.branch and self.spec.deadline is not None:
            super().choose(row)

    def tick(self, **kwargs):
        s = self.sensor
        self.task.governor = self.task.interlock = None
        branch_active = s.branch
        controller = self.ex.controller
        ego = self.ex.ego_state
        gain = controller.valpha
        if (
            branch_active
            and self.skills.active == self.action
            and not self.ex.motion_holds
            and math.dist((ego.x, ego.y), self.nominal[-1]) > 9
        ):
            # A warm start of the first-gear cruise integral (1.32 m/s²)
            # compensates for drag. Keep the stock stop profile near the goal.
            controller.valpha = 3.45 if ego.velocity < 2.4 else 4.25
            if (
                2.55 < ego.velocity < 2.93
                and self.ex._last_cmd
                and abs(self.ex._last_cmd.steer) < 0.25
            ):
                controller.cte_v_sum = min(controller.cte_v_sum, -132.0)
            controller.cte_v_sum = max(controller.cte_v_sum, -134.0)
        try:
            row = super().tick(**kwargs)
        finally:
            if branch_active:
                controller.valpha = gain
        if self.missed is None and deadline_missed(
            row["time"], (row["x"], row["y"]), self.nominal[-1], self.spec.deadline
        ):
            self.missed = row["time"]
        if self.spec.deadline is not None and branch_active and s.streak < 6:
            progress = self.branch_line.project(Point(row["x"], row["y"]))
            if (
                self.risk is None
                and row["time"] + self.profile.duration(progress) > self.spec.deadline
            ):
                self.risk = row["time"]
        if self.risk is None and self.missed is not None:
            self.risk = self.missed
        row.update(
            proposal=self.proposal,
            risk_since=self.risk,
            arrival=self.skills.arrival,
            governor=self.task.governor,
            interlock=self.task.interlock,
            branch_active=branch_active,
            entry=asdict(s.entry),
            streak=s.streak,
            lane_margin=s.margin,
            matches=s.matches,
            pick=self.pick,
            branch=s.branch,
            miss_known=self.missed,
            branch_error=self.branch_line.distance(Point(row["x"], row["y"])),
        )
        return row
