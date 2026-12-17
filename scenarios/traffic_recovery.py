"""Paired AVLite runs on new longitudinal profiles and prolonged bus passes."""

from dataclasses import dataclass, replace

from ..execution.behavior_task import RuleBehaviorTask
from ..perception.crossing_tracks import conflict, detect
from ..perception.occluded_identity import ScreenMemory
from ..planning.traffic_follow import GapPolicy
from .multi_crossing import TrafficCase, TrafficObservations, TrafficTrial


@dataclass(frozen=True)
class RecoveryCase(TrafficCase):
    revised: bool = True
    cruise: float = 2.0
    pause: float = 0.0
    target_speed: float = 0.0
    target_start: float = 0.0
    stable: bool = True
    separation: float = 0.0
    hidden_stop: bool = False


def cases():
    # Two previous controls, then new conditions on the shallower bend.
    for label, layout, variant, sign, params in (
        ("original", "pull", 0, 1, dict(departure=10.5)),
        ("stationary", "blocked", 0, 1, {}),
        ("early", "pull", 1, 1, dict(departure=3.75, cruise=1.85)),
        ("slow", "pull", 1, -1, dict(departure=6.25, cruise=1.65)),
        ("restart", "pull", 1, 1, dict(departure=4.25, cruise=2.15, pause=2.5)),
        ("later", "pull", 1, -1, dict(departure=9.25, cruise=2.3)),
        (
            "screen-left",
            "long-screen",
            1,
            1,
            dict(cruise=1.95, target_start=3.6, target_speed=-0.68),
        ),
        (
            "screen-right",
            "long-screen",
            1,
            -1,
            dict(cruise=1.7, target_start=3.8, target_speed=-0.72),
        ),
        (
            "bus-pause",
            "long-screen",
            1,
            1,
            dict(cruise=2.1, pause=2.0, target_start=3.85, target_speed=-0.62),
        ),
        ("late-return", "late", 0, 1, {}),
        # Frozen after the pilot, before collecting these two pairs.
        ("reserve-lead", "pull", 1, -1, dict(departure=5.4, cruise=1.95, pause=1.6)),
        (
            "reserve-bus",
            "long-screen",
            1,
            -1,
            dict(cruise=2.25, pause=1.3, target_start=3.4, target_speed=-0.66),
        ),
    ):
        for revised in (False, True):
            yield RecoveryCase(
                label + ("-new" if revised else "-old"),
                97000,
                False,
                sign,
                3.25,
                variant=variant,
                layout=layout,
                revised=revised,
                **params,
            )


def stability_cases():
    """Previous recovery versus continuous limiting and bus fragment rejection."""
    for c in cases():
        if not c.revised:
            continue
        yield replace(c, name=c.name[:-4] + "-old", stable=False)
        yield c
    for name, side, params in (
        ("two-buses", 1, dict(layout="buses", separation=13.0, cruise=2.65)),
        ("two-cars", -1, dict(layout="cars", separation=6.5, cruise=2.1)),
        (
            "hidden-stop",
            1,
            dict(layout="long-screen", target_start=3.8, target_speed=-0.7, hidden_stop=True),
        ),
        ("queue", -1, dict(layout="pull", departure=4.0, cruise=1.8, pause=3.1)),
    ):
        for stable in (False, True):
            yield RecoveryCase(
                name + ("-new" if stable else "-old"),
                97000,
                False,
                side,
                3.25,
                variant=1,
                stable=stable,
                **params,
            )


def travel(t, cruise, pause):
    """Accelerate, optionally stop at a queue, then start again."""

    def ramp(dt):
        active = max(0.0, dt)
        v = min(active, cruise)
        return v * (active - v / 2)

    if not pause:
        return ramp(t)
    return ramp(t) - ramp(t - 5.0) + ramp(t - 5.0 - cruise - pause)


class FollowingTask(RuleBehaviorTask, abstract=True):
    """Filter after each planner handover, preserving stronger braking requests."""

    applied = None

    def filter_command(self, ex, command, dt):
        command = super().filter_command(ex, command, dt)
        limit = ex.perception.limit
        self.applied = None
        smooth = getattr(ex.perception, "stable", True)
        if command is None or limit is None or ex.motion_holds:
            return command
        if not smooth and limit >= 3.0:
            return command
        speed = float(ex.pm.ego_vehicle.velocity)
        # The path controller still targets at most 3 m/s. Apply the gap
        # constraint continuously, including just above cruise. It can
        # only reduce the original request, never add throttle.
        ceiling = getattr(ex.perception, "ceiling", limit) if smooth else limit
        bound = max(-5.0, 2.0 * (ceiling - speed))
        acceleration = min(command.acceleration, bound)
        self.applied = dict(
            request=float(command.acceleration),
            speed=speed,
            bound=bound,
            output=float(acceleration),
        )
        if acceleration < command.acceleration:
            if smooth and acceleration > 0:
                # Undo only this tick's accumulation toward more throttle.
                ex.controller.cte_v_sum -= min(0.0, getattr(ex.controller, "cte_velocity", 0.0))
            else:
                ex.controller.cte_v_sum = 0.0
        return replace(command, acceleration=acceleration)


class RecoveryObservations(TrafficObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        if pm.agent_vehicles or pm.static_obstacles:
            raise RuntimeError("Simulator labels reached perception")
        pm.behavior_observed_at = float(pm.simulation_time)
        f = self.frame
        self.evidence = self.gate.measure(f["bgr"], f["inverse"], f["cloud"], f["mount"])
        self.detections = detect(f["cloud"], f["mount"], self.gate, self.longitudinal)
        ego = pm.ego_vehicle
        self.u, self.v = map(float, ([ego.x, ego.y] - self.gate.center) @ self.gate.axes)
        self.speed = float(ego.velocity)
        if self.longitudinal:
            self.tracks = self.tracker.step(f["stamp"], self.detections)
            decision = self.follow.step(self.tracks, self.u, self.speed, self.side)
            self.veto = list(decision.veto)
            self.limit = decision.limit
            self.ceiling = decision.ceiling
        else:
            self.tracks = self.memory.step(f["stamp"], self.detections, self.u, self.v)
            self.veto = sorted(
                self.memory.unresolved
                | {t["id"] for t in self.tracks if conflict(t, self.u, self.side, False)}
            )
        self.track = bool(self.veto)
        self.hold = self.guard.update(f["frame"], self.evidence, self.track)


class RecoveryTrial(TrafficTrial):
    def __init__(self, case):
        super().__init__(case)
        if case.revised:
            s = RecoveryObservations(self.ex.pm)
            s.gate, s.guard, s.tracker = self.sensor.gate, self.sensor.guard, self.sensor.tracker
            s.longitudinal, s.side, s.enabled = self.sensor.longitudinal, case.side, True
            s.hold = True
            s.limit = None
            s.stable = case.stable
            s.memory = ScreenMemory(resolve_fragments=case.stable)
            s.follow = GapPolicy()
            self.ex.perception = self.sensor = s
            if s.longitudinal:
                self.task = FollowingTask(self.skills)
                self.ex.task_runner.tasks[0] = self.task

    def actors_at(self, now):
        cars = super().actors_at(now)
        c = self.spec
        if not cars or c.layout not in ("pull", "long-screen", "cars", "buses"):
            return cars
        gate = self.sensor.gate

        def move(car, u, v):
            x, y = gate.center + gate.axes @ [u, c.side * v]
            return replace(car, x=x, y=y)

        if c.layout == "pull":
            return [move(cars[0], travel(now - c.departure, c.cruise, c.pause), 3.25), cars[1]]
        t = now - 1.45
        if c.layout in ("buses", "cars"):
            # Both are on the near lane, separated by a real bumper gap.
            source = cars[0] if c.layout == "buses" else replace(cars[0], length=4.0, width=1.8)
            front = min(10 + c.separation, -8 + c.cruise * t)
            return [
                move(source, 0, front),
                move(replace(source, agent_id=cars[1].agent_id), 0, front - c.separation),
            ]
        progress = t - min(c.pause, max(0.0, t - 9.0 / c.cruise))
        target_t = min(t, 5.5) if c.hidden_stop else t
        return [
            move(cars[0], 0, min(12.0, -9.0 + c.cruise * progress)),
            move(cars[1], 4.5, max(-10.0, c.target_start + c.target_speed * target_t)),
        ]

    def tick(self, **kwargs):
        if isinstance(self.task, FollowingTask):
            self.task.applied = None
        row = super().tick(**kwargs)
        if isinstance(self.task, FollowingTask):
            row["filter"] = self.task.applied
            row["sent_accel"] = float(self.ex._last_cmd.acceleration) if self.ex._last_cmd else None
        s = self.sensor
        if self.spec.revised:
            row.update(
                ego_v=s.v,
                observed_speed=s.speed,
                limit=s.limit,
                recovered=s.memory.recovered,
                unresolved=sorted(s.memory.unresolved),
            )
        return row
