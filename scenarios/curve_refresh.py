"""Closed-loop BasicSim fixtures for repeated local corrections."""

from dataclasses import dataclass, replace
from math import atan2

import numpy as np
from shapely.geometry import LineString, Polygon

from ..execution.behavior_skills import RouteBehaviorSkills
from ..execution.behavior_task import RuleBehaviorTask
from ..planning.behavior_policy import BehaviorAction, BehaviorContext
from ..planning.curve_correction import correct_path
from ..planning.motion_diffusion import vector_input
from .behavior_choices import BehaviorChoiceFixture, ChoiceCase
from .moving_refresh import apply_correction
from .rule_behavior import route_plan


@dataclass(frozen=True)
class CurveCase:
    name: str
    seed: int
    bypass: bool
    side: int
    offset: float
    speed: float = 3.0


def cases():
    for i, kind in enumerate(("bend", "bus")):
        for j, side in enumerate((1, -1)):
            for k, offset in enumerate((3.4, 2.7)):
                seed = 96100 + 100 * i + 10 * j + k
                yield CurveCase(f"{kind}-{seed}", seed, bool(i), side, offset)


def geometry(case):
    # The arc and the bypass share a straight initial approach.
    s = np.arange(0.0, 54.1, 0.25)
    if case.bypass:

        def shift(start):
            u = np.clip((s - start) / 19, 0, 1)
            return u * u * u * (10 + u * (-15 + 6 * u))

        return np.c_[s, case.side * 4.2 * (shift(2) - shift(30))]
    angle = np.clip((s - 5) / 29, 0, 1.35)
    heading = (angle[:-1] + angle[1:]) * 0.5
    return np.c_[
        np.r_[0.0, np.cumsum(np.cos(heading) * 0.25)],
        case.side * np.r_[0.0, np.cumsum(np.sin(heading) * 0.25)],
    ]


class CurveFixture(BehaviorChoiceFixture):
    skill_type = RouteBehaviorSkills

    def __init__(self, spec, *, nominal=None):
        super().__init__(ChoiceCase(spec.name, "bus", speed=spec.speed, traffic_count=0))
        self.spec = spec
        self.nominal = geometry(spec) if nominal is None else nominal
        self.line = LineString(self.nominal)
        self.area = self.line.buffer(4.0)
        self.action = BehaviorAction.BYPASS if spec.bypass else BehaviorAction.FOLLOW
        routes = {self.action: route_plan(self.nominal, spec.speed)}
        if spec.bypass:
            straight = self.nominal.copy()
            straight[:, 1] = 0.0
            routes[BehaviorAction.FOLLOW] = route_plan(straight, spec.speed)
            self.area = self.area.union(LineString(straight).buffer(3.0))
        self.bus = replace(self.bus, x=25.0, length=7.0)
        self.skills = self.skill_type(
            routes,
            self.area,
            self.context,
            road_rules=False,
            timed_clearance=True,
            cancellation_clearance=True,
            smooth_cancellation=True,
            bypass_continuation_s=self.line.length - 4.5 if spec.bypass else None,
        )
        self.task = RuleBehaviorTask(self.skills)
        self.ex.task_runner.tasks[0] = self.task
        self.frames = []
        self.min_gap = float("inf")

    def context(self, ex):
        return BehaviorContext(
            ex.elapsed_sim_time,
            getattr(ex.pm, "behavior_observed_at", -1.0),
            True,
            blocked=any(
                a.agent_id == 1 and a.x > ex.pm.ego_vehicle.x for a in ex.pm.agent_vehicles
            ),
        )

    def car(self, s, d, speed, actor_id):
        delta = self.nominal[s + 1] - self.nominal[s - 1]
        a = atan2(delta[1], delta[0])
        x, y = self.nominal[s] + d * np.array([-np.sin(a), np.cos(a)])
        return replace(
            self.opposing,
            agent_id=actor_id,
            x=x,
            y=y,
            theta=a,
            velocity=speed,
            width=1.8,
            length=4.0,
        )

    def actors_at(self, now):
        actors = [self.bus] if self.spec.bypass else []
        if now >= 1.45 - 1e-8:
            car = self.car(84, self.spec.side * self.spec.offset, 0.0, 3)
            # The stopped vehicle departs along its tangent after a pause.
            t = max(0.0, now - 7.0)
            ramp = min(2.0, t)
            ds = ramp * (t - ramp / 2)
            actors.append(
                replace(
                    car,
                    x=car.x + ds * np.cos(car.theta),
                    y=car.y + ds * np.sin(car.theta),
                    velocity=ramp,
                )
            )
        if now >= 5.45 - 1e-8:
            # A vehicle moving away on the final tangent of the route.
            a = self.car(190, -3.0 * self.spec.side, 2.0, 4)
            ds = (now - 5.45) * a.velocity
            actors.append(replace(a, x=a.x + ds * np.cos(a.theta), y=a.y + ds * np.sin(a.theta)))
        return actors

    def tick(self, *, perceive=True, replan_dt=0.2):
        previous = self.previous_bodies.copy()
        initial = Polygon(self.ex.ego_state.get_bb_corners())
        r = super().tick(perceive=perceive, replan_dt=replan_dt)
        body = initial.union(Polygon(self.ex.ego_state.get_bb_corners())).convex_hull
        actors = self.ex.pm.agent_vehicles
        self.frames.append(
            {a.agent_id: (a.x, a.y, a.theta, a.velocity, a.width, a.length, False) for a in actors}
        )
        gaps = [
            body.distance(polygon.union(previous.get(key, polygon)).convex_hull)
            for key, polygon in self.previous_bodies.items()
        ]
        if gaps:
            r["gap"] = min(gaps)
            self.min_gap = min(self.min_gap, r["gap"])
        r["steer"] = getattr(self.ex._last_cmd, "steer", 0.0)
        return r

    def observation(self):
        # Probe even during a hold, but never grant that proposal control.
        route = self.skills._active_route or self.skills.routes[self.action]
        raw = vector_input(route, self.ex.pm.ego_vehicle, self.frames)
        history = self.frames[::-2][:21][::-1]
        for i, key in enumerate(sorted(history[-1])[:32]):
            past = raw["neighbor_agents_past"][0, i]
            past[: 21 - len(history)] = 0
            for j, frame in enumerate(history, 21 - len(history)):
                if key not in frame:
                    past[j] = 0
        return raw

    def refine(self, xy, source, request_id, *, review=None):
        def fit(route, ego, world):
            return correct_path(self.nominal, route.path, (ego.x, ego.y), world)

        return apply_correction(self, xy, source, request_id, self.action, fit, review=review)
