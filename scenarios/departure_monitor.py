"""Paired pull-out and parked controls on the same S bend."""

import math
from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry import LineString, Point

from ..execution.behavior_skills import RouteBehaviorSkills
from ..planning.behavior_policy import BehaviorAction
from ..planning.departure_monitor import DepartureMonitor, can_reach_refuge, find_refuge
from ..planning.route_stopping import stopping_conflict
from .correction_review import ReviewCase, ReviewFixture
from .rule_behavior import route_plan


@dataclass(frozen=True)
class DepartureCase(ReviewCase):
    departure: float | None = 7.0


class Baseline(ReviewFixture):
    def actors_at(self, now):
        actors = super().actors_at(now)
        if not actors:
            return actors
        start = self.spec.departure
        elapsed = max(0.0, now - start) if start is not None else 0.0
        neighbor = next(a for a in super().actors_at(7.0 + elapsed) if a.agent_id == 3)
        return [neighbor if a.agent_id == 3 else a for a in actors]


class DepartureSkills(RouteBehaviorSkills):
    departure_refuge = None
    monitor = None
    extensions = 0

    def assess(self, ex, action, context):
        result = super().assess(ex, action, context)
        if (
            result.reason not in ("stopped_body_conflict", "cancellation_conflict")
            or action != BehaviorAction.FOLLOW
            or self.active != action
            or context.yield_required
            or context.blocked
            or context.parking_requested
            or not context.fresh()
            or self.monitor is None
            or self.departure_refuge is None
        ):
            return result
        ego = ex.pm.ego_vehicle
        actors = [*ex.pm.agent_vehicles, *ex.pm.static_obstacles]
        rear = [
            a
            for a in ex.pm.agent_vehicles
            if a.agent_id in self.monitor.tracks and self.monitor.tracks[a.agent_id].state == "rear"
        ]
        if len(rear) != 1:
            return result
        line = self._active_line
        start = line.project(Point(ego.x, ego.y))
        points = [
            line.interpolate(s).coords[0]
            for s in np.linspace(
                start, line.length, max(2, math.ceil((line.length - start) / 0.5) + 1)
            )
        ]
        speed = float(np.max(self._active_route.velocity))
        if not can_reach_refuge(
            points, ego, rear[0], speed, self.clearance, self.drivable, self.departure_refuge
        ):
            return result
        # Keep the unmodified five-second dwell for every other actor.
        others = [a for a in actors if a is not rear[0]]
        if stopping_conflict(points, ego, others, speed, self.clearance, self.drivable) != "clear":
            return result
        self.extensions += 1
        return replace(result, feasible=True, reason="forward_stop_available")


class Monitored(Baseline):
    skill_type = DepartureSkills

    def __init__(self, *args, **kwargs):
        self.monitor = DepartureMonitor()
        super().__init__(*args, **kwargs)
        self.skills.monitor = self.monitor
        self.tried = set()

    def context(self, ex):
        base = super().context(ex)
        if self.monitor.update(self.line, ex.pm.ego_vehicle, ex.pm.agent_vehicles, base):
            return replace(base, yield_required=True)
        if not base.fresh() or base.observed_at != self.monitor.stamp:
            return base
        ego = ex.pm.ego_vehicle
        for a in ex.pm.agent_vehicles:
            t = self.monitor.tracks.get(a.agent_id)
            if t is None:
                continue
            if (
                t.state == "parked_candidate"
                and self.skills.departure_refuge is None
                and a.agent_id not in self.tried
                and abs(ego.velocity) < 0.05
            ):
                self.tried.add(a.agent_id)
                candidate = find_refuge(self.nominal, ego, a, self.area, self.skills.clearance)
                if candidate is not None:
                    proposal = route_plan(candidate.path, self.spec.speed)
                    if (
                        self.skills._route_check(ex, self.action, proposal=proposal, context=base)
                        == "clear"
                    ):
                        self.skills.routes[self.action] = proposal
                        self.skills.lines[self.action] = LineString(candidate.path)
                        self.skills.departure_refuge = candidate
            refuge = self.skills.departure_refuge
            if t.state == "rear" and refuge is not None and refuge.actor_id == a.agent_id:
                delta = self.line.project(Point(refuge.center)) - self.line.project(
                    Point(ego.x, ego.y)
                )
                if -1.25 <= delta <= 2:
                    return replace(base, yield_required=True)
        return base

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        row["departure"] = {str(k): t.state for k, t in self.monitor.tracks.items()}
        row["extensions"] = self.skills.extensions
        row["refuge"] = self.skills.departure_refuge is not None
        return row
