"""Observe the neighbour while approaching and recheck the exit at the refuge."""

import math
from dataclasses import dataclass, replace

from shapely.geometry import Point

from ..execution.switch_task import stack_boundary
from ..planning.approach_yield import ApproachMonitor, approach_refuge
from .departure_monitor import Baseline, DepartureCase, Monitored
from .moving_refresh import install_path
from .rule_behavior import FixtureObservations


class Approach(Monitored):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.monitor = self.skills.monitor = ApproachMonitor()
        self.prepared = "pending"
        self.exit_clear = False
        self.encounter = None

    def _prepare(self, ex, base, a):
        ego = ex.pm.ego_vehicle
        skills = self.skills
        if (
            self.task.state != "RUNNING"
            or skills.active != self.action
            or skills._active_rejoin
            or ex.motion_holds
            or not self.task.pending
            or skills.request_id != self.task.pending.request_id
            or base.blocked
            or base.yield_required
            or base.parking_requested
        ):
            return
        candidate = approach_refuge(
            skills._active_route.path, skills._active_line, ego, a, self.area, skills.clearance
        )
        if candidate is None:
            self.prepared = "no_refuge"
            return
        with stack_boundary(ex):
            skills._check_owner(ex)
            self.prepared, _ = install_path(self, base, candidate.path, 1.2)
            if self.prepared == "clear":
                skills.routes[self.action] = skills._active_route
                skills.lines[self.action] = skills._active_line
                skills.departure_refuge = candidate
                self.monitor.prepared_id = a.agent_id

    def _observe(self, ex, base):
        return self.monitor.update(self.line, ex.pm.ego_vehicle, ex.pm.agent_vehicles, base)

    def context(self, ex):
        base = Baseline.context(self, ex)
        ego = ex.pm.ego_vehicle
        hold = self._observe(ex, base)
        if not base.fresh() or base.observed_at != self.monitor.stamp:
            return replace(base, yield_required=hold or base.yield_required)
        refuge = self.skills.departure_refuge
        if refuge and self.monitor.prepared_id != refuge.actor_id:
            self.skills.departure_refuge = replace(refuge, actor_id=self.monitor.prepared_id)
        for a in ex.pm.agent_vehicles:
            t = self.monitor.tracks.get(a.agent_id)
            if t is None:
                continue
            if (
                t.state == "watch"
                and self.prepared == "pending"
                and t.quiet_since is not None
                and base.observed_at - t.quiet_since >= 0.5
                and not hold
            ):
                self._prepare(ex, base, a)
            refuge = self.skills.departure_refuge
            if (
                refuge
                and refuge.actor_id == a.agent_id
                and t.state in ("rear", "departing", "passed")
            ):
                if self.encounter is None:
                    lead = (ego.x - a.x) * math.cos(a.theta) + (ego.y - a.y) * math.sin(a.theta)
                    required = (
                        (ego.length + a.length) / 2
                        + self.skills.clearance
                        + abs(ego.velocity) * 0.2
                    )
                    self.encounter = "continue" if lead > required else "yield"
                if self.encounter == "yield" and t.state == "rear":
                    hold = True
            if t.state == "rear" and refuge and refuge.actor_id == a.agent_id:
                delta = self.line.project(Point(refuge.center)) - self.line.project(
                    Point(ego.x, ego.y)
                )
                if -1.25 <= delta <= 2:
                    self.exit_clear = (
                        self.skills._route_check(ex, self.action, context=base) == "clear"
                    )
                    if not self.exit_clear:
                        hold = True
        return replace(base, yield_required=True) if hold else base

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        row["prepared"] = self.prepared
        row["relabels"] = self.monitor.relabels
        row["encounter"] = self.encounter
        row["exit_clear"] = self.exit_clear
        return row


@dataclass(frozen=True)
class RelabelCase(DepartureCase):
    change_at: float = 3.0


class Relabelled(Approach):
    """Switch a perception ID without changing the physical actor or scoring."""

    def __init__(self, case, *args, **kwargs):
        super().__init__(case, *args, **kwargs)
        self.ex.perception = _Relabel(self.ex.pm)
        self.ex.perception.change_at = case.change_at


class _Relabel(FixtureObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        super().perceive(perception_model, sensors)
        pm = self.perception_model
        if pm.behavior_observed_at >= self.change_at:
            pm.agent_vehicles = [
                replace(a, agent_id=73) if a.agent_id == 3 else a for a in pm.agent_vehicles
            ]
