"""Experimental rolling departure check on the surveyed S bend."""

import math
from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry import Point

from ..planning.behavior_policy import BehaviorAction
from ..planning.departure_monitor import can_reach_refuge
from ..planning.occlusion import VisibilityMonitor, terminal_margin
from ..planning.route_clearance import route_conflict
from ..planning.route_stopping import stopping_conflict
from .approach_yield import Approach
from .departure_monitor import DepartureCase, DepartureSkills
from .rule_behavior import FixtureObservations


class RollingSkills(DepartureSkills):
    cruise_since = None
    last_sample = None
    rolling_checks = 0
    rolling_clear = 0
    terminal_vetoes = 0
    uncertain = False

    def sample(self, ego, context):
        now = context.observed_at
        if (
            not context.fresh(0.2)
            or self.uncertain
            or self.active != BehaviorAction.FOLLOW
            or self._active_route is None
            or self._active_rejoin
            or context.yield_required
            or context.blocked
            or context.parking_requested
            or not ego.velocity >= 0.8 * max(0.5, float(np.max(self._active_route.velocity)))
        ):
            self.cruise_since = None
        elif (
            self.cruise_since is None
            or self.last_sample is None
            or not 0 <= now - self.last_sample <= 0.21
        ):
            self.cruise_since = now
        self.last_sample = now

    def _route_check(self, ex, action, *, proposal=None, rejoin=False, context=None):
        reason = super()._route_check(ex, action, proposal=proposal, rejoin=rejoin, context=context)
        refuge = self.departure_refuge
        if (
            reason not in ("stopped_body_conflict", "predicted_route_conflict")
            or proposal is not None
            or rejoin
            or self._active_rejoin
            or self.active != action
            or action != BehaviorAction.FOLLOW
            or context is None
            or not context.fresh(0.2)
            or context.yield_required
            or context.blocked
            or context.parking_requested
            or self.uncertain
            or self.cruise_since is None
            or self.last_sample != context.observed_at
            or context.observed_at - self.cruise_since < 0.4
            or refuge is None
            or self.monitor is None
            or ex.motion_holds
        ):
            return reason
        ego = ex.pm.ego_vehicle
        line = self._active_line
        start = line.project(Point(ego.x, ego.y))
        speed = max(0.5, float(np.max(self._active_route.velocity)))
        rear = [
            a
            for a in ex.pm.agent_vehicles
            if a.agent_id in self.monitor.tracks and self.monitor.tracks[a.agent_id].state == "rear"
        ]
        if (
            len(rear) != 1
            or rear[0].agent_id != refuge.actor_id
            or not 0 < rear[0].velocity <= 2.0
            or math.cos(rear[0].theta - refuge.heading) < math.cos(0.02)
            or ego.velocity < 0.8 * speed
        ):
            return reason
        distance = line.project(Point(refuge.center)) - start
        if reason == "stopped_body_conflict" and distance > 2.5:
            return reason
        points = [
            line.interpolate(s).coords[0]
            for s in np.linspace(
                start, line.length, max(2, math.ceil((line.length - start) / 0.5) + 1)
            )
        ]
        others = [a for a in ex.pm.agent_vehicles if a is not rear[0]] + list(
            ex.pm.static_obstacles
        )
        if stopping_conflict(points, ego, others, speed, self.clearance, self.drivable) != "clear":
            return reason
        if reason == "predicted_route_conflict":
            # The full route can be blocked downstream of the refuge. Retain
            # only the protected prefix while a forward stop is still possible.
            if (
                distance > 2.5
                and route_conflict(points, ego, others, speed, self.clearance, self.drivable)[0]
                == "clear"
                and can_reach_refuge(
                    points, ego, rear[0], speed, self.clearance, self.drivable, refuge
                )
            ):
                self.extensions += 1
                return "clear"
            return reason
        self.rolling_checks += 1
        if (
            not terminal_margin(
                points, ego, rear[0], speed, self.clearance, context.stamp - context.observed_at
            )
            > 0
        ):
            self.terminal_vetoes += 1
            return reason
        # Already at cruise. Budget one decision interval plus observation age
        # instead of a launch from rest. Keep braking and stopped dwell intact.
        if (
            stopping_conflict(
                points,
                ego,
                rear,
                speed,
                self.clearance,
                self.drivable,
                startup_seconds=0.2 + (context.stamp - context.observed_at),
            )
            != "clear"
        ):
            return reason
        self.rolling_clear += 1
        return "clear"


@dataclass(frozen=True)
class LossCase(DepartureCase):
    hide_at: float = 2.6
    duration: float | None = 0.8
    change_id: bool = False
    ambiguous_seconds: float = 0.0


class _Masked(FixtureObservations, abstract=True):
    """Inject detector faults only. World actors remain present for scoring."""

    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        c = self.case
        age = float(pm.simulation_time) - c.hide_at
        if age >= -1e-8:
            observed = []
            for a in pm.agent_vehicles:
                if a.agent_id != 3:
                    observed.append(a)
                elif c.duration is not None and age >= c.duration - 1e-8:
                    observed.append(replace(a, agent_id=73) if c.change_id else a)
                    if age < c.duration + c.ambiguous_seconds - 1e-8:
                        observed.append(replace(a, x=a.x + 0.04, agent_id=74))
            pm.agent_vehicles = observed
        super().perceive(perception_model, sensors)


class MaskedApproach(Approach):
    def __init__(self, case, *args, **kwargs):
        super().__init__(case, *args, **kwargs)
        if isinstance(case, LossCase):
            self.ex.perception = _Masked(self.ex.pm)
            self.ex.perception.case = case

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        row["theta"] = self.ex.ego_state.theta
        row["visible"] = [a.agent_id for a in self.ex.pm.agent_vehicles]
        return row


class Rolling(MaskedApproach):
    skill_type = RollingSkills

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.monitor = self.skills.monitor = VisibilityMonitor()
        self.rear_sample = None
        self.protected = False

    def _protected_prefix(self, ex, base):
        """No blind stop across the departing vehicle's line of travel."""
        m = self.monitor
        ego = ex.pm.ego_vehicle
        refuge = self.skills.departure_refuge
        sample = self.rear_sample
        if (
            sample is None
            or self.encounter != "continue"
            or m.holding
            or m.ambiguous
            or m.missing != {sample.agent_id}
            or refuge is None
            or not base.fresh()
            or base.blocked
            or base.parking_requested
            or base.yield_required
            or self.skills.active != self.action
            or self.skills._active_rejoin
            or ex.motion_holds
        ):
            return False
        line = self.skills._active_line
        start = line.project(Point(ego.x, ego.y))
        if line.project(Point(refuge.center)) - start <= 2.5:
            return False
        age = base.stamp - m.tracks[sample.agent_id].seen
        # Upper bound under this fixture's straight, 2 m/s motion model.
        bound = replace(
            sample,
            x=sample.x + 2 * age * math.cos(sample.theta),
            y=sample.y + 2 * age * math.sin(sample.theta),
            velocity=2.0,
        )
        points = [
            line.interpolate(s).coords[0]
            for s in np.linspace(
                start, line.length, max(2, math.ceil((line.length - start) / 0.5) + 1)
            )
        ]
        return can_reach_refuge(
            points,
            ego,
            bound,
            float(np.max(self.skills._active_route.velocity)),
            self.skills.clearance,
            self.area,
            refuge,
        )

    def _observe(self, ex, base):
        hold = super()._observe(ex, base)
        self.skills.uncertain = bool(self.monitor.missing)
        self.skills.sample(ex.pm.ego_vehicle, base)
        if not self.monitor.missing and base.fresh():
            self.rear_sample = next(
                (
                    a
                    for a in ex.pm.agent_vehicles
                    if a.agent_id == self.monitor.prepared_id
                    and a.agent_id in self.monitor.tracks
                    and self.monitor.tracks[a.agent_id].state == "rear"
                ),
                None,
            )
        self.protected = self._protected_prefix(ex, base)
        return hold and not self.protected

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        row["protected"] = self.protected
        row["rolling_checks"] = self.skills.rolling_checks
        row["rolling_clear"] = self.skills.rolling_clear
        row["terminal_vetoes"] = self.skills.terminal_vetoes
        row["missing"] = sorted(self.monitor.missing)
        row["ambiguous"] = sorted(self.monitor.ambiguous)
        row["recovered"] = self.monitor.recovered
        return row
