"""Controlled wait-versus-bypass interventions through the normal skill executor."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from shapely.geometry import Point, box

from ..planning.behavior_policy import (
    ActionAssessment,
    BehaviorAction,
    BehaviorDecision,
    RuleBehaviorPolicy,
)
from .behavior_choices import BehaviorChoiceFixture, ChoiceCase, ReadinessFaultSkills
from .rule_behavior import route_plan


@dataclass(frozen=True)
class CounterfactualCase:
    """Hidden scenario settings; never pass this object to a selector as features."""

    name: str
    bus_departure: float
    traffic_start: float
    preparation_delay: float
    speed: float = 3.0
    horizon: float = 70.0
    decision_time: float = 1.0
    continuous_bypass: bool = False
    reactive_bus: bool = False
    moving_checkpoint: bool = False
    settle_seconds: float = 0.0
    allow_rejoin: bool = False
    timed_clearance: bool = False
    cancellation_clearance: bool = False
    smooth_cancellation: bool = False
    admission_guard: bool = False
    sustained_gap: bool = False
    mission_deadline: float | None = None
    compact_bypass: bool = False
    stage_approach: bool = False
    wide_clearance: bool = False

    def __post_init__(self):
        if self.mission_deadline is not None and (
            not self.sustained_gap or not self.decision_time < self.mission_deadline <= self.horizon
        ):
            raise ValueError("Mission deadline requires a sustained gap and an observable finish")
        if self.wide_clearance and not self.compact_bypass:
            raise ValueError("Wide clearance requires compact bypass")
        if self.stage_approach and (not self.compact_bypass or not self.sustained_gap):
            raise ValueError("Approach requires compact bypass and sustained gap")
        if self.compact_bypass and not self.continuous_bypass:
            raise ValueError("Compact bypass requires a continuous route")
        values = tuple(v for k, v in asdict(self).items() if k not in {"name", "mission_deadline"})
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Parameters must be finite")
        if not (
            self.bus_departure > self.decision_time > 0
            and self.traffic_start >= 60
            and self.preparation_delay >= 0
            and 0 < self.speed <= 5
            and self.horizon > self.bus_departure
            and 0 <= self.settle_seconds <= 10
        ):
            raise ValueError("Invalid counterfactual case")


def counterfactual_cases():
    """A declared pilot grid, including uninformative cases and failures."""
    return [
        CounterfactualCase(
            f"bus-{departure}-traffic-{start}-delay-{delay}", departure, start, delay
        )
        for departure in (8, 16, 24)
        for start in (80, 140, 200)
        for delay in (0, 4)
    ]


def transition_cases():
    """Factorial regression plus a declared set of moving decision checkpoints."""
    cases = []
    for traffic in (140, 200):
        for continuous in (False, True):
            for reactive in (False, True):
                cases.append(
                    CounterfactualCase(
                        f"transition-{traffic}-continuous-{int(continuous)}-reactive-{int(reactive)}",
                        16,
                        traffic,
                        0,
                        continuous_bypass=continuous,
                        reactive_bus=reactive,
                        settle_seconds=5,
                    )
                )
    for speed in (2.0, 3.0):
        for traffic in (100, 160, 220):
            for delay in (0, 4):
                cases.append(
                    CounterfactualCase(
                        f"moving-{speed:g}-traffic-{traffic}-delay-{delay}",
                        16,
                        traffic,
                        delay,
                        speed=speed,
                        horizon=85,
                        decision_time=1.5,
                        continuous_bypass=True,
                        reactive_bus=True,
                        moving_checkpoint=True,
                        settle_seconds=5,
                    )
                )
    return cases


class InterventionPolicy:
    """Fix the initial intent; preserve guards, commitment and normal continuation.

    wait_for_bus holds until current observations show the obstruction moving.
    request_bypass requests preparation, waits when unavailable and reconsiders
    feasibility on every tick. Neither intervention overrides a yield or starts
    an infeasible skill. The shared prefix either waits or follows a short
    approach before the intervention checkpoint.
    """

    def __init__(self, moving_prefix=False):
        self.intent = None
        self.moving_prefix = moving_prefix
        self.baseline = RuleBehaviorPolicy()

    def choose(self, context, assessments, committed=None):
        decision, trace = self.baseline.choose(context, assessments, committed)
        if not context.fresh() or context.yield_required or committed is not None:
            return decision, trace
        if self.intent is None and self.moving_prefix:
            action = (
                BehaviorAction.FOLLOW
                if assessments[BehaviorAction.FOLLOW].allowed
                else BehaviorAction.WAIT
            )
            return BehaviorDecision(action, "controlled_approach"), trace
        if self.intent is None or (self.intent == "wait_for_bus" and context.blocked):
            return BehaviorDecision(BehaviorAction.WAIT, "controlled_wait"), trace
        return decision, trace


class PreparationSkills(ReadinessFaultSkills):
    """Injected preparation window for bypass only; not measured inference time."""

    preparation_started = None
    preparation_delay = 0.0

    def assess(self, ex, action, context):
        if (
            action == BehaviorAction.BYPASS
            and self.preparation_delay > 0
            and (
                self.preparation_started is None
                or context.stamp - self.preparation_started + 1e-9 < self.preparation_delay
            )
        ):
            return ActionAssessment(False, False, "injected_bypass_preparation")
        return super().assess(ex, action, context)


class CounterfactualFixture(BehaviorChoiceFixture):
    """A bus departs into the ego lane; an oncoming vehicle follows a fixed script."""

    def __init__(self, case: CounterfactualCase):
        self.spec = case
        super().__init__(ChoiceCase(case.name, "bus", speed=case.speed, traffic_speed=3))
        routes = self.skills.routes
        continuation_s = None
        approach_route = None
        if case.continuous_bypass:
            # Construct a single surveyed path to the common destination. Only
            # its semantic phase changes at the old endpoint; no stack switch.
            points = np.asarray(routes[BehaviorAction.BYPASS].path)
            if case.compact_bypass:
                # Fixed route options on the same surface. A longer entry
                # and wider offset provide clearance for a full-size bus.
                lateral, entry = (4.35, 21) if case.wide_clearance else (4.2, 20)
                x = points[:, 0]
                up = np.clip((x - 10) / entry, 0, 1)
                down = np.clip((x - 36) / 20, 0, 1)
                points = np.c_[x, lateral * (up**2 * (3 - 2 * up) - down**2 * (3 - 2 * down))]
                if case.stage_approach:
                    approach_route = route_plan(points[x <= 10], case.speed)
            continuation_s = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            tail = np.asarray(routes[BehaviorAction.FOLLOW].path)
            points = np.vstack([points, tail[tail[:, 0] > points[-1, 0] + 1e-6]])
            routes[BehaviorAction.BYPASS] = route_plan(points, case.speed)
        self.skills = PreparationSkills(
            routes,
            self.area,
            self.context,
            road_rules=False,
            bypass_continuation_s=continuation_s,
            allow_rejoin=case.allow_rejoin,
            timed_clearance=case.timed_clearance,
            cancellation_clearance=case.cancellation_clearance,
            smooth_cancellation=case.smooth_cancellation,
            admission_guard=case.admission_guard,
            sustained_gap=case.sustained_gap,
            mission_deadline=case.mission_deadline,
            approach_route=approach_route,
            refuge=box(-5, -2.2, 86, 2.1),
        )
        self.task.skills = self.skills
        self.skills.preparation_delay = case.preparation_delay
        self.task.policy = InterventionPolicy(case.moving_checkpoint)
        self.decision_stamp = None
        self.bus_last_time = 0.0
        self.bus_braking_events = 0
        self._follow_route = self.skills.routes[BehaviorAction.FOLLOW]
        self._follow_line = self.skills.lines[BehaviorAction.FOLLOW]
        if case.moving_checkpoint:
            # A safe prefix ends before the bus. Candidate definitions are
            # restored after the shared checkpoint, before either intervention.
            from shapely.geometry import LineString

            approach = route_plan(np.c_[np.linspace(0, 6, 25), np.zeros(25)], case.speed)
            self.skills.routes[BehaviorAction.FOLLOW] = approach
            self.skills.lines[BehaviorAction.FOLLOW] = LineString(approach.path)

    def tick(self, *, perceive=True):
        # Fixed 5 Hz planning, 20 Hz perception/control/physics for all alternatives.
        return super().tick(perceive=perceive, replan_dt=0.2)

    def actors_at(self, now):
        # This script belongs to the simulator. The policy receives only actors
        # at the present tick, without departure times or future traffic paths.
        elapsed = max(0.0, now - self.spec.bus_departure)
        if self.spec.reactive_bus:
            dt = max(0.0, now - self.bus_last_time)
            target = self.spec.speed if now >= self.spec.bus_departure else 0.0
            ego = self.ex.world.get_ego_state()
            if (
                ego.x > self.bus.x
                and abs(ego.y - self.bus.y) < (ego.width + self.bus.width) / 2 + 0.3
            ):
                gap = ego.x - self.bus.x - (ego.length + self.bus.length) / 2
                target = min(target, max(0.0, (gap - 2.0) / 1.5))
            old = self.bus.velocity
            self.bus.velocity = max(0.0, old + float(np.clip(target - old, -3 * dt, 1.2 * dt)))
            self.bus.x += (old + self.bus.velocity) * dt / 2
            self.bus_braking_events += int(self.bus.velocity < old - 1e-8)
            self.bus_last_time = now
        else:
            self.bus.x = 32 + self.spec.speed * elapsed
            self.bus.velocity = self.spec.speed if now >= self.spec.bus_departure else 0.0
        traffic = self.traffic[0]
        traffic.x = self.spec.traffic_start - self.case.traffic_speed * now
        return [a for a in (self.bus, traffic) if -10 < a.x < 250]

    def prepare_checkpoint(self):
        while self.ex.elapsed_sim_time + 1e-9 < self.spec.decision_time:
            self.tick()
        if self.task.state != "RUNNING":
            raise RuntimeError("Checkpoint requires an active skill")
        moving = self.spec.moving_checkpoint
        if (moving and self.ex.ego_state.velocity <= 0.1) or (
            not moving and not self.task.stopped(self.ex)
        ):
            raise RuntimeError("Checkpoint did not reach the declared motion state")
        if self.task.pending.action.name != ("follow" if moving else "wait"):
            raise RuntimeError("Unexpected checkpoint skill")
        return self.checkpoint()

    def checkpoint(self):
        """Auditable projection; fork, not this projection, preserves full memory."""
        ex = self.ex
        controller = ex.controller
        return dict(
            time=ex.elapsed_sim_time,
            ego=asdict(ex.ego_state),
            perceived_ego=asdict(ex.pm.ego_vehicle),
            actors=[asdict(a) for a in ex.pm.agent_vehicles],
            observed_at=getattr(ex.pm, "behavior_observed_at", None),
            task=dict(
                state=self.task.state,
                reason=self.task.reason,
                pending=asdict(self.task.pending) if self.task.pending else None,
                queued=asdict(self.task._queued) if self.task._queued else None,
                serial=self.task._serial,
                committed=self.task.committed,
                cancel_requested=self.task._cancel_requested,
                history=self.task.history.copy(),
            ),
            controller=dict(
                kind=type(controller).__name__,
                velocity_integral=getattr(controller, "cte_v_sum", None),
                command=asdict(ex._last_cmd) if ex._last_cmd is not None else None,
            ),
            planners=dict(
                global_kind=type(ex.global_planner).__name__,
                local_kind=type(ex.local_planner).__name__,
            ),
            holds=sorted(ex.motion_holds.values()),
            active_skill=self.skills.active,
            script_time=ex.elapsed_sim_time,
            reactive_state=dict(
                last_time=self.bus_last_time, braking_steps=self.bus_braking_events
            ),
            prefix=self.records.copy(),
        )

    def features(self):
        """Observable prefix only. No hidden departure or future ready time."""
        ex = self.ex
        return dict(
            **(
                {"remaining_seconds": self.spec.mission_deadline - ex.elapsed_sim_time}
                if self.spec.mission_deadline is not None
                else {}
            ),
            simulation_time=ex.elapsed_sim_time,
            observation_age=ex.elapsed_sim_time - ex.pm.behavior_observed_at,
            ego=[ex.ego_state.x, ex.ego_state.y, ex.ego_state.theta, ex.ego_state.velocity],
            actors=[
                [a.agent_id, a.x, a.y, a.theta, a.velocity, a.length, a.width]
                for a in ex.pm.agent_vehicles
            ],
            active_action=self.task.pending.action.name,
            active_age=ex.elapsed_sim_time - self.task.pending.started_at,
            bypass_ready=self.skills.assess(ex, BehaviorAction.BYPASS, self.context(ex)).ready,
            route_progress=self._follow_line.project(Point(ex.ego_state.x, ex.ego_state.y)),
        )

    def intervene(self, intent):
        if intent not in {"wait_for_bus", "request_bypass"} or self.decision_stamp is not None:
            raise ValueError("Expected one declared intervention per checkpoint")
        self.decision_stamp = self.ex.elapsed_sim_time
        self.skills.routes[BehaviorAction.FOLLOW] = self._follow_route
        self.skills.lines[BehaviorAction.FOLLOW] = self._follow_line
        self.task.policy.intent = intent
        if intent == "request_bypass":
            self.skills.preparation_started = self.decision_stamp
            self.skills.preparation_delay = self.spec.preparation_delay

    def finish(self):
        while self.ex.elapsed_sim_time + 1e-9 < self.spec.horizon:
            row = self.tick()
            if self.task.state in {"COMPLETE", "BLOCKED", "CANCELLED"} or row["collision"]:
                break
        finished_at = self.ex.elapsed_sim_time
        completed = self.task.state == "COMPLETE"
        if completed:
            while self.ex.elapsed_sim_time + 1e-9 < finished_at + self.spec.settle_seconds:
                row = self.tick()
                if row["collision"]:
                    break
        contacts = any(r["collision"] for r in self.records)
        outside = any(r["outside"] for r in self.records)
        return dict(
            completed=completed,
            safe_completion=completed and not contacts and not outside,
            collision=contacts,
            outside=outside,
            state=self.task.state,
            reason=self.task.reason,
            elapsed=finished_at - self.decision_stamp,
            observation_elapsed=self.ex.elapsed_sim_time - self.decision_stamp,
            post_completion_collision=completed
            and any(r["collision"] and r["time"] > finished_at for r in self.records),
            timeout=not completed and self.ex.elapsed_sim_time + 1e-9 >= self.spec.horizon,
            history=self.task.history,
            telemetry=self.records,
            bus_braking_steps=self.bus_braking_events,
            continuation_events=sum(h.get("same_stack", False) for h in self.task.history),
            gap_starts=self.skills.gap_starts,
            launch_history=[asdict(d) for d in self.skills.launch_history],
            on_time=completed
            and not contacts
            and not outside
            and finished_at <= (self.spec.mission_deadline or self.spec.horizon) + 1e-9,
            last_gap=asdict(self.skills.last_gap) if self.skills.last_gap else None,
            max_y=max(r["y"] for r in self.records),
            admission_checks=self.skills.admission_checks,
            admission_denials=self.skills.admission_denials,
            last_admission=asdict(self.skills.last_admission)
            if self.skills.last_admission
            else None,
        )
