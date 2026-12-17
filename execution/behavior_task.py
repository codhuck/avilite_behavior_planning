"""Executor-owned rule behavior with stopped, acknowledged skill transitions."""

from __future__ import annotations

import math
import uuid
from abc import abstractmethod
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from ..planning.behavior_policy import (
    ActionAssessment,
    BehaviorAction,
    BehaviorContext,
    RuleBehaviorPolicy,
)
from ..planning.task_model import MissionAction
from .adaptive_mission import MissionSkills, SkillRequest
from .mission_runtime import MotionHoldTask, hold_motion, release_motion, supports_missions

if TYPE_CHECKING:
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy
    from avlite.c40_execution.c43_task_strategy import StackEvent
    from avlite.c50_common.c52_world_sensor_datatypes import SensorFrame


class BehaviorSkills(MissionSkills):
    """Adapters must validate start and acknowledge cancellation at standstill."""

    @abstractmethod
    def context(self, executer: ExecutionStrategy) -> BehaviorContext:
        """Read current observations, never future scenario events."""

    @abstractmethod
    def assess(
        self, executer: ExecutionStrategy, action: BehaviorAction, context: BehaviorContext
    ) -> ActionAssessment:
        """Report readiness, feasibility and a reason without changing the stack."""

    def continue_follow(self, executer: ExecutionStrategy, request: SkillRequest) -> bool:
        """Optionally relabel a running bypass on its already installed follow suffix.

        Must preserve the controller, plan, request identity and stack ownership.
        This is not permission to replace a planner while moving.
        """
        return False


class RuleBehaviorTask(MotionHoldTask, abstract=True):
    """Explicitly configured synchronous baseline; not a default GUI strategy.

    Yield/wait interrupt a maneuver but preserve its intent. Stack replacement
    starts only after both world and perception report a physical standstill.
    Cancel, timeout and adapter errors latch a stop until a new task is created.
    """

    def __init__(self, skills: BehaviorSkills, *, action_timeout: float = 120.0) -> None:
        if not isinstance(skills, BehaviorSkills):
            raise TypeError("Expected BehaviorSkills")
        if not math.isfinite(action_timeout) or action_timeout <= 0:
            raise ValueError("Expected a positive finite action timeout")
        self.skills = skills
        self.action_timeout = action_timeout
        self.policy = RuleBehaviorPolicy()
        self.pending = None
        self._queued = None
        self.committed = None
        self.state, self.reason = "IDLE", "not_started"
        self.history = []
        self.assessments = {}
        self.tree_trace = []
        self.last_context = None
        self._owner = self._world = self._map = self._pm = None
        self._epoch = uuid.uuid4().hex
        self._serial = 0
        self._last_time = -1.0
        self._cancel_requested = False

    def _event(self, ex, state, reason, **fields):
        self.state, self.reason = state, reason
        self.history.append(
            dict(time=float(ex.elapsed_sim_time), state=state, reason=reason, **fields)
        )

    @staticmethod
    def stopped(ex: ExecutionStrategy) -> bool:
        poses = (ex.pm.ego_vehicle, ex.world.get_ego_state())
        return all(
            all(math.isfinite(v) for v in (p.x, p.y, p.theta, p.velocity))
            and abs(p.velocity) <= 0.02
            for p in poses
        )

    def execute(self, executer: ExecutionStrategy, event: StackEvent | None = None) -> None:
        # Start through TaskRunner: parking's public API requires this boundary.
        # The preceding simulation step remains under a motion hold.
        request = self._queued
        if request is None or self._cancel_requested or self.state != "STARTING":
            return
        try:
            if not self.stopped(executer):
                raise ValueError("Skill start requires standstill")
            context = self.skills.context(executer)
            if request.action.name not in {"wait", "yield"} and (
                not context.fresh()
                or not 0 <= executer.elapsed_sim_time - context.observed_at <= 0.3
            ):
                raise ValueError("Observation expired before skill start")
            self.skills.start(executer, request)
            self.pending, self._queued = request, None
            action = BehaviorAction(request.action.name)
            if action in {BehaviorAction.BYPASS, BehaviorAction.PARK}:
                self.committed = action
            elif action == BehaviorAction.FOLLOW:
                self.committed = None
            self._event(
                executer,
                "RUNNING",
                self.reason,
                action=action.value,
                request_id=request.request_id,
                assessments=self.assessments,
                tree_trace=self.tree_trace,
            )
            if action not in {BehaviorAction.WAIT, BehaviorAction.YIELD}:
                release_motion(executer, self)
        except Exception as exc:
            self._fail(executer, f"{type(exc).__name__}:{exc}")

    def before_step(self, ex: ExecutionStrategy, *, tasks_enabled: bool = True) -> None:
        if self._owner is None:
            if not supports_missions(ex):
                raise ValueError("Behavior task requires synchronous lifecycle hooks")
            self._owner, self._world, self._map, self._pm = ex, ex.world, ex.pm.map, ex.pm
        now = float(ex.elapsed_sim_time)
        if (
            ex is not self._owner
            or ex.world is not self._world
            or ex.pm is not self._pm
            or ex.pm.map is not self._map
            or not math.isfinite(now)
            or now < self._last_time
        ):
            self._fail(ex, "execution_context_changed")
        self._last_time = now
        if not tasks_enabled:
            self._cancel_requested = True
        if self._cancel_requested:
            hold_motion(ex, self, "cancel_requested")
            if self.stopped(ex) and self.state != "CANCELLED":
                try:
                    self._cancel_active(ex)
                    self._event(ex, "CANCELLED", "cancel_acknowledged")
                except Exception as exc:
                    self._fail(ex, f"cancel_failed:{type(exc).__name__}:{exc}")
        context = self.last_context
        if (
            self.state in {"IDLE", "STARTING", "CANCELLING", "BLOCKED", "CANCELLED", "COMPLETE"}
            or context is None
            or not context.fresh()
            or not 0 <= now - context.observed_at <= 0.3
        ):
            hold_motion(ex, self, self.reason)

    def _fail(self, ex, reason):
        hold_motion(ex, self, reason)
        if self.state != "BLOCKED":
            self._event(ex, "BLOCKED", reason)

    def _cancel_active(self, ex):
        self._queued = None
        if self.pending is not None:
            self.skills.cancel(ex, self.pending)
            self.history.append(
                dict(
                    time=float(ex.elapsed_sim_time),
                    state="SKILL_CANCELLED",
                    reason="standstill_acknowledged",
                    request_id=self.pending.request_id,
                    action=self.pending.action.name,
                )
            )
            self.pending = None

    def cancel(self, ex: ExecutionStrategy) -> None:
        """Request cancellation; acknowledgement requires an executor tick."""
        self._cancel_requested = True
        hold_motion(ex, self, "cancel_requested")

    def prepare_reset(self, ex: ExecutionStrategy) -> None:
        # A reset must not silently re-arm a previously cancelled mission.
        self._cancel_requested = True
        if self.pending is not None:
            if not self.stopped(ex):
                raise ValueError("Stop before resetting an active behavior task")
            self._cancel_active(ex)
        hold_motion(ex, self, "reset_requires_new_task")
        self._event(ex, "CANCELLED", "reset_requires_new_task")

    def before_replan(self, ex: ExecutionStrategy, sensors: SensorFrame | None = None) -> None:
        if self.state in {"STARTING", "BLOCKED", "CANCELLED", "COMPLETE"} or self._cancel_requested:
            return
        try:
            self.skills.observe_sensors(ex, sensors)
            context = self.skills.context(ex)
            if not isinstance(context, BehaviorContext):
                raise TypeError("Invalid behavior context")
            if not math.isclose(context.stamp, float(ex.elapsed_sim_time), abs_tol=1e-6):
                raise ValueError("Behavior context is not from this tick")
            self.last_context = context
            if self.pending is not None and context.stamp > self.pending.deadline:
                raise ValueError("Skill execution timeout")
            if self.pending is not None and self.state != "CANCELLING":
                self.skills.before_step(ex, self.pending)
                if (
                    self.pending.action.name == "bypass"
                    and context.fresh()
                    and not context.yield_required
                    and not context.parking_requested
                    and not getattr(ex, "motion_holds", {})
                    and self.skills.continue_follow(ex, self.pending)
                ):
                    self.pending = replace(
                        self.pending,
                        action=replace(self.pending.action, name="follow", goal="follow"),
                    )
                    self.committed = None
                    self._event(
                        ex,
                        "RUNNING",
                        "route_continuation",
                        action="follow",
                        request_id=self.pending.request_id,
                        same_stack=True,
                    )
                report = self.skills.poll(ex, self.pending)
                if report is not None:
                    if report.request_id != self.pending.request_id:
                        raise ValueError("Stale skill result")
                    staged = self.pending.action.goal == "approach"
                    if report.outcome != "success":
                        raise ValueError(f"Skill failed: {report.outcome}")
                    action = BehaviorAction(self.pending.action.name)
                    hold_motion(ex, self, "skill_complete")
                    self._cancel_active(ex)
                    self.committed = None
                    self._event(
                        ex,
                        "IDLE",
                        "approach_complete" if staged else "skill_complete",
                        action=action.value,
                    )
                    if action == BehaviorAction.PARK or (
                        action == BehaviorAction.FOLLOW
                        and not staged
                        and not context.parking_requested
                    ):
                        self._event(ex, "COMPLETE", "goal_reached", action=action.value)
                        return
            assessments = {a: self.skills.assess(ex, a, context) for a in BehaviorAction}
            self.assessments = {a.value: asdict(v) for a, v in assessments.items()}
            decision, self.tree_trace = self.policy.choose(context, assessments, self.committed)
            if self.state == "CANCELLING":
                if not self.stopped(ex):
                    return
                self._cancel_active(ex)
            if self.pending is not None:
                if self.pending.action.name == decision.action.value:
                    if decision.action in {BehaviorAction.WAIT, BehaviorAction.YIELD}:
                        hold_motion(ex, self, decision.reason)
                    else:
                        release_motion(ex, self)
                    self.reason = decision.reason
                    return
                hold_motion(ex, self, decision.reason)
                self._event(ex, "CANCELLING", decision.reason, target=decision.action.value)
                if not self.stopped(ex):
                    return
                self._cancel_active(ex)
            if not self.stopped(ex):
                hold_motion(ex, self, "start_requires_standstill")
                return
            if not assessments[decision.action].allowed:
                raise ValueError(f"Fallback unavailable: {assessments[decision.action].reason}")
            self._serial += 1
            action = MissionAction(
                decision.action.value,
                "execute",
                self.action_timeout,
                ("success", "failure"),
                goal="approach" if decision.reason == "approach_refuge" else decision.action.value,
            )
            request = SkillRequest(
                f"{self._epoch}-{self._serial}",
                action,
                context.stamp,
                context.stamp + self.action_timeout,
            )
            hold_motion(ex, self, "starting_skill")
            self._queued = request
            self._event(ex, "STARTING", decision.reason, action=action.name)
        except Exception as exc:
            self._fail(ex, f"{type(exc).__name__}:{exc}")
