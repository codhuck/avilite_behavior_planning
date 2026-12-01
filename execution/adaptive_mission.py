"""Executor-owned mission planning over observable skill results."""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from ..planning.task_model import MissionAction
from ..planning.task_planner import ContingentTaskPlanner, PlanningBudgetExceeded
from .mission_runtime import MotionHoldTask, hold_motion, release_motion, supports_missions

if TYPE_CHECKING:
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy
    from avlite.c40_execution.c43_task_strategy import StackEvent
    from avlite.c50_common.c52_world_sensor_datatypes import SensorFrame


@dataclass(frozen=True)
class SkillRequest:
    request_id: str
    action: MissionAction
    started_at: float
    deadline: float


@dataclass(frozen=True)
class SkillReport:
    request_id: str
    outcome: str


class MissionSkills(ABC):
    """Nonblocking adapters to actual tasks, planners or observation producers.

    start must validate prerequisites/ownership before allowing motion. poll must
    report success only after checking the task's physical postcondition. cancel
    must relinquish control; it cannot report cancellation before it is effective.
    The adapter must not return simulator-only failure labels as observations.
    """

    @abstractmethod
    def start(self, executer: ExecutionStrategy, request: SkillRequest) -> None:
        pass

    @abstractmethod
    def poll(self, executer: ExecutionStrategy, request: SkillRequest) -> SkillReport | None:
        pass

    @abstractmethod
    def cancel(self, executer: ExecutionStrategy, request: SkillRequest) -> None:
        pass

    def before_step(self, executer: ExecutionStrategy, request: SkillRequest) -> None:
        """Refresh holds/observations before control, if the adapter needs it."""

    def observe_sensors(self, executer: ExecutionStrategy, sensors: SensorFrame) -> None:
        """Receive the executor-owned frame; do not advance the world here."""


class AdaptiveMissionTask(MotionHoldTask):
    """Run a configured mission on executors with public motion holds.

    An unconfigured registered task is idle. Configuration is explicit because
    starting a learned mission without matching skill adapters is not meaningful.
    Terminal states retain a motion hold until explicit reset/reconfiguration.
    """

    def __init__(self) -> None:
        self.planner = self.skills = None
        self.pending = None
        self.state = "IDLE"
        self.reason = "not_configured"
        self.history = []
        self.completed = frozenset()
        self.belief = ()
        self.attempts = ()
        self._owner = self._world = None
        self._last_time = None

    def configure(
        self,
        executer: ExecutionStrategy,
        planner: ContingentTaskPlanner,
        skills: MissionSkills,
        deadline: float,
    ) -> None:
        if self.pending is not None:
            raise ValueError("Cancel the active skill before reconfiguration")
        if self._owner is not None and self._owner is not executer:
            raise ValueError("Reset on the original executor before rebinding")
        if not supports_missions(executer):
            raise ValueError("AdaptiveMissionTask requires the motion hold API")
        now = float(executer.elapsed_sim_time)
        if not math.isfinite(now) or not math.isfinite(deadline) or deadline <= now:
            raise ValueError("Mission deadline must be a future simulation time")
        if not isinstance(skills, MissionSkills):
            raise TypeError("Expected a MissionSkills adapter")
        self.planner, self.skills, self.deadline = planner, skills, float(deadline)
        self._owner, self._world = executer, executer.world
        self.belief = planner.model.prior
        self.completed = frozenset()
        self.attempts = (0,) * len(planner.model.actions)
        self.history = []
        self._epoch = uuid.uuid4().hex
        self._last_time = now
        self.state, self.reason = "READY", "configured"
        hold_motion(executer, self, "mission_selection")

    def _record(self, executer, **values):
        now = float(executer.elapsed_sim_time)
        self.history.append(dict(time=now if math.isfinite(now) else None, **values))

    def cancel(self, executer: ExecutionStrategy, reason: str = "operator_cancelled") -> None:
        self._finish(executer, "CANCELLED", reason)

    def _finish(self, executer, state, reason):
        if executer is not self._owner:
            raise ValueError("Mission belongs to another executor")
        hold_motion(executer, self, reason)
        if self.pending is not None:
            try:
                self.skills.cancel(executer, self.pending)
            except Exception as error:
                self.state, self.reason = "BLOCKED", "skill_cancellation_failed"
                self._record(executer, state=self.state, reason=self.reason, error=str(error))
                return  # Keep ownership of the request until cancellation succeeds.
            self.pending = None
        self.state, self.reason = state, reason
        self._record(executer, state=state, reason=reason)

    def reset(self) -> None:
        if self.pending is not None:
            raise RuntimeError("Cancel the active mission before reset")
        if self._owner is not None:
            release_motion(self._owner, self)
        self.__init__()

    def prepare_reset(self, executer: ExecutionStrategy) -> None:
        if self._owner is executer and self.pending is not None:
            self.cancel(executer, "executor_reset")
        super().prepare_reset(executer)

    def before_step(self, executer: ExecutionStrategy, *, tasks_enabled: bool = True) -> None:
        if self._owner is None:
            return
        if executer is not self._owner:
            raise ValueError("Mission belongs to another executor")
        if self.state in {"BLOCKED", "CANCELLED", "COMPLETE"}:
            hold_motion(executer, self, self.reason)
            return
        now = float(executer.elapsed_sim_time)
        reason = None
        if not tasks_enabled:
            reason = "mission_task_disabled"
        elif not math.isfinite(now) or now < self._last_time:
            reason = "invalid_simulation_clock"
        elif executer.world is not self._world:
            reason = "mission_world_changed"
        elif now > self.deadline + 1e-8:
            reason = "mission_deadline"
        elif self.pending and now > self.pending.deadline + 1e-8:
            reason = "skill_timeout"
        if reason:
            self._finish(executer, "BLOCKED", reason)
        else:
            self._last_time = now
            if self.pending:
                try:
                    self.skills.before_step(executer, self.pending)
                except Exception as error:
                    self._finish(executer, "BLOCKED", f"skill_update_error:{error}")

    def before_replan(self, executer: ExecutionStrategy, sensors: SensorFrame) -> None:
        if self._owner is executer and self.state in {"READY", "RUNNING"}:
            try:
                self.skills.observe_sensors(executer, sensors)
            except Exception as error:
                self._finish(executer, "BLOCKED", f"skill_observation_error:{error}")

    def execute(self, executer: ExecutionStrategy, event: StackEvent | None = None) -> None:
        self.before_step(executer, tasks_enabled=getattr(executer, "call_tasks", True))
        if self.state not in {"READY", "RUNNING"}:
            return
        now = float(executer.elapsed_sim_time)
        try:
            if self.pending:
                report = self.skills.poll(executer, self.pending)
                if report is None:
                    return
                if report.request_id != self.pending.request_id:
                    self._record(executer, ignored="stale_skill_report")
                    return
                action = self.pending.action
                _, posterior = self.planner.model.observe(self.belief, action.name, report.outcome)
                hold_motion(executer, self, "mission_selection")
                # Adapter relinquishes ownership even after successful execution.
                self.skills.cancel(executer, self.pending)
                self.pending = None
                self.belief = posterior
                if action.goal and report.outcome == action.success:
                    self.completed |= {action.goal, *action.provides}
                self._record(
                    executer,
                    action=action.name,
                    outcome=report.outcome,
                    belief=list(posterior),
                    completed=sorted(self.completed),
                )
                self.state = "READY"
            if self.planner.goals <= self.completed:
                self._finish(executer, "COMPLETE", "all_goals_verified")
                return
            hold_motion(executer, self, "mission_selection")
            decision = self.planner.choose(
                self.belief,
                completed=self.completed,
                attempts=self.attempts,
                remaining=max(0.0, self.deadline - now),
            )
            self._record(executer, decision=asdict(decision))
            if decision.action is None:
                self._finish(executer, "BLOCKED", decision.reason)
                return
            i = self.planner.model.index(decision.action)
            action = self.planner.model.actions[i]
            self.attempts = tuple(n + (k == i) for k, n in enumerate(self.attempts))
            self.pending = SkillRequest(
                f"{self._epoch}:{sum(self.attempts)}",
                action,
                now,
                min(self.deadline, now + action.duration),
            )
            self.skills.start(executer, self.pending)
            self.state, self.reason = "RUNNING", action.name
            release_motion(executer, self)
        except PlanningBudgetExceeded as error:
            self._finish(executer, "BLOCKED", str(error))
        except Exception as error:
            self._finish(executer, "BLOCKED", f"skill_or_model_error:{error}")
