"""Native AVLite task for learned continuation planning and passenger proposals."""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import TYPE_CHECKING

from ..missions.contracts import ContractBroker
from ..missions.policy import RecoveryPlanner, observe_result
from .mission_runtime import MotionHoldTask, hold_motion, release_motion, supports_missions

if TYPE_CHECKING:
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy
    from avlite.c40_execution.c43_task_strategy import StackEvent

    from ..missions.evidence import CompletionModel, Continuation
    from ..missions.grounding import MissionContract, MissionState


class MissionExecutionPort(ABC):
    """Observable state and asynchronous, physically verified mission skills."""

    @property
    @abstractmethod
    def layout(self):
        pass

    @abstractmethod
    def state(self) -> MissionState:
        pass

    @abstractmethod
    def start(self, candidate: Continuation, deadline: float, request_id: str) -> None:
        pass

    @abstractmethod
    def poll(self):
        pass

    @abstractmethod
    def cancel(self) -> None:
        pass


class RecoveryMissionTask(MotionHoldTask):
    """Idle until configured; all decisions and responses run on the task thread."""

    def __init__(self) -> None:
        self.state, self.reason = "IDLE", "not_configured"
        self.pending = None
        self.owner = self.port = None
        self.history, self.attempted, self.decisions = {}, set(), []
        self.offers = ()
        self._reply = None

    def configure(
        self,
        ex: ExecutionStrategy,
        model: CompletionModel,
        port: MissionExecutionPort,
        contract: MissionContract,
        *,
        method: str = "joint",
        negotiate: bool = False,
        reply_budget: float = 10.0,
        minimum_offer_probability: float = 0.8,
        initial_history: dict[str, bool] | None = None,
    ) -> None:
        if self.pending is not None:
            raise ValueError("Cancel the active continuation before configuration")
        if self.owner is not None and self.owner is not ex:
            raise ValueError("Reset on the owning executor first")
        if not isinstance(port, MissionExecutionPort):
            raise TypeError("Expected a MissionExecutionPort")
        if not supports_missions(ex):
            raise ValueError("Recovery task requires motion holds")
        now = float(ex.elapsed_sim_time)
        if not math.isfinite(now) or contract.deadline <= now:
            raise ValueError("Mission contract is already expired")
        planner = RecoveryPlanner(model, method)
        broker = ContractBroker(planner, minimum_offer_probability)
        if not math.isfinite(reply_budget) or reply_budget < 0:
            raise ValueError("Invalid reply budget")
        history = dict(initial_history or {})
        model.predict("B:N:early", history)
        self.__init__()
        self.history = history
        self.owner, self.world, self.port = ex, ex.world, port
        self.contract, self.planner, self.broker = contract, planner, broker
        self.negotiate, self.reply_budget = bool(negotiate), reply_budget
        self._last_time = now
        self.state, self.reason = "READY", "configured"
        hold_motion(ex, self, "mission_selection")

    def submit_response(self, offer_id: str, accepted: bool) -> None:
        if self.state != "WAITING_APPROVAL" or self._reply is not None:
            raise ValueError("No unanswered proposal is pending")
        if type(accepted) is not bool or offer_id not in self.broker.pending:
            raise ValueError("Unknown offer or non-boolean response")
        self._reply = (offer_id, accepted)

    def _finish(self, state, reason):
        hold_motion(self.owner, self, reason)
        if self.pending is not None:
            try:
                self.port.cancel()
            except Exception as error:
                self.state, self.reason = "BLOCKED", f"cancellation_failed:{error}"
                return
            self.pending = None
        self.broker.withdraw()
        self.offers = ()
        self.state, self.reason = state, reason

    def cancel(self) -> None:
        if self.owner is not None:
            self._finish("CANCELLED", "operator_cancelled")

    def prepare_reset(self, ex: ExecutionStrategy) -> None:
        if self.owner is ex:
            self.cancel()
        super().prepare_reset(ex)

    def reset(self) -> None:
        if self.pending is not None:
            raise ValueError("Cancel active work before reset")
        if self.owner is not None:
            if abs(self.owner.world.get_ego_state().velocity) > 0.02:
                raise ValueError("Wait for physical standstill before reset")
            release_motion(self.owner, self)
            self.broker.withdraw()
        self.__init__()

    def before_step(self, ex: ExecutionStrategy, *, tasks_enabled: bool = True) -> None:
        if self.owner is None:
            return
        if ex is not self.owner:
            raise ValueError("Recovery task belongs to another executor")
        if self.state in {"BLOCKED", "CANCELLED", "COMPLETE"}:
            hold_motion(ex, self, self.reason)
            return
        now = float(ex.elapsed_sim_time)
        reason = None
        if not tasks_enabled:
            reason = "tasks_disabled"
        elif not math.isfinite(now) or now < self._last_time:
            reason = "invalid_clock"
        elif ex.world is not self.world:
            reason = "world_changed"
        elif self.state == "WAITING_APPROVAL":
            if now > max((p.expires_at for p in self.offers), default=now) + 1e-8:
                reason = "reply_timeout"
        elif now > self.contract.deadline + 1e-8:
            reason = "mission_deadline"
        if reason:
            self._finish("BLOCKED", reason)
        else:
            self._last_time = now

    def execute(self, ex: ExecutionStrategy, event: StackEvent | None = None) -> None:
        self.before_step(ex, tasks_enabled=getattr(ex, "call_tasks", True))
        if self.state not in {"READY", "RUNNING", "WAITING_APPROVAL"}:
            return
        try:
            if self.state == "WAITING_APPROVAL":
                if self._reply is None:
                    return
                response, self._reply = self._reply, None
                selected = self.broker.respond(
                    *response, self.port.layout, self.port.state(), self.history
                )
                if selected is None:
                    self._finish("CANCELLED", "passenger_declined")
                    return
                self.contract = self.broker.active_contract
                self.offers = ()
                self.attempted.clear()
                self.state = "READY"
            if self.pending is not None:
                result = self.port.poll()
                if result is None:
                    return
                if result.get("request_id") != self._request_id:
                    return
                observe_result(self.history, self.pending, result)
                self.decisions[-1]["result"] = result
                self.pending = None
                hold_motion(ex, self, "mission_selection")
                if result["success"]:
                    self._finish("COMPLETE", "dropoff_and_parking_verified")
                    return
                if result["reason"] != "unavailable":
                    self._finish("BLOCKED", result["reason"])
                    return
            state = self.port.state()
            decision = self.planner.choose(
                self.port.layout, state, self.contract, self.history, self.attempted
            )
            if decision.candidate is None or (
                self.negotiate and decision.completion_probability < self.broker.minimum_probability
            ):
                if self.negotiate:
                    self.offers = self.broker.propose(
                        self.port.layout,
                        state,
                        self.contract,
                        self.history,
                        reply_budget=self.reply_budget,
                    )
                if self.offers:
                    self.state, self.reason = (
                        "WAITING_APPROVAL",
                        "contract_change_requires_passenger",
                    )
                    hold_motion(ex, self, self.reason)
                else:
                    self._finish("BLOCKED", "no_feasible_continuation")
                return
            candidate = decision.candidate
            self.pending = candidate
            self.attempted.add(candidate.key)
            self.decisions.append(
                dict(
                    time=state.now,
                    candidate=asdict(candidate),
                    predicted_completion=decision.completion_probability,
                    predicted_seconds=decision.estimated_seconds,
                    states_evaluated=decision.states_evaluated,
                )
            )
            self._request_id = uuid.uuid4().hex
            self.port.start(candidate, self.contract.deadline, self._request_id)
            self.state, self.reason = "RUNNING", candidate.key
            release_motion(ex, self)
        except Exception as error:
            self._finish("BLOCKED", f"recovery_error:{error}")
