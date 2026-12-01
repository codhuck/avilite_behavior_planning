"""Vehicle-specific motion holds on the executor's synchronous task hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from avlite.c30_control.c31_control_model import ControlCommand
from avlite.c40_execution.c43_task_strategy import TaskStrategy

from .commands import DirectionalAckermannCommand

if TYPE_CHECKING:
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy

MISSION_HOOKS = frozenset({"before_step", "before_replan", "filter_command", "prepare_reset"})


def supports_missions(executer: ExecutionStrategy) -> bool:
    return MISSION_HOOKS <= getattr(executer, "task_lifecycle_hooks", frozenset()) or all(
        callable(getattr(executer, name, None)) for name in ("hold_motion", "release_motion")
    )


def hold_motion(executer: ExecutionStrategy, owner: object, reason: str) -> None:
    legacy = getattr(executer, "hold_motion", None)
    if callable(legacy):
        legacy(owner, reason)
        return
    if not supports_missions(executer) or not any(
        isinstance(task, MotionHoldTask) for task in executer.task_runner.tasks
    ):
        raise ValueError("Mission motion holds require synchronous task lifecycle hooks")
    if not hasattr(executer, "motion_holds"):
        executer.motion_holds = {}
    executer.motion_holds[owner] = reason


def release_motion(executer: ExecutionStrategy, owner: object) -> None:
    legacy = getattr(executer, "release_motion", None)
    if callable(legacy):
        legacy(owner)
        return
    holds = getattr(executer, "motion_holds", {})
    if owner in holds:
        del holds[owner]
        executer.invalidate_planning()


def braking_command(previous: ControlCommand | None) -> ControlCommand:
    if isinstance(previous, DirectionalAckermannCommand):
        return DirectionalAckermannCommand(
            steer=previous.steer,
            acceleration=-3.0,
            direction=previous.direction,
            hold_brake=True,
        )
    return ControlCommand(steer=getattr(previous, "steer", 0.0), acceleration=-3.0)


class MotionHoldTask(TaskStrategy, abstract=True):
    """Keep braking active even when tasks or paced controller ticks are disabled.

    Braking semantics belong to this vehicle plugin, not to AVLite's generic
    executor. Threaded/remote executors must not advertise these synchronous
    hooks until their ordering and command filtering are implemented.
    """

    required_task_hooks = MISSION_HOOKS

    def filter_command(
        self,
        executer: ExecutionStrategy,
        command: ControlCommand | None,
        dt: float,
    ) -> ControlCommand | None:
        if getattr(executer, "motion_holds", {}):
            return braking_command(command if command is not None else executer._last_cmd)
        return command

    def prepare_reset(self, executer: ExecutionStrategy) -> None:
        # All mission owners are reset in the same executor reset operation.
        executer.motion_holds = {}
