"""Small scenario adapter boundary; simulator ownership stays with the adapter."""

from collections.abc import Callable
from importlib.util import find_spec
from typing import Protocol

if find_spec("avlite.c40_execution.c48_scenario") is not None:
    from avlite.c40_execution.c48_scenario import ScenarioBackend
else:

    class ScenarioBackend(Protocol):
        """Stock-core compatibility for the proposed shared scenario protocol.

        One resolved case per instance; construction validates without side effects.
        run emits JSON-compatible frames and returns passed, failures and metrics.
        The adapter owns its clock, evaluator and cleanup, including on exceptions.
        Physical truth and planner observations must remain separate channels.
        """

        def run(self, emit: Callable[[dict], None]) -> dict: ...


__all__ = ["ScenarioBackend"]
