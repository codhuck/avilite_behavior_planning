"""Contingent task planning with shared beliefs and a mission deadline."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .task_model import MissionModel


class PlanningBudgetExceeded(RuntimeError):
    """No incomplete search result may be dispatched as an optimal decision."""


@dataclass(frozen=True)
class MissionDecision:
    action: str | None
    completion_probability: float
    expected_duration: float
    states_evaluated: int
    reason: str


class ContingentTaskPlanner:
    """Maximize whole-mission success, then minimize expected execution time.

    Every action consumes positive time and a bounded attempt. Search branches on
    observable reports, never the simulator's hidden episode condition. Estimates
    are conditional on the learned model, not physical safety certificates.
    """

    def __init__(
        self, model: MissionModel, goals: Iterable[str], *, max_states: int = 50000
    ) -> None:
        self.model = model
        self.goals = frozenset(goals)
        if not self.goals or any(not isinstance(g, str) or not g for g in self.goals):
            raise ValueError("Mission needs named goals")
        produced = {f for a in model.actions for f in (a.goal, *a.provides) if f}
        if not self.goals <= produced:
            raise ValueError("No action produces a requested goal")
        if any(not set(a.requires) <= produced for a in model.actions):
            raise ValueError("Unknown prerequisite goal")
        if type(max_states) is not int or max_states < 1:
            raise ValueError("max_states must be positive")
        self.max_states = max_states

    def choose(
        self,
        belief: Sequence[float] | None = None,
        *,
        completed: Iterable[str] = (),
        attempts: Sequence[int] | None = None,
        remaining: float,
    ) -> MissionDecision:
        """Choose a task within the remaining simulation seconds and search budget."""
        model = self.model
        belief = tuple(model.prior if belief is None else belief)
        model._distribution(belief, len(model.hypotheses))
        if not math.isfinite(remaining) or remaining < 0:
            raise ValueError("Remaining mission time must be nonnegative and finite")
        attempts = tuple((0,) * len(model.actions) if attempts is None else attempts)
        if len(attempts) != len(model.actions) or any(
            type(n) is not int or n < 0 or n > a.max_attempts
            for n, a in zip(attempts, model.actions)
        ):
            raise ValueError("Invalid action attempt counts")
        completed = frozenset(completed)
        if not completed <= {f for a in model.actions for f in (a.goal, *a.provides) if f}:
            raise ValueError("Unknown completed goal")
        visited = 0

        @lru_cache(maxsize=None)
        def solve(posterior, done, used, time_left):
            nonlocal visited
            visited += 1
            if visited > self.max_states:
                raise PlanningBudgetExceeded("Mission search state budget exceeded")
            if self.goals <= done:
                return 1.0, 0.0, None
            best = (0.0, 0.0, None)
            for i, action in enumerate(model.actions):
                if (
                    used[i] >= action.max_attempts
                    or action.duration > time_left + 1e-9
                    or (action.goal and action.goal in done)
                    or not set(action.requires) <= done
                ):
                    continue
                next_used = tuple(n + (k == i) for k, n in enumerate(used))
                probability, duration = 0.0, action.duration
                for j, report in enumerate(action.outcomes):
                    mass = sum(p * row[j] for p, row in zip(posterior, model.likelihoods[i]))
                    if mass <= 0:
                        continue
                    _, updated = model.observe(posterior, action.name, report)
                    next_done = done
                    if action.goal and report == action.success:
                        next_done = done | {action.goal, *action.provides}
                    success, cost, _ = solve(
                        updated, next_done, next_used, max(0.0, time_left - action.duration)
                    )
                    probability += mass * success
                    duration += mass * cost
                if probability > best[0] + 1e-10 or (
                    probability > 0
                    and abs(probability - best[0]) <= 1e-10
                    and duration < best[1] - 1e-10
                ):
                    best = probability, duration, action.name
            return best

        probability, duration, action = solve(belief, completed, attempts, remaining)
        reason = "complete" if self.goals <= completed else "no_feasible_continuation"
        if action is not None:
            reason = "best_contingent_completion"
        return MissionDecision(action, probability, duration, visited, reason)
