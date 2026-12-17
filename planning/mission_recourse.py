"""Learn shared outcome modes and value recourse without seeing future reports."""

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .task_model import MissionModel
from .task_planner import PlanningBudgetExceeded


def fit_shared_outcomes(actions, records, *, components=4, seed=0, iterations=150):
    """Fit a latent categorical mixture to matched branch outcomes, without cause labels.

    Rows belong to independent episodes, columns to attempts from a common restored
    checkpoint. -1 denotes an unobserved branch, not failure. All columns need data.
    Component labels are arbitrary and are never treated as identified causes.
    """
    actions = tuple(actions)
    raw = np.asarray(records)
    if raw.ndim != 2 or raw.shape[1] != len(actions) or len(raw) < components:
        raise ValueError("Expected episode-by-action outcome records")
    if not np.issubdtype(raw.dtype, np.integer) or components < 1 or iterations < 1:
        raise ValueError("Invalid outcome codes or fit settings")
    x = raw.astype(int)
    for i, action in enumerate(actions):
        if np.any((x[:, i] < -1) | (x[:, i] >= len(action.outcomes))):
            raise ValueError("Outcome code outside action vocabulary")
        if np.all(x[:, i] == -1):
            raise ValueError("Every action needs observed branches")
    if np.any(np.all(x == -1, axis=1)):
        raise ValueError("Empty training episode")
    rng = np.random.default_rng(seed)
    responsibility = rng.dirichlet(np.ones(components), len(x))
    history = []
    for _ in range(iterations):
        prior = (responsibility.sum(0) + 0.5) / (len(x) + 0.5 * components)
        tables = []
        logp = np.tile(np.log(prior), (len(x), 1))
        for i, action in enumerate(actions):
            counts = np.stack(
                [responsibility[x[:, i] == j].sum(0) + 0.5 for j in range(len(action.outcomes))],
                axis=1,
            )
            table = counts / counts.sum(1, keepdims=True)
            tables.append(table)
            observed = x[:, i] >= 0
            logp[observed] += np.log(table[:, x[observed, i]].T)
        maximum = logp.max(1, keepdims=True)
        mass = np.exp(logp - maximum)
        responsibility = mass / mass.sum(1, keepdims=True)
        history.append(float((maximum[:, 0] + np.log(mass.sum(1))).sum()))
    model = MissionModel(
        tuple(f"latent_{i}" for i in range(components)),
        tuple(prior),
        actions,
        tuple(tuple(tuple(row) for row in table) for table in tables),
    )
    return model, history


def joint_log_likelihood(model, records):
    values = []
    for row in records:
        logp = np.log(model.prior)
        if len(row) != len(model.actions):
            raise ValueError("Wrong outcome column count")
        for i, outcome in enumerate(row):
            if outcome == -1:
                continue
            if not 0 <= outcome < len(model.actions[i].outcomes):
                raise ValueError("Unknown outcome code")
            logp = logp + np.log(np.asarray(model.likelihoods[i])[:, outcome])
        maximum = logp.max()
        values.append(float(maximum + np.log(np.exp(logp - maximum).sum())))
    return float(np.mean(values))


@dataclass(frozen=True)
class RecourseScore:
    action: int | None
    probability: float
    duration: float
    report_choices: tuple


class RecourseEvaluator:
    """Exact outcome-tree evaluation of a finite bank of priority suffix policies.

    A suffix is a permutation: execute its first currently enabled action, then
    reconsider prerequisites and completed goals. Recourse may choose a DIFFERENT
    suffix after a report, but that choice is common to all hidden states producing
    the report. This is a restricted causal policy class, not optimal POMDP search.
    """

    def __init__(self, model, goals, *, max_states=100000, deadline=None, unavailable=()):
        self.model, self.goals = model, frozenset(goals)
        if not self.goals or max_states < 1:
            raise ValueError("Goals and a positive state budget are required")
        self.max_states, self.visited = max_states, 0
        self.deadline = deadline
        self.unavailable = frozenset(unavailable)
        if any(type(i) is not int or not 0 <= i < len(model.actions) for i in self.unavailable):
            raise ValueError("Invalid unavailable action index")
        self.tables = tuple(np.asarray(t) for t in model.likelihoods)
        self._value = lru_cache(maxsize=None)(self._solve)

    def enabled(self, done, used, remaining):
        return tuple(
            i
            for i, a in enumerate(self.model.actions)
            if i not in self.unavailable
            and used[i] < a.max_attempts
            and a.duration <= remaining + 1e-9
            and (not a.goal or a.goal not in done)
            and set(a.requires) <= done
        )

    def transition(self, i, j, done, used, remaining):
        a = self.model.actions[i]
        next_done = done
        if a.goal and a.outcomes[j] == a.success:
            next_done = done | {a.goal, *a.provides}
        return (
            next_done,
            tuple(n + (k == i) for k, n in enumerate(used)),
            round(max(0.0, remaining - a.duration), 8),
        )

    def _solve(self, order, done, used, remaining):
        self.visited += 1
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise PlanningBudgetExceeded("Recourse wall-clock budget exceeded")
        if self.visited > self.max_states:
            raise PlanningBudgetExceeded("Recourse outcome-tree state budget exceeded")
        size = len(self.model.prior)
        if self.goals <= done:
            return np.ones(size), np.zeros(size)
        enabled = set(self.enabled(done, used, remaining))
        i = next((i for i in order if i in enabled), None)
        if i is None:
            return np.zeros(size), np.zeros(size)
        p, cost = np.zeros(size), np.full(size, self.model.actions[i].duration, dtype=float)
        for j in range(len(self.model.actions[i].outcomes)):
            pp, cc = self._value(order, *self.transition(i, j, done, used, remaining))
            p += self.tables[i][:, j] * pp
            cost += self.tables[i][:, j] * cc
        return p, cost

    def validate(self, orders, belief, done, used, remaining):
        orders = tuple(tuple(int(i) for i in order) for order in orders)
        if not orders or any(sorted(o) != list(range(len(self.model.actions))) for o in orders):
            raise ValueError("Every suffix policy must be an action permutation")
        self.model._distribution(belief, len(self.model.prior))
        facts = {f for a in self.model.actions for f in (a.goal, *a.provides) if f}
        if not set(done) <= facts or not self.goals <= facts:
            raise ValueError("Unknown task facts")
        if len(used) != len(self.model.actions) or any(
            type(n) is not int or n < 0 or n > a.max_attempts
            for n, a in zip(used, self.model.actions)
        ):
            raise ValueError("Invalid attempts")
        if not np.isfinite(remaining) or remaining < 0:
            raise ValueError("Invalid remaining time")
        return orders

    def fixed(self, order, belief, done, used, remaining):
        p, cost = self._value(tuple(order), frozenset(done), tuple(used), round(remaining, 8))
        return float(np.dot(belief, p)), float(np.dot(belief, cost))

    def scores(self, orders, belief, done, used, remaining):
        orders = self.validate(orders, belief, done, used, remaining)
        done, used = frozenset(done), tuple(used)
        if self.goals <= done:
            return (RecourseScore(None, 1.0, 0.0, ()),)
        results = []
        for i in self.enabled(done, used, remaining):
            probability, duration, choices = 0.0, self.model.actions[i].duration, []
            for j, report in enumerate(self.model.actions[i].outcomes):
                weights = np.asarray(belief) * self.tables[i][:, j]
                mass = float(weights.sum())
                if mass == 0:
                    continue
                posterior = weights / mass
                state = self.transition(i, j, done, used, remaining)
                values = [self.fixed(order, posterior, *state) for order in orders]
                k = max(range(len(values)), key=lambda k: (values[k][0], -values[k][1]))
                p, cost = values[k]
                probability += mass * p
                duration += mass * cost
                choices.append((report, k, mass, p))
            results.append(RecourseScore(i, probability, duration, tuple(choices)))
        return tuple(results)
