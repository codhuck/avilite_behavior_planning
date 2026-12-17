"""Causal task-level mission benchmark; all hidden outcomes stay in this backend."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from avlite.c40_execution.c43_task_strategy import TaskRunner

from ..execution.adaptive_mission import AdaptiveMissionTask
from ..planning.mission_diffusion import context_features
from ..planning.mission_recourse import RecourseEvaluator
from ..planning.task_model import MissionModel
from .task_recovery import SimulatedMissionSkills, sample_report

GOALS = ("dropoff", "park")


def branch_records(truth, count, namespace):
    """Full matched outcome rows. No condition labels are returned to fitting."""
    seed = int(hashlib.sha256(namespace.encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(seed)
    rows = []
    for row in range(count):
        h = str(rng.choice(truth.hypotheses, p=truth.prior))
        rows.append(
            [
                a.outcomes.index(sample_report(truth, h, a.name, f"{namespace}:{row}"))
                for a in truth.actions
            ]
        )
    return np.asarray(rows, dtype=np.int64)


def context_model(base, seed, *, family="train"):
    """Public graph variants. Test-only prerequisite combinations are held out.

    The task roles are shared; this is graph-family transfer, not arbitrary-map
    generalization. Column permutation prevents identifying strategies by index.
    """
    rng = np.random.default_rng(seed)
    actions = []
    for a in base.actions:
        duration = (
            float(rng.choice([0.5, 1.0])) if a.kind == "inspect" else float(rng.choice([1, 2, 3]))
        )
        actions.append(replace(a, duration=duration))
    if family == "heldout":
        # A different pairing of completion facts and parking requirements.
        actions[3] = replace(actions[3], provides=("far",))
        actions[4] = replace(actions[4], provides=("near",))
        actions[5] = replace(actions[5], provides=("far",))
    elif family == "train":
        # Two public layouts, kept distinct from the held-out pairing above.
        if seed % 2:
            actions[5] = replace(actions[5], provides=("far",))
    else:
        raise ValueError("Unknown graph family")
    permutation = rng.permutation(len(actions))
    model = MissionModel(
        base.hypotheses,
        base.prior,
        tuple(actions[i] for i in permutation),
        tuple(base.likelihoods[i] for i in permutation),
    )
    remaining = float(rng.choice([4, 5, 6, 7, 8]))
    return model, remaining


def teacher_examples(model, seed, *, candidates=16):
    """Observable contexts and report-conditioned policy targets, no test futures."""
    rng = np.random.default_rng(seed)
    belief, done = model.prior, frozenset()
    used = [0] * len(model.actions)
    prefix = []
    # Random observed inspections make training include suffix repair contexts.
    for i in rng.permutation(len(model.actions)):
        if model.actions[i].kind != "inspect" or rng.random() < 0.65:
            continue
        marginal = np.asarray(belief) @ np.asarray(model.likelihoods[i])
        j = int(rng.choice(len(marginal), p=marginal))
        _, belief = model.observe(belief, model.actions[i].name, model.actions[i].outcomes[j])
        used[i] = 1
        prefix.append(int(i))
    remaining = float(rng.choice([3, 4, 5, 6, 7, 8]))
    suffix = [i for i in range(len(used)) if not used[i]]
    orders = [(*prefix, *rng.permutation(suffix)) for _ in range(candidates)]
    evaluator = RecourseEvaluator(model, GOALS)
    scores = evaluator.scores(orders, belief, done, tuple(used), remaining)
    if not scores:
        return []
    best = max(s.probability for s in scores)
    if best <= 0:
        return []
    x = context_features(model, GOALS, belief, done, used, remaining)
    examples = []
    # Keep near-equal alternatives, rather than force a single arbitrary mode.
    for s in scores:
        if s.probability < best - 0.015:
            continue
        for _, k, mass, value in s.report_choices:
            if mass < 0.05 or value <= 0:
                continue
            order = (*prefix, s.action, *(i for i in orders[k] if i not in {*prefix, s.action}))
            examples.append((x, order, len(prefix)))
    return examples


def run_native(truth, planner, seed, deadline):
    """AVLite TaskRunner dispatches nonblocking synthetic skills, not vehicle physics."""
    rng = np.random.default_rng(seed)
    condition = str(rng.choice(truth.hypotheses, p=truth.prior))
    task = AdaptiveMissionTask()
    ex = SimpleNamespace(elapsed_sim_time=0.0, call_tasks=True, world=object())
    holds = {}
    ex.hold_motion = lambda owner, reason: holds.__setitem__(owner, reason)
    ex.release_motion = lambda owner: holds.pop(owner, None)
    ex.dispatch_task = lambda task, event=None: task.execute(ex, event)
    ex.task_runner = TaskRunner([task], ex)
    skills = SimulatedMissionSkills(truth, condition, f"suffix-test:{seed}")
    task.configure(ex, planner, skills, deadline)
    for tick in range(int(deadline * 10) + 3):
        ex.elapsed_sim_time = round(tick / 10, 8)
        ex.task_runner.step(ex)
        if task.state in {"COMPLETE", "BLOCKED"}:
            break
    return dict(
        seed=seed,
        success=task.state == "COMPLETE",
        state=task.state,
        reason=task.reason,
        elapsed=ex.elapsed_sim_time,
        history=task.history,
        planning=getattr(planner, "audit", []),
    )
