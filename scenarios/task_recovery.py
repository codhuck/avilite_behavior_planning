"""Controlled task-level recovery experiment, not a vehicle physics benchmark.

All episodes start after the same uninformative primary-attempt failure. Hidden
conditions affect multiple skills. Only the skill simulator sees the condition.
The task planner receives reports through AVLite's normal TaskRunner.
"""

import hashlib
import math
import random
from dataclasses import asdict
from types import SimpleNamespace

from avlite.c40_execution.c43_task_strategy import TaskRunner

from ..execution.adaptive_mission import AdaptiveMissionTask, MissionSkills, SkillReport
from ..planning.task_model import MissionAction, MissionModel, TrainingEpisode
from ..planning.task_planner import ContingentTaskPlanner, MissionDecision


def recovery_model():
    """Small enumerable model with observable checks and two required goals."""
    hypotheses = ("local_occupancy", "shared_access", "solver_limit", "view_error")
    actions = (
        MissionAction("check_bay", "inspect", 1, ("occupied", "clear"), target="A"),
        MissionAction("check_access", "inspect", 1, ("closed", "open"), target="AB"),
        MissionAction("check_frame", "inspect", 1, ("stale", "fresh"), target="camera"),
        MissionAction(
            "use_B",
            "execute",
            2,
            ("success", "failure"),
            goal="dropoff",
            target="B",
            strategy="road",
            provides=("near",),
        ),
        MissionAction(
            "use_C",
            "execute",
            2,
            ("success", "failure"),
            goal="dropoff",
            target="C",
            strategy="road",
            provides=("far",),
        ),
        MissionAction(
            "alternate_solver",
            "execute",
            2,
            ("success", "failure"),
            goal="dropoff",
            target="A",
            strategy="lattice",
            provides=("near",),
        ),
        MissionAction(
            "refresh_and_retry",
            "execute",
            2,
            ("success", "failure"),
            goal="dropoff",
            target="A",
            strategy="refresh",
            provides=("near",),
        ),
        MissionAction(
            "park_near",
            "execute",
            1,
            ("success", "failure"),
            goal="park",
            target="near",
            strategy="parking",
            requires=("dropoff", "near"),
        ),
        MissionAction(
            "park_far",
            "execute",
            1,
            ("success", "failure"),
            goal="park",
            target="far",
            strategy="parking",
            requires=("dropoff", "far"),
        ),
    )
    # Values are probabilities of the first observable outcome, not inputs to
    # the deployed planner. Inspection is noisy; execution can also fail.
    probabilities = (
        (0.96, 0.04, 0.04, 0.04),
        (0.04, 0.96, 0.04, 0.04),
        (0.04, 0.04, 0.04, 0.96),
        (0.98, 0.02, 0.02, 0.02),
        (0.02, 0.98, 0.02, 0.02),
        (0.02, 0.02, 0.98, 0.02),
        (0.02, 0.02, 0.02, 0.98),
        (0.98, 0.02, 0.98, 0.98),
        (0.98, 0.98, 0.98, 0.98),
    )
    return MissionModel(
        hypotheses,
        (0.25,) * 4,
        actions,
        tuple(tuple((p, 1 - p) for p in row) for row in probabilities),
    )


def sample_report(model, hypothesis, action, seed):
    i = model.index(action)
    h = model.hypotheses.index(hypothesis)
    # Action-keyed randomness is shared between policies, independent of the
    # order in which they query the simulator. Never use Python's salted hash.
    rng = random.Random(hashlib.sha256(f"{seed}:{action}".encode()).hexdigest())
    value, cumulative = rng.random(), 0.0
    for outcome, p in zip(model.actions[i].outcomes, model.likelihoods[i][h]):
        cumulative += p
        if value < cumulative:
            return outcome
    return model.actions[i].outcomes[-1]


def training_data(truth, count=200):
    return tuple(
        TrainingEpisode(
            h,
            tuple(
                (a.name, sample_report(truth, h, a.name, f"train:{n}:{h}")) for a in truth.actions
            ),
        )
        for n in range(count)
        for h in truth.hypotheses
    )


def independent_model(model):
    """Keep the same marginals but remove all cross-action information."""
    tables = tuple(
        (
            tuple(
                sum(p * row[j] for p, row in zip(model.prior, table))
                for j in range(len(action.outcomes))
            ),
        )
        for action, table in zip(model.actions, model.likelihoods)
    )
    return MissionModel(("independent",), (1.0,), model.actions, tables)


def decorrelated_truth(model):
    """Keep conditions, marginals and dataset sizes; remove their predictive value."""
    marginal = independent_model(model)
    return MissionModel(
        model.hypotheses,
        model.prior,
        model.actions,
        tuple((table[0],) * len(model.hypotheses) for table in marginal.likelihoods),
    )


class FixedOrderPlanner(ContingentTaskPlanner):
    def choose(self, belief=None, *, completed=(), attempts=None, remaining):
        for i, action in enumerate(self.model.actions):
            if (
                action.kind == "execute"
                and action.goal not in completed
                and set(action.requires) <= set(completed)
                and attempts[i] < action.max_attempts
                and action.duration <= remaining
            ):
                return MissionDecision(action.name, 0, action.duration, 0, "fixed_order")
        return MissionDecision(None, 0, 0, 0, "no_feasible_continuation")


class SimulatedMissionSkills(MissionSkills):
    """Synthetic observation producer. Never passed to the planning model."""

    def __init__(self, truth, hypothesis, seed):
        self.truth, self._condition, self.seed = truth, hypothesis, seed

    def start(self, executer, request):
        pass

    def poll(self, executer, request):
        if executer.elapsed_sim_time < request.deadline:
            return None
        return SkillReport(
            request.request_id,
            sample_report(self.truth, self._condition, request.action.name, self.seed),
        )

    def cancel(self, executer, request):
        pass


def run_trial(truth, model, condition, seed, method="learned", deadline=5):
    planner_cls = FixedOrderPlanner if method == "fixed" else ContingentTaskPlanner
    if method == "independent":
        model = independent_model(model)
    elif method == "known_model":
        model = truth  # Knows distributions, but not the episode condition.
    task = AdaptiveMissionTask()
    ex = SimpleNamespace(elapsed_sim_time=0.0, call_tasks=True, world=object())
    holds = {}
    ex.hold_motion = lambda owner, reason: holds.__setitem__(owner, reason)
    ex.release_motion = lambda owner: holds.pop(owner, None)
    ex.dispatch_task = lambda task, event=None: task.execute(ex, event)
    ex.task_runner = TaskRunner([task], ex)
    task.configure(
        ex,
        planner_cls(model, ("dropoff", "park")),
        SimulatedMissionSkills(truth, condition, f"test:{seed}:{condition}"),
        deadline,
    )
    for tick in range(deadline + 2):
        ex.elapsed_sim_time = float(tick)
        ex.task_runner.step(ex)
        if task.state in {"COMPLETE", "BLOCKED"}:
            break
    return dict(
        method=method,
        condition=condition,
        seed=seed,
        state=task.state,
        reason=task.reason,
        completed=sorted(task.completed),
        elapsed=ex.elapsed_sim_time,
        history=task.history,
        initial_report="primary_attempt_failed",
    )


def campaign(seeds=range(10), training_count=200, *, correlated=True):
    seeds = tuple(seeds)
    if not seeds or training_count < 1:
        raise ValueError("At least one evaluation seed and training episode are required")
    truth = recovery_model()
    if not correlated:
        truth = decorrelated_truth(truth)
    episodes = training_data(truth, training_count)
    learned = MissionModel.fit(truth.hypotheses, truth.actions, episodes)
    rows = [
        run_trial(truth, learned, condition, seed, method)
        for seed in seeds
        for condition in truth.hypotheses
        for method in ("fixed", "independent", "learned", "known_model")
    ]
    summary = {}
    for method in ("fixed", "independent", "learned", "known_model"):
        runs = [r for r in rows if r["method"] == method]
        successes = sum(r["state"] == "COMPLETE" for r in runs)
        summary[method] = dict(
            runs=len(runs), completed=successes, completion_rate=successes / len(runs)
        )
        # Wilson interval is descriptive here; paired differences below resample
        # complete seeds to preserve cross-policy and within-seed dependence.
        n, fraction, z = len(runs), successes / len(runs), 1.96
        center = (fraction + z * z / (2 * n)) / (1 + z * z / n)
        radius = (
            z * math.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        )
        summary[method]["wilson_95"] = [max(0, center - radius), min(1, center + radius)]
        summary[method]["mean_elapsed"] = sum(r["elapsed"] for r in runs) / n
    differences = []
    for seed in seeds:
        paired = [r for r in rows if r["seed"] == seed]
        delta = sum(
            (1 if r["method"] == "learned" else -1)
            for r in paired
            if r["method"] in {"learned", "independent"} and r["state"] == "COMPLETE"
        ) / len(truth.hypotheses)
        differences.append(delta)
    rng = random.Random(91273)
    bootstrap = sorted(
        sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(2000)
    )
    return learned, dict(
        version=1,
        backend="task_level_simulator_with_avlite_task_runner",
        correlated=correlated,
        training_episodes=len(episodes),
        training_seed_namespace="train",
        evaluation_seed_namespace="test",
        model=asdict(learned),
        summary=summary,
        paired_learned_minus_independent=dict(
            mean=sum(differences) / len(differences),
            seed_bootstrap_95=[bootstrap[49], bootstrap[1949]],
            resamples=2000,
        ),
        runs=rows,
        limitations=[
            "No vehicle dynamics or sensor model in this experiment",
            "Known finite hypothesis family; not causal structure discovery",
            "Independent reports conditional on a persistent episode condition",
            "Held-out random seeds, not unseen maps or unseen failure mechanisms",
        ],
    )
