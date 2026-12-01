"""Matched physical branch collection and held-out-layout mission evaluation."""

import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

from ..execution.recovery_mission import RecoveryMissionTask
from ..missions.evidence import EVIDENCE_KEYS, PLAN_KEYS, CompletionModel, Continuation
from ..missions.grounding import MissionContract, failure_prefix, route_features
from .mission_physics import ShuttleEpisode, ShuttleLayout, ShuttleMissionPort, ShuttleSimulation

TRAIN_LAYOUTS = (
    ShuttleLayout("train_campus", 1.0, 1.0),
    ShuttleLayout("train_terminal", 1.15, 0.85, 0.25, (130, -30), 38, 63),
)
TEST_LAYOUTS = (
    ShuttleLayout("test_hospital", 1.3, 1.1, -0.6, (-100, 70), 42, 58),
    ShuttleLayout("test_station", 1.05, 1.15, 0.9, (200, 100), 36, 64),
)


def episodes(layout, count=8, *, regime="correlated", namespace="train"):
    if count < 8 or count % 8:
        raise ValueError("Use a positive multiple of eight episodes to balance failure marginals")
    if regime not in {"correlated", "independent"}:
        raise ValueError("Unknown dependence regime")
    patterns = (
        {},
        {"G": -1, "N": -1},
        {"B": -1, "F": -1},
        {"C": -1, "N": -1},
        {"G": 25},
        {"N": -1},
        {"F": -1},
        {"B": -1},
    )
    schedules = [dict(patterns[i % 8]) for i in range(count)]
    rng = random.Random(hashlib.sha256(f"{namespace}:{layout.name}".encode()).hexdigest())
    rng.shuffle(schedules)
    if regime == "independent":
        independent = [{} for _ in range(count)]
        for resource in ("G", "B", "C", "N", "F"):
            column = [s.get(resource) for s in schedules]
            rng.shuffle(column)
            for row, value in zip(independent, column):
                if value is not None:
                    row[resource] = value
        schedules = independent
    return [
        ShuttleEpisode(layout, i, tuple(sorted({"A": -1, **s}.items())))
        for i, s in enumerate(schedules)
    ]


def collect_checkpoint(episode):
    branches, labels = {}, {}
    fingerprint = None
    for key in PLAN_KEYS:
        drop, park, period = key.split(":")
        wait = 20.0 if period == "late" else 0.0
        with ShuttleSimulation(episode) as sim:
            checkpoint = sim.checkpoint()
            if fingerprint is not None and checkpoint != fingerprint:
                raise RuntimeError("Counterfactual prefix replay changed the checkpoint state")
            fingerprint = checkpoint
            initial = sim.observed_state()
            features = route_features(sim.layout, initial.pose, None, drop, park)
            result = sim.continue_mission(drop, park, wait, sim.checkpoint_time + 250)
            if not result["success"] and result["reason"] != "unavailable":
                raise RuntimeError(f"Invalid training branch {episode.layout.name}/{key}: {result}")
            executed_features = features
            if result["reason"] == "unavailable":
                resource = [e for e in result["events"] if e["event"] == "inspection"][-1][
                    "resources"
                ][0]
                executed_features, _ = failure_prefix(
                    sim.layout, initial, Continuation(key, drop, park, wait, features), resource
                )
            branch = dict(
                result,
                checkpoint=checkpoint,
                features=list(features),
                executed_features=list(executed_features),
                wait=wait,
                trace_sha256=hashlib.sha256(
                    json.dumps(sim.trace, sort_keys=True).encode()
                ).hexdigest(),
                telemetry=sim.trace[::5] + sim.trace[-1:],
                met_100_second_budget=result["success"] and result["elapsed"] <= 100,
            )
            branches[key] = branch
            labels[key] = bool(result["success"])
            drop_key = f"drop:{drop}:{period}"
            drop_success = result["drop"] == drop
            if drop_key in labels and labels[drop_key] != drop_success:
                raise RuntimeError(
                    "Alternative branches disagree before their common prefix diverges"
                )
            labels[drop_key] = drop_success
            for event in result["events"]:
                if event["event"] == "inspection" and event["resources"] == ["G"]:
                    labels[f"gate:{period}"] = event["result"] == "free"
    if set(labels) != set(EVIDENCE_KEYS):
        raise RuntimeError("Incomplete observable outcome vector")
    # The model-facing batch contains no obstacle schedules or failure labels.
    return dict(
        backend="avlite_basicsim_physics",
        checkpoint=fingerprint,
        map=episode.layout.name,
        seed=episode.seed,
        outcomes=labels,
        branches=branches,
    )


def run_policy(
    episode, model, method="joint", budget=100.0, contract_factory=None, probe_gate=False
):
    if episode.layout.name in model.metadata["training_maps"]:
        raise ValueError("Evaluation layout was used for training")
    with ShuttleSimulation(episode) as sim:
        checkpoint = sim.checkpoint()
        initial_history = {}
        if probe_gate:
            sim.run_operations([("inspect", ("G",))], sim.checkpoint_time + 5)
            observation = sim.task.events[-1]["result"]
            if observation not in {"free", "occupied"}:
                raise ValueError("Gate probe is not observable")
            initial_history["gate:early"] = observation == "free"
        contract = (
            contract_factory(sim)
            if contract_factory
            else MissionContract(("B", "C"), ("N", "F"), sim.checkpoint_time + budget)
        )
        task = RecoveryMissionTask()
        task.configure(
            sim.ex,
            model,
            ShuttleMissionPort(sim),
            contract,
            method=method,
            initial_history=initial_history,
        )
        sim.ex.task_runner.tasks.append(task)
        for _ in range(int((contract.deadline - sim.ex.elapsed_sim_time) / 0.1) + 50):
            sim.tick()
            if (
                task.state in {"COMPLETE", "BLOCKED", "CANCELLED"}
                and abs(sim.ex.world.get_ego_state().velocity) <= 0.02
            ):
                break
        return dict(
            method=method,
            map=episode.layout.name,
            seed=episode.seed,
            checkpoint=checkpoint,
            success=task.state == "COMPLETE"
            and sim.ex.elapsed_sim_time <= contract.deadline + 1e-8,
            reason=task.reason,
            elapsed=sim.ex.elapsed_sim_time - sim.checkpoint_time,
            collisions=sim.collisions,
            boundary_violations=sim.boundary_violations,
            contract=asdict(contract),
            decisions=task.decisions,
            history=task.history,
            telemetry=sim.trace[::5] + sim.trace[-1:],
        )


def summarize(rows):
    summary = {}
    for method in ("fixed", "independent", "topology", "joint_raw", "joint"):
        trials = [r for r in rows if r["method"] == method]
        n = len(trials)
        wins = sum(r["success"] for r in trials)
        p, z = wins / n, 1.96
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        summary[method] = dict(
            runs=n,
            completed=wins,
            completion_rate=p,
            wilson_95=[center - radius, center + radius],
            collisions=sum(r["collisions"] for r in trials),
            boundary_violations=sum(r["boundary_violations"] for r in trials),
            mean_elapsed=sum(r["elapsed"] for r in trials) / n,
        )
    paired = {}
    for baseline in ("fixed", "independent", "topology"):
        # Bootstrap complete (map,seed) pairs, keeping policy comparisons paired.
        keys = sorted({(r["map"], r["seed"]) for r in rows})
        indexed = {(r["map"], r["seed"], r["method"]): int(r["success"]) for r in rows}
        delta = [indexed[(*key, "joint")] - indexed[(*key, baseline)] for key in keys]
        rng = random.Random(674)
        boots = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(2000))
        paired[baseline] = dict(
            mean=sum(delta) / len(delta), paired_bootstrap_95=[boots[49], boots[1949]]
        )
    return dict(summary=summary, paired_joint_minus=paired)


def campaign(
    output, count=8, regime="correlated", progress=print, training_file=None, budgets=(100.0,)
):
    if (
        not budgets
        or any(not math.isfinite(b) or b <= 0 for b in budgets)
        or len(set(budgets)) != len(budgets)
    ):
        raise ValueError("Choose unique positive finite time budgets")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train = [e for layout in TRAIN_LAYOUTS for e in episodes(layout, count, regime=regime)]
    test = [
        e
        for layout in TEST_LAYOUTS
        for e in episodes(layout, count, regime=regime, namespace="test")
    ]
    (output / "manifests.json").write_text(
        json.dumps(
            dict(training=[asdict(e) for e in train], evaluation=[asdict(e) for e in test]),
            indent=2,
        )
    )
    batches = []
    if training_file:
        batches = json.loads(Path(training_file).read_text())
        expected = {(e.layout.name, e.seed) for e in train}
        if {(b["map"], b["seed"]) for b in batches} != expected:
            raise ValueError(
                "Cached training checkpoints do not match requested training layouts/seeds"
            )
        # Validate the replay identity against the requested world schedule; a
        # correlated dataset cannot silently be reused for the independent arm.
        for episode, batch in zip(
            sorted(train, key=lambda e: (e.layout.name, e.seed)),
            sorted(batches, key=lambda b: (b["map"], b["seed"])),
        ):
            with ShuttleSimulation(episode) as sim:
                if sim.checkpoint() != batch["checkpoint"]:
                    raise ValueError("Cached checkpoint has a different world/prefix")
    else:
        for i, episode in enumerate(train):
            progress(f"Collect {regime}: checkpoint {i + 1}/{len(train)}")
            batches.append(collect_checkpoint(episode))
    (output / "training.json").write_text(json.dumps(batches, allow_nan=False))
    model = CompletionModel.fit(batches)
    model.save(output / "model.json")
    rows = []
    for i, episode in enumerate(test):
        progress(f"Evaluate {regime}: world {i + 1}/{len(test)}")
        for budget in budgets:
            for method in ("fixed", "independent", "topology", "joint_raw", "joint"):
                rows.append(dict(run_policy(episode, model, method, budget=budget), budget=budget))
    report = dict(
        version=1,
        backend="avlite_basicsim_physics",
        regime=regime,
        training_maps=[m.name for m in TRAIN_LAYOUTS],
        evaluation_maps=[m.name for m in TEST_LAYOUTS],
        physical_training_branches=len(batches) * len(PLAN_KEYS),
        **(summarize(rows) if len(budgets) == 1 else {}),
        by_budget={str(b): summarize([r for r in rows if r["budget"] == b]) for b in budgets},
        regularization=model.metadata.get("regularization"),
        runs=rows,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return model, report
