"""Measured BasicSim parking branches and grouped behavior-learning contexts.

Parking success and duration are measured in the native executor. The approach
and computation overlap cost used for supervision is an explicit surrogate;
complete diffusion decisions are subsequently evaluated in closed loop.
"""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from shapely.geometry import box

from ..execution.compute_task import ComputeParkingOption
from ..parking.planner import ParkingRequest
from ..planning.computation import (
    HandoverOption,
    JointComputeScheduler,
    RuntimeModel,
    RuntimeSample,
)
from ..planning.diffusion_scheduler import action_inputs
from ..planning.discrete_diffusion import FEATURES
from .compute_motion import run_episode


class FixedBranchScheduler(JointComputeScheduler):
    def __init__(self, runtime, effort):
        super().__init__(runtime, speeds=(2.0,))
        self.effort = effort

    def choose(self, options, *args, **kwargs):
        return super().choose(
            [replace(o, efforts=(self.effort,)) for o in options], *args, **kwargs
        )


def geometry_option(record, entry=5.0, name="bay"):
    goal = (entry + record["dx"], record["dy"], math.pi / 2)
    request = ParkingRequest(
        goal,
        box(
            goal[0] - record["half_width"], goal[1] - 3, goal[0] + record["half_width"], goal[1] + 3
        ),
        box(-5, -4, 50, 18),
    )
    estimate = math.hypot(record["dx"], record["dy"]) * 1.25 / 0.6 + 6
    option = ComputeParkingOption(HandoverOption(name, entry, estimate), (entry, 0, 0), request)
    obstacles = (
        [box(goal[0] - 0.7, goal[1] - 0.7, goal[0] + 0.7, goal[1] + 0.7)]
        if record["occupied"]
        else []
    )
    return option, obstacles


def collect_branches(output, *, counts=(96, 24, 24), seed=2701, id_prefix=""):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    records = []
    for split, count in zip(("train", "validation", "test"), counts):
        for i in range(count):
            record = dict(
                id=f"{id_prefix}{split}-{i:04d}",
                split=split,
                dx=float(rng.uniform(6.5, 11.5)),
                dy=float(rng.uniform(6.5, 11.5)),
                half_width=float(rng.uniform(1.05, 2.0)),
                occupied=bool(rng.random() < 0.1),
            )
            option, obstacles = geometry_option(record)
            results = {}
            for effort in ("coarse", "full"):
                report = run_episode(
                    RuntimeModel(fallback=1),
                    options=[option],
                    dt=0.1,
                    scheduler_factory=lambda r, e=effort: FixedBranchScheduler(r, e),
                    observation_fn=lambda t, obs=obstacles: obs,
                )
                handover = next(
                    (e["time"] for e in report["events"] if e["event"] == "handover"), None
                )
                results[effort] = dict(
                    success=report["state"] == "COMPLETE",
                    maneuver_seconds=None
                    if handover is None
                    else report["simulated_seconds"] - handover,
                    state=report["state"],
                    reason=report["reason"],
                    collisions=report["collisions"],
                    boundary_violations=report["boundary_violations"],
                    worker=[e for e in report["events"] if e["event"] == "worker_finished"],
                )
                (output / f"{record['id']}-{effort}.json").write_text(
                    json.dumps(report, allow_nan=False) + "\n"
                )
            record["results"] = results
            records.append(record)
            (output / "branches.json").write_text(
                json.dumps(dict(schema=1, seed=seed, records=records), indent=2) + "\n"
            )
            if i % 8 == 0:
                print(split, i + 1, "/", count, flush=True)
    return records


def build_dataset(records, output, *, contexts=(2400, 400, 400), seed=4103):
    rng = np.random.default_rng(seed)
    output = Path(output)
    arrays, manifest = (
        {},
        {
            "schema": 1,
            "features": FEATURES,
            "seed": seed,
            "splits": {},
            "teacher": "measured BasicSim parking success/duration plus analytic approach/overlap cost",
            "runtime_context": "declared hypothetical budgets, not measured CPU workloads",
        },
    )
    for split, count in zip(("train", "validation", "test"), contexts):
        pool = [r for r in records if r["split"] == split]
        if len(pool) < 4:
            raise ValueError("At least four independent geometries per split are required")
        xx, masks, labels, costs = [], [], [], []
        attempts = 0
        while len(xx) < count:
            attempts += 1
            if attempts > count * 50:
                raise ValueError("Too few successful measured branches for supervision")
            chosen = [
                pool[i] for i in rng.choice(len(pool), size=int(rng.integers(2, 5)), replace=False)
            ]
            options, geometry, obstacles = [], {}, []
            for i, record in enumerate(chosen):
                item, obs = geometry_option(
                    record, float(4 + i * 5 + rng.uniform(-1, 1)), f"bay_{i}"
                )
                options.append(item.option)
                geometry[item.option.name] = item
                obstacles.extend(obs)
            runtime = RuntimeModel(
                [
                    RuntimeSample("coarse", float(rng.uniform(0.35, 6)), True),
                    RuntimeSample("full", float(rng.uniform(0.4, 9)), True),
                ]
            )
            position, velocity = float(rng.uniform(0, 3)), float(rng.uniform(0, 2.4))
            remaining = float(rng.uniform(45, 110))
            actions, x, mask, decisions = action_inputs(
                options, geometry, obstacles, runtime, position, velocity, remaining
            )
            score = np.full(len(actions), 1e4, dtype=np.float32)
            for j, (action, decision) in enumerate(zip(actions, decisions)):
                branch = chosen[int(action.option.split("_")[-1])]["results"][action.effort]
                if mask[j] and branch["success"]:
                    # Occupancy of other bays can intersect this candidate's path;
                    # the dataset is a local branch surrogate, not an oracle for a composite scene.
                    finish = (
                        decision.estimated_finish
                        - options[int(action.option.split("_")[-1])].maneuver_seconds
                        + branch["maneuver_seconds"]
                    )
                    wait = (
                        max(0, decision.ready_seconds - decision.arrival_seconds)
                        if action.motion_mode == "approach"
                        else decision.ready_seconds
                    )
                    if finish <= remaining:
                        score[j] = finish + 0.3 * wait
            good = score < 1e3
            if not good.any():
                continue
            # Preserve near-optimal modes rather than choosing a single label by index.
            target = np.zeros(len(actions), dtype=np.float32)
            near = good & (score <= score[good].min() + 0.8)
            target[near] = np.exp(-(score[near] - score[good].min()) / 0.4)
            target /= target.sum()
            size = 48  # four sites * two efforts * three speeds * two motion modes
            xx.append(np.pad(x, ((0, size - len(x)), (0, 0))))
            masks.append(np.pad(mask, (0, size - len(mask))))
            labels.append(np.pad(target, (0, size - len(target))))
            costs.append(np.pad(score, (0, size - len(score)), constant_values=1e4))
        arrays.update(
            {
                f"{split}_x": np.asarray(xx, dtype=np.float32),
                f"{split}_mask": np.asarray(masks),
                f"{split}_target": np.asarray(labels),
                f"{split}_cost": np.asarray(costs),
            }
        )
        manifest["splits"][split] = dict(contexts=count, geometry_ids=[r["id"] for r in pool])
    groups = [set(s["geometry_ids"]) for s in manifest["splits"].values()]
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :])
    manifest["branches_sha256"] = hashlib.sha256(
        json.dumps(records, sort_keys=True).encode()
    ).hexdigest()
    np.savez_compressed(output, **arrays)
    manifest["dataset_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
