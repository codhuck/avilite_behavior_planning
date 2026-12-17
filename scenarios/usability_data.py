"""Counterfactual full-mission outcomes for a fixed observed parking action."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..planning.computation import ComputeDecision, approach_time
from ..planning.diffusion_scheduler import action_inputs
from .compute_motion import calibrate, run_episode
from .diffusion_data import geometry_option


class ForcedActionScheduler:
    """Measure one action without rescuing its label through another search."""

    def __init__(self, runtime, effort, speed, mode):
        self.runtime = runtime
        self.effort, self.speed, self.mode = effort, speed, mode
        self.last_overhead = 0.0

    def choose(self, options, position, velocity, remaining, sim_per_wall=1.0, **kwargs):
        option = options[0]
        if (option.name, self.effort) in kwargs.get("excluded", ()):
            return None
        arrival = approach_time(option.entry - position, velocity, self.speed)
        if not math.isfinite(arrival):
            return None
        ready, known = self.runtime.estimate(self.effort)
        ready *= sim_per_wall
        finish = arrival + ready if self.mode == "wait" else max(arrival, ready)
        finish += option.maneuver_seconds
        # Do not reject on an approximate maneuver estimate: measure the outcome.
        return ComputeDecision(
            option.name, self.effort, self.speed, ready, arrival, finish, known, finish, self.mode
        )


def collect_usability(branches, output, counts=(24, 8, 8), seed=6051):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(Path(branches).read_text())
    rng = np.random.default_rng(seed)
    runtime, calibration = calibrate(3)
    root = Path(__file__).resolve().parents[1]
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ("planning", "execution", "parking", "scenarios")
        for p in (root / directory).glob("*.py")
    }
    rows, groups = [], {}
    for split, count in zip(("train", "validation", "test"), counts):
        pool = [r for r in source["records"] if r["split"] == split]
        if count > len(pool):
            raise ValueError("Not enough source geometries")
        chosen = [pool[i] for i in rng.choice(len(pool), count, replace=False)]
        groups[split] = [r["id"] for r in chosen]
        for record in chosen:
            entry = float(rng.uniform(4, 14))
            velocity = float(rng.uniform(0.5, 2.3))
            deadline = float(rng.choice([28, 36, 55]))
            item, obstacles = geometry_option(record, entry, "bay")
            actions, features, _, _ = action_inputs(
                [item.option],
                {"bay": item},
                obstacles,
                runtime,
                0,
                velocity,
                deadline,
                speeds=(0.6, 2.0),
            )
            for index, action in enumerate(actions):

                def factory(r, a=action):
                    return ForcedActionScheduler(r, a.effort, a.speed, a.motion_mode)

                report = run_episode(
                    runtime,
                    policy="compute_only",  # no rule-based slowing may change the forced action
                    dt=0.1,
                    options=[item],
                    deadline=deadline,
                    initial_velocity=velocity,
                    scheduler_factory=factory,
                    observation_fn=lambda t, obs=obstacles: obs,
                )
                valid = (
                    report["state"] == "COMPLETE"
                    and not report["collisions"]
                    and not report["boundary_violations"]
                )
                row = dict(
                    geometry_id=record["id"],
                    split=split,
                    action_index=index,
                    features=features[index].tolist(),
                    success=valid,
                    deadline=deadline,
                    entry=entry,
                    initial_velocity=velocity,
                    state=report["state"],
                    reason=report["reason"],
                    simulated_seconds=report["simulated_seconds"],
                    events=report["events"],
                    collisions=report["collisions"],
                    boundary_violations=report["boundary_violations"],
                )
                rows.append(row)
                name = f"{record['id']}-{index}.json"
                (output / name).write_text(json.dumps(report, allow_nan=False) + "\n")
                manifest = dict(
                    schema=1,
                    seed=seed,
                    splits=groups,
                    calibration=calibration,
                    branches_sha256=hashlib.sha256(Path(branches).read_bytes()).hexdigest(),
                    observation_source="static simulated polygons",
                    supervision="complete forced-action BasicSim rollout; no retries",
                    injected_delay_seconds=0,
                    sources=sources,
                    physics_dt=0.1,
                    records=rows,
                )
                (output / "outcomes.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(split, record["id"], len(rows), "physical attempts", flush=True)
    return manifest


def fresh_protocol(counts=(24, 12, 12), seed=8127):
    """Freeze new geometries and deadline margins before observing any outcomes."""
    if len(counts) != 3 or any(not isinstance(n, int) or n < 1 for n in counts):
        raise ValueError("Three positive geometry counts required")
    rng = np.random.default_rng(seed)
    records = []
    for split, count in zip(("train", "validation", "test"), counts):
        for i in range(count):
            records.append(
                dict(
                    id=f"fresh-{seed}-{split}-{i:04d}",
                    split=split,
                    dx=float(rng.uniform(6.5, 11.5)),
                    dy=float(rng.uniform(6.5, 11.5)),
                    half_width=float(rng.uniform(1.05, 2)),
                    occupied=bool(i % 10 == 9),
                    entry=float(rng.uniform(4, 14)),
                    velocity=float(rng.uniform(0.5, 2.3)),
                    deadline_margin=float(
                        rng.uniform(0.5, 4) if i % 2 == 0 else rng.uniform(12, 25)
                    ),
                )
            )
    return dict(
        schema=2,
        seed=seed,
        counts=list(counts),
        records=records,
        deadline_rule="fastest nominal completion plus preselected positive margin",
        outcome_selection=False,
    )


def collect_fresh_usability(output, counts=(24, 12, 12), seed=8127):
    """Collect a complete fresh cohort, retaining unsuccessful and occupied cases."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    protocol = fresh_protocol(counts, seed)
    protocol_path = output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    runtime, calibration = calibrate(3)
    runtime.save(output / "runtime.json")
    root = Path(__file__).resolve().parents[1]
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for d in ("planning", "execution", "parking", "scenarios")
        for p in (root / d).glob("*.py")
    }
    manifest = dict(
        schema=2,
        seed=seed,
        splits={
            s: [r["id"] for r in protocol["records"] if r["split"] == s]
            for s in ("train", "validation", "test")
        },
        calibration=calibration,
        sources=sources,
        physics_dt=0.1,
        protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        protocol=protocol,
        observation_source="static simulated polygons",
        supervision="complete forced-action BasicSim rollout; no retries",
        injected_delay_seconds=0,
        complete=False,
        records=[],
    )
    for number, record in enumerate(protocol["records"]):
        item, obstacles = geometry_option(record, record["entry"], "bay")
        args = ([item.option], {"bay": item}, obstacles, runtime, 0, record["velocity"])
        _, _, _, decisions = action_inputs(*args, 120, speeds=(0.6, 2.0))
        deadline = min(d.estimated_finish for d in decisions) + record["deadline_margin"]
        actions, features, mask, _ = action_inputs(*args, deadline, speeds=(0.6, 2.0))
        if not mask.any():
            raise ValueError("Protocol produced no nominal action")
        # Rotate which action runs first; each keeps its canonical action index.
        for offset in range(len(actions)):
            index = (number + offset) % len(actions)
            action = actions[index]
            report = run_episode(
                runtime,
                policy="compute_only",
                dt=0.1,
                options=[item],
                deadline=deadline,
                initial_velocity=record["velocity"],
                scheduler_factory=lambda r, a=action: ForcedActionScheduler(
                    r, a.effort, a.speed, a.motion_mode
                ),
                observation_fn=lambda t, obs=obstacles: obs,
            )
            row = dict(
                geometry_id=record["id"],
                split=record["split"],
                action_index=index,
                features=features[index].tolist(),
                nominally_admissible=bool(mask[index]),
                success=report["state"] == "COMPLETE"
                and not report["collisions"]
                and not report["boundary_violations"],
                deadline=deadline,
                entry=record["entry"],
                initial_velocity=record["velocity"],
                **{
                    k: report[k]
                    for k in (
                        "state",
                        "reason",
                        "simulated_seconds",
                        "events",
                        "collisions",
                        "boundary_violations",
                    )
                },
            )
            manifest["records"].append(row)
            (output / f"{record['id']}-{index}.json").write_text(
                json.dumps(report, allow_nan=False) + "\n"
            )
            temporary = output / "outcomes.tmp"
            temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            temporary.replace(output / "outcomes.json")
        print(record["split"], record["id"], len(manifest["records"]), "attempts", flush=True)
    manifest["complete"] = True
    (output / "outcomes.tmp").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output / "outcomes.tmp").replace(output / "outcomes.json")
    return manifest
