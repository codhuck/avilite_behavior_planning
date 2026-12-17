"""Re-run failed 20 s missions in CARLA and measure late arrivals on the same trace."""

import argparse
import csv
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from recovery_worker import ModelWorker


def check_prefix(saved, traffic, world, actions):
    """Reject changed runs even if they finish at about the same time."""
    expected = saved["ego_inputs"]
    n = len(expected)
    if [list(sample) for sample in traffic.inputs[:n]] != expected:
        raise ValueError("Different ego positions before the deadline")
    if [list(sample) for sample in world.demands[:n]] != saved["demands"]:
        raise ValueError("Different actuator commands before the deadline")
    if len(actions) < len(saved["trace"]) or any(
        (a["action"], a["reason"], a["tracks"]) != (b["action"], b["reason"], b["tracks"])
        for a, b in zip(actions, saved["trace"])
    ):
        raise ValueError("Different behavior or traffic before the deadline")
    if len(traffic.inputs) <= n or traffic.inputs[n][0] != saved["result"]["progress"]:
        raise ValueError("Deadline position changed")


def observe(args):
    from avlite_coordination_demo.planning.recovery_diffusion import Refinement
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_carla import build
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    model = json.loads(args.model.read_text())
    destination = args.output
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    with (
        closing(build(args.port, args.course, feedback=True)) as course,
        closing(ModelWorker(args.diffusion_python, args.diffusion_root.resolve())) as worker,
        ProcessPoolExecutor(
            3, mp_context=multiprocessing.get_context("spawn"), initializer=load_plugin
        ) as pool,
    ):
        for folder in args.inputs:
            protocol = json.loads((folder / "protocol.json").read_text())
            if (
                protocol["course"] != course.metadata
                or not protocol["speed_feedback"]
                or protocol["workers"] != 3
                or protocol["timeout"] != api.HORIZON
                or protocol["goal"] != api.GOAL
                or protocol["model_sha"] != hashlib.sha256(args.model.read_bytes()).hexdigest()
                or protocol["diffusion_sha"] != worker.hashes
            ):
                raise ValueError("Simulator or model mismatch")
            with (folder / "runs.csv").open() as data:
                trials = [
                    r
                    for r in csv.DictReader(data)
                    if r["reason"] == "timeout" and r["mode"] == "guided_refresh"
                ]
            for item in trials:
                seed = int(item["seed"])
                mode = item["mode"]
                trial = api.Trial.generate("mixed", seed)
                if trial.digest() != item["traffic_sha"]:
                    raise ValueError("Scenario mismatch")
                profile = protocol["traffic"]
                source = folder / f"mixed-{seed}-{mode}.json"
                saved = json.loads(source.read_text())
                traffic = Traffic(trial, profile)
                branch = Refinement(worker, mode, seed)
                actions = []
                with closing(course(traffic)) as road:
                    try:
                        result = api.drive(
                            traffic,
                            "interactive",
                            np.asarray(model["weights"]),
                            road,
                            pool,
                            actions,
                            refiner=branch,
                            observe_until=25.0,
                        )
                    finally:
                        branch.stop("trial_end")
                    check_prefix(saved, traffic, road, actions)
                rows.append(
                    dict(
                        course=args.course,
                        traffic=profile,
                        seed=seed,
                        source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
                        reason=result["reason"],
                        arrival=result["time"],
                        success=result["success"],
                        gap=result["min_gap"],
                        sensor=result["sensor"],
                        progress_at_deadline=saved["result"]["progress"],
                        extra_seconds=result["time"] - api.HORIZON,
                    )
                )
                export(destination / f"{args.course}.csv", rows)
                print(len(rows), rows[-1], flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", required=True)
    parser.add_argument("--port", type=int, default=2490)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--diffusion-root", type=Path, required=True)
    parser.add_argument("--diffusion-python", required=True)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    observe(parser.parse_args())
