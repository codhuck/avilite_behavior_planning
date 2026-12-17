"""Replay the two-stage model on recorded road observations and verify local steering."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def replay(record, worker, profile):
    from avlite_coordination_demo.planning.recovery_choice import APPROACH_SKILLS
    from avlite_coordination_demo.planning.recovery_diffusion import Refinement
    from avlite_coordination_demo.scenarios.recovery_study import DT, Scene, Trial
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    result = record["result"]
    mode = result["mode"]
    events = record["refinements"]
    if (
        len(events),
        sum("released" in e for e in events),
        sum(len(e["controls"]) for e in events),
        sum(e["nfe"] for e in events),
    ) != tuple(result[k] for k in ("requests", "released", "controls", "nfe")):
        raise ValueError("Invalid event totals")
    if mode == "interactive":
        if events:
            raise ValueError("Unexpected baseline controls")
        return
    trial = Trial.generate(result["family"], result["seed"])
    drivers = Traffic(trial, profile)
    branch = Refinement(worker, mode, trial.seed)
    steering = 0.0
    for i, frame in enumerate(record["ego_inputs"]):
        scene = Scene(i * DT, *frame, trial.speed, drivers.current)
        if i % 8 == 0:
            row = record["trace"][i // 8]
            skill = APPROACH_SKILLS[("home", "pass", "yield").index(row["action"])]
            decision = SimpleNamespace(plan=skill.solve(scene), reason=row["reason"])
        delta = branch.tick(scene, decision)
        rate = scene.vy * max(1.0, 5 / max(0.25, scene.v))
        error = 1.45 * (decision.plan.lane - scene.y) - 2.05 * rate
        targets = np.clip(
            (error + np.array([0, 1.45 * delta])) * 2.5 / max(25.0, scene.v**2), -0.24, 0.24
        )
        nominal, steering = steering + np.clip(targets - steering, -0.032, 0.032)
        branch.record(scene.stamp, delta, nominal, steering)
        drivers.advance(scene)
    branch.stop("trial_end")
    for actual, saved in zip(branch.events, events, strict=True):
        # Timing is measured anew. The deadlines, event sequence and outputs must agree.
        for key in ("prefix_s", "suffix_s"):
            actual.pop(key, None)
        expected = {k: v for k, v in saved.items() if k not in ("prefix_s", "suffix_s")}
        if "pose" in actual:
            actual["pose"] = list(actual["pose"])
        if actual != expected:
            mismatch = sorted(
                k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k)
            )
            raise ValueError(f"Replay differs for {result['seed']} {mode} in {mismatch}")


def verify(directory, worker):
    from analyze_recovery import analyze

    protocol = json.loads((directory / "protocol.json").read_text())
    if (
        protocol["traffic"] not in ("following", "responsive")
        or worker.hashes != protocol["diffusion_sha"]
    ):
        raise ValueError("Requires matching model and reactive traffic")
    audit = analyze(directory)
    events = []
    with (directory / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            path = directory / f"{r['family']}-{r['seed']}-{r['mode']}.json"
            record = json.loads(path.read_text())
            replay(record, worker, protocol["traffic"])
            for e in record["refinements"]:
                controls = e["controls"]
                events.append(
                    dict(
                        course=protocol.get("course", {}).get("course", "basic"),
                        seed=r["seed"],
                        mode=r["mode"],
                        action=e["action"],
                        phase=e["phase"],
                        start=e["start"],
                        end=e["end"],
                        released=int("released" in e),
                        nfe=e["nfe"],
                        controls=len(controls),
                        elapsed_ms=1000 * (e["prefix_s"] + e.get("suffix_s", 0)),
                        max_delta=max((abs(b - a) for _, _, a, b in controls), default=0),
                    )
                )
    return events, audit


if __name__ == "__main__":
    import argparse
    import sys
    from contextlib import closing

    from _bootstrap import load_plugin
    from analyze_courses import export
    from recovery_worker import ModelWorker

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--diffusion-python", type=Path, required=True)
    parser.add_argument("--diffusion-root", type=Path, required=True)
    args = parser.parse_args()
    with closing(ModelWorker(args.diffusion_python, args.diffusion_root.resolve())) as worker:
        for directory in args.directories:
            events, audit = verify(directory, worker)
            if events:
                export(directory / "events.csv", events)
            report = dict(
                **audit, requests=len(events), controls=sum(e["controls"] for e in events)
            )
            (directory / "replay.json").write_text(json.dumps(report, indent=2))
            print(directory, report, flush=True)
