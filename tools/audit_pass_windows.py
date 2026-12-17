"""Check the nominal start forecast against a counterfactual lane-following replay."""

import argparse
import csv
import json
import sys
from pathlib import Path


def replay(api, trial, forecast):
    """Re-evaluate common pass admission on each new scene while holding the home lane."""
    world = api.BasicRoad(trial)
    previous = None
    try:
        for j, prediction in enumerate(forecast):
            scene = world.observe(j * 8 * api.DT, trial)
            # A fresh selector avoids commitment to the action it would have
            # taken on a previous tick. Only home has actually been executed.
            selector = api.RecoverySelector("replan")
            selector.previous = previous
            selector.submit(scene)
            observed = selector.commit(scene)
            if j:
                yield dict(
                    family=trial.family,
                    seed=trial.seed,
                    delay_s=round(scene.stamp, 2),
                    forecast=int(prediction),
                    admissible=int(observed.allowed[1]),
                )
            if j + 1 == len(forecast):
                break
            acceleration = api.SKILLS[0].solve(scene).acceleration
            for k in range(1, 9):
                world.step(0.0, acceleration, (8 * j + k) * api.DT, trial)
            previous = scene
    finally:
        world.close()


def audit(api, directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    if protocol["backend"] != "basic" or set(protocol["families"]) != set(api.WINDOWS):
        raise ValueError("Use the BasicSim window triplets")
    rows = []
    for family in api.WINDOWS:
        for k in range(protocol["count"]):
            seed = protocol["first"] + 100 * len(api.FAMILIES) + k
            trial = api.Trial.generate(family, seed)
            path = directory / f"{family}-{seed}-opportunity.json"
            log = json.loads(path.read_text())
            starts = log["trace"][0]["opportunity"]["starts"]
            if log["result"]["traffic_sha"] != trial.digest() or len(starts) != 7:
                raise ValueError(f"Inconsistent inputs for {path}")
            rows.extend(replay(api, trial, starts))
    with (directory / "forecast.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for family in api.WINDOWS:
        part = [r for r in rows if r["family"] == family]
        print(
            family,
            "forecast x admission",
            {
                (a, b): sum(r["forecast"] == a and r["admissible"] == b for r in part)
                for a in (0, 1)
                for b in (0, 1)
            },
        )


if __name__ == "__main__":
    from _bootstrap import load_plugin

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    from avlite_coordination_demo.scenarios import recovery_study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(recovery_study, parser.parse_args().directory)
