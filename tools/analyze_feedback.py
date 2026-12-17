"""Compare longitudinal control on matched two-lane CARLA trials."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from analyze_courses import export
from analyze_recovery import analyze, paired


def cruise_projection(speed, cruise, seconds):
    """Distance under constant +2.4 acceleration up to cruise, ignoring traffic."""
    ramp = min(seconds, max(0.0, cruise - speed) / 2.4)
    return speed * seconds + 2.4 * ramp * (seconds - ramp * 0.5)


def check_protocol(before, after, mode):
    for key in (
        "backend",
        "course",
        "traffic",
        "families",
        "model_sha",
        "goal",
        "timeout",
        "workers",
    ):
        if before[key] != after[key]:
            raise ValueError(f"Unmatched {key}")
    if mode != "interactive" and before["diffusion_sha"] != after["diffusion_sha"]:
        raise ValueError("Diffusion sampler or checkpoint changed")
    if before.get("speed_feedback") or not after.get("speed_feedback"):
        raise ValueError("Expected legacy and feedback adapters")
    for key in set(before["sources"]) | set(after["sources"]):
        if key not in ("scenarios/recovery_carla.py", "tools/recovery_study.py"):
            if before["sources"].get(key) != after["sources"].get(key):
                raise ValueError(f"Unmatched source {key}")


def diagnose(record, protocol):
    from avlite_coordination_demo.planning.recovery_choice import (
        APPROACH_SKILLS,
        CrossingGuard,
        Scene,
        Track,
        release_acceleration,
    )
    from avlite_coordination_demo.scenarios.recovery_carla import SpeedTracker
    from avlite_coordination_demo.scenarios.recovery_study import DT, Trial
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    result = record["result"]
    trace = record["trace"]
    frames = record["ego_inputs"]
    demands = record.get("demands")
    if protocol.get("speed_feedback") and (not demands or len(demands) != len(frames)):
        raise ValueError("Incomplete actuator trace")
    trial = Trial.generate(result["family"], result["seed"])
    tracker = SpeedTracker()
    # Pre-guard experiments held acceleration constant for the entire 400 ms.
    # For the current driver, reconstruct the tracks at every control tick.
    source = "scenarios/recovery_study.py"
    driver_sha = hashlib.sha256(
        (Path(__file__).resolve().parents[1] / source).read_bytes()
    ).hexdigest()
    guarded = protocol.get("sources", {}).get(source) == driver_sha
    guard = CrossingGuard(DT) if guarded else None
    traffic = (
        Traffic(trial, protocol["traffic"]) if guarded and protocol["traffic"] != "script" else None
    )
    walk = next(t for t in trace[0]["tracks"] if t["pedestrian"])
    goal, timeout = protocol["goal"], protocol["timeout"]
    crossed = None
    margin = None
    hard = []
    for i, (x, y, v, vy) in enumerate(frames):
        if i % 8 == 0:
            row = trace[i // 8]
            tracks = tuple(Track(**o) for o in row["tracks"])
            scene = Scene(i * DT, x, y, v, vy, trial.speed, tracks)
            index = ("home", "pass", "yield").index(row["action"])
            plan = APPROACH_SKILLS[index].solve(scene)
            acc = plan.acceleration
        if guard:
            observed = traffic.current if traffic else trial.traffic(i * DT)
            frame = Scene(i * DT, x, y, v, vy, trial.speed, observed)
            if i % 8 == 0 and frame != scene:
                raise ValueError(f"Observation mismatch at tick {i}")
            acc = guard.limit(frame, release_acceleration(frame, scene, plan))
            if traffic:
                traffic.advance(frame)
        if demands:
            demand, grade, throttle, brake = demands[i]
            if demand != acc or tracker.effort(v, acc, grade) != (throttle, brake):
                raise ValueError(f"Control mismatch at tick {i}")
        if acc <= -4.99 and v >= 3 and i + 1 < len(frames):
            hard.append((v - frames[i + 1][2]) / DT)
        if crossed is None and x >= walk["x"] + 2.65:
            crossed = i * DT
            margin = x + cruise_projection(v, trial.speed, timeout - crossed) - goal
    cause = result["reason"]
    if cause == "timeout":
        if result["progress"] >= goal:
            cause = "not_centered"
        elif crossed is None:
            cause = "before_crossing_exit"
        elif margin < 0:
            cause = "negative_margin_at_exit"
        else:
            cause = "lost_progress_after_exit"
    return dict(
        outcome=result["reason"],
        diagnostic=cause,
        progress=result["progress"],
        time=result["time"],
        cruise=trial.speed,
        gap=result["min_gap"],
        sensor=result["sensor"],
        stopped=result["stopped"],
        exit_s=crossed,
        projected_margin=margin,
        hard_ticks=len(hard),
        decel_sum=sum(hard),
        late=sum(e["end"] in ("prefix_late", "suffix_late") for e in record.get("refinements", [])),
    )


def compare_cell(old, new, mode):
    before, after = [json.loads((folder / "protocol.json").read_text()) for folder in (old, new)]
    check_protocol(before, after, mode)
    if mode not in after["modes"] or mode not in before["modes"]:
        raise ValueError("Missing comparison arm")
    with (new / "runs.csv").open() as f:
        manifest = [item for item in csv.DictReader(f) if item["mode"] == mode]
    if (
        len(manifest) != after["count"]
        or len({item["seed"] for item in manifest}) != after["count"]
    ):
        raise ValueError("Incomplete seed list")
    results = []
    for item in manifest:
        name = f"mixed-{item['seed']}-{mode}.json"
        records = [json.loads((folder / name).read_text()) for folder in (old, new)]
        a, b = records
        for key in ("mode", "seed", "course", "traffic_sha", "family"):
            if a["result"][key] != b["result"][key] or str(b["result"][key]) != item[key]:
                raise ValueError(f"Pair mismatch for {name}")
        if (
            a["ego_inputs"][0] != b["ego_inputs"][0]
            or a["trace"][0]["tracks"] != b["trace"][0]["tracks"]
        ):
            raise ValueError(f"Different initial conditions for {name}")
        row = dict(course=item["course"], traffic=after["traffic"], seed=item["seed"], mode=mode)
        for label, record, protocol in zip(("old", "new"), records, (before, after), strict=True):
            row.update({f"{label}_{k}": val for k, val in diagnose(record, protocol).items()})
        results.append(row)
    return results


def summary(rows, mode):
    part = [r for r in rows if r["mode"] == mode]
    seeds = sorted({r["seed"] for r in part})
    cells = sorted({(r["course"], r["traffic"]) for r in part})
    outcomes = {
        (r["course"], r["traffic"], r["seed"]): int(r["new_outcome"] == "complete")
        - int(r["old_outcome"] == "complete")
        for r in part
    }
    if len(outcomes) != len(part) or len(part) != len(seeds) * len(cells):
        raise ValueError("Incomplete or duplicated matrix")
    delta = np.array([[outcomes[c, t, s] for s in seeds] for c, t in cells])
    result = dict(
        mode=mode, n=len(part), seeds=len(seeds), **paired(delta, blocks=[list(range(len(cells)))])
    )
    for label in ("old", "new"):
        ticks = sum(r[label + "_hard_ticks"] for r in part)
        for code in ("complete", "timeout", "contact", "boundary", "background_contact"):
            result[label + "_" + code] = sum(r[label + "_outcome"] == code for r in part)
        result[label + "_decel"] = (
            sum(r[label + "_decel_sum"] for r in part) / ticks if ticks else None
        )
        result[label + "_sensor"] = sum(r[label + "_sensor"] for r in part)
        result[label + "_late"] = sum(r[label + "_late"] for r in part)
    return result


def study(baseline, output):
    from avlite_coordination_demo.scenarios.recovery_carla import COURSES

    rows = []
    modes = ("interactive", "guided_refresh")
    for course in COURSES:
        if course == "legacy":
            continue
        for traffic in ("following", "responsive"):
            cell = f"{course}_{traffic}"
            for mode in modes:
                if mode == "interactive":
                    folder = output / mode / cell
                else:
                    folder = (
                        output / "ac" / cell if (output / "ac" / cell).exists() else output / cell
                    )
                analyze(folder)
                rows.extend(compare_cell(baseline / cell, folder, mode))
    if {(x["course"], x["traffic"], x["seed"]) for x in rows if x["mode"] == modes[0]} != {
        (x["course"], x["traffic"], x["seed"]) for x in rows if x["mode"] == modes[1]
    }:
        raise ValueError("Missing paired method")
    export(output / "comparison.csv", rows)
    export(output / "feedback.csv", [summary(rows, m) for m in modes])
    return rows


if __name__ == "__main__":
    from _bootstrap import load_plugin

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(len(study(args.baseline, args.output)), "matched trials")
