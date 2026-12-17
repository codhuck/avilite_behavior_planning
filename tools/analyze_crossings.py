"""Compare intersection timing on the paired CARLA recovery study."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from analyze_feedback import diagnose
from analyze_recovery import paired

MODES = ("interactive", "guided_refresh")


def match(old, new, mode):
    for name in (
        "backend",
        "traffic",
        "first",
        "count",
        "families",
        "workers",
        "goal",
        "timeout",
        "course",
        "speed_feedback",
        "model_sha",
    ):
        if old[name] != new[name]:
            raise ValueError(f"Different {name}")
    if not new["speed_feedback"] or new["families"] != ["mixed"]:
        raise ValueError("Expected speed feedback and mixed traffic")
    if mode not in old["modes"] or mode not in new["modes"]:
        raise ValueError(f"Missing {mode}")
    if mode == "guided_refresh" and old["diffusion_sha"] != new["diffusion_sha"]:
        raise ValueError("Different model")
    # The original cohort predates the optional extension of observation time.
    for path in old["sources"].keys() | new["sources"].keys():
        if path not in ("planning/recovery_choice.py", "scenarios/recovery_study.py"):
            if old["sources"].get(path) != new["sources"].get(path):
                raise ValueError(f"Different source {path}")


def measure(record, trial):
    """Offline measurements only. The generated pedestrian walks across both lanes."""
    from avlite_coordination_demo.scenarios.recovery_study import DT

    result = record["result"]
    trace = record["trace"]
    positions = record["ego_inputs"]
    if len(positions) != round(result["time"] / DT) or trial.digest() != result["traffic_sha"]:
        raise ValueError("Different schedule or incomplete trace")
    person = next(i for i, obj in enumerate(trace[0]["tracks"]) if obj["pedestrian"])
    crossing = trace[0]["tracks"][person]["x"]
    clear = entry = exit_time = None
    for i, (x, y, v, vy) in enumerate(positions):
        t = i * DT
        if clear is None and trial.traffic(t)[person].y >= 1.65:
            clear = t
        if entry is None and x >= crossing - 2.65:
            entry = t
        if exit_time is None and x >= crossing + 2.65:
            exit_time = t
    if None in (clear, entry, exit_time):
        raise ValueError("Incomplete crossing, inspect trial before aggregating")
    # Count orders to brake in the last two seconds of occupancy separately
    # from early yielding and time spent stationary in other parts of the drive.
    near = [q for q in trace if clear - 2 <= q["t"] < clear]
    return dict(
        outcome=result["reason"],
        time=result["time"],
        progress=result["progress"],
        gap=result["min_gap"],
        sensor=result["sensor"],
        clear=clear,
        entry_margin=entry - clear,
        exit_s=exit_time,
        exit_speed=positions[round(exit_time / DT)][2],
        vetoes=sum(q["reason"] == "crossing" for q in near),
        stopped_at_clear=int(
            any(
                v < 0.2
                for i, (_, _, v, _) in enumerate(positions)
                if clear - 2 <= i * DT <= clear + 0.4
            )
        ),
        late_model=sum(
            e["end"] in ("prefix_late", "suffix_late") for e in record.get("refinements", [])
        ),
    )


def compare(baseline, final):
    from avlite_coordination_demo.scenarios.recovery_carla import COURSES
    from avlite_coordination_demo.scenarios.recovery_study import Trial

    rows = []
    for course in sorted(set(COURSES) - {"legacy"}):
        for profile in ("following", "responsive"):
            cell = f"{course}_{profile}"
            after = final / cell
            new = json.loads((after / "protocol.json").read_text())
            if new["course"]["course"] != course or new["traffic"] != profile:
                raise ValueError("Wrong cell")
            for path, digest in new["sources"].items():
                if (
                    hashlib.sha256(
                        (Path(__file__).resolve().parents[1] / path).read_bytes()
                    ).hexdigest()
                    != digest
                ):
                    raise ValueError(f"Current source differs from {path}")
            with (after / "runs.csv").open() as f:
                manifest = list(csv.DictReader(f))
            for mode in MODES:
                before = baseline / ("interactive" if mode == "interactive" else "ac") / cell
                if not before.exists():
                    before = baseline / cell
                match(json.loads((before / "protocol.json").read_text()), new, mode)
                seeds = [int(x["seed"]) for x in manifest if x["mode"] == mode]
                if len(set(seeds)) != len(seeds) or len(seeds) != new["count"]:
                    raise ValueError("Missing or duplicated seeds")
                for seed in sorted(seeds):
                    name = f"mixed-{seed}-{mode}.json"
                    old, current = [json.loads((d / name).read_text()) for d in (before, after)]
                    if (
                        old["ego_inputs"][0] != current["ego_inputs"][0]
                        or old["trace"][0]["tracks"] != current["trace"][0]["tracks"]
                    ):
                        raise ValueError(f"Initial state changed for {name}")
                    trial = Trial.generate("mixed", seed)
                    row = dict(course=course, traffic=profile, seed=seed, mode=mode)
                    for label, rec in (("old", old), ("new", current)):
                        result = rec["result"]
                        if (result["seed"], result["mode"], result["course"]) != (
                            seed,
                            mode,
                            course,
                        ):
                            raise ValueError(f"Invalid result for {name}")
                        row.update({f"{label}_{k}": v for k, v in measure(rec, trial).items()})
                    row["diagnostic"] = diagnose(current, new)["diagnostic"]
                    rows.append(row)
    return rows


def summary(rows, mode):
    subset = [r for r in rows if r["mode"] == mode]
    cells = sorted({(r["course"], r["traffic"]) for r in subset})
    seeds = sorted({r["seed"] for r in subset})
    changes = {
        (r["course"], r["traffic"], r["seed"]): int(r["new_outcome"] == "complete")
        - int(r["old_outcome"] == "complete")
        for r in subset
    }
    if len(changes) != len(subset) or len(subset) != len(cells) * len(seeds):
        raise ValueError("Incomplete matrix")
    delta = np.array([[changes[c, p, s] for s in seeds] for c, p in cells])
    stats = dict(mode=mode, n=len(subset), **paired(delta, blocks=[list(range(len(cells)))]))
    for prefix in ("old_", "new_"):
        for name in ("complete", "timeout", "contact", "boundary", "background_contact"):
            stats[prefix + name] = sum(r[prefix + "outcome"] == name for r in subset)
        for name in ("sensor", "late_model", "stopped_at_clear"):
            stats[prefix + name] = sum(r[prefix + name] for r in subset)
        stats[prefix + "braked"] = sum(r[prefix + "vetoes"] > 0 for r in subset)
        for name in ("exit_s", "exit_speed", "time"):
            stats[prefix + name] = float(np.mean([r[prefix + name] for r in subset]))
        for name in ("entry_margin", "gap"):
            stats[prefix + "min_" + name] = min(r[prefix + name] for r in subset)
    return stats


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("final", type=Path)
    args = parser.parse_args()
    rows = compare(args.baseline, args.final)
    results = [summary(rows, m) for m in MODES]
    export(args.final / "comparison.csv", rows)
    export(args.final / "crossings.csv", results)
    for result in results:
        print(result)
