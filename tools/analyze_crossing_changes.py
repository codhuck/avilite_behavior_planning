"""Audit interrupted crossings and compare modes on matched seeds."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from analyze_recovery import paired


def read_trials(folder):
    """Use the same entry and exit definitions for archived and current trials."""
    from avlite_coordination_demo.planning.recovery_choice import ENTRY_INTERVAL, FRONT_CLEARANCE
    from avlite_coordination_demo.scenarios.recovery_study import DT, GOAL, HORIZON, Trial
    from study_crossing_changes import Interrupted

    cases = {}
    with (folder / "interruptions.csv").open() as stream:
        for row in csv.DictReader(stream):
            kind, profile, seed = row["kind"], row["profile"], int(row["seed"])
            key = kind, profile, seed
            if key in cases:
                raise ValueError(f"Duplicate {key}")
            raw = json.loads((folder / f"{kind}-{profile}-{seed}.json").read_text())
            r = raw["result"]
            frames = raw["ego_inputs"]
            run = Interrupted(Trial.generate("mixed", seed), kind, DT)
            if (
                r["seed"] != seed
                or r["mode"] != row.get("mode", "interactive")
                or r["reason"] != row["reason"]
                or r["time"] != float(row["time"])
                or r["success"] != int(r["reason"] == "complete")
                or len(frames) != round(r["time"] / DT)
                or r["sensor"] != int(row["sensor"])
                or r["min_gap"] != float(row["gap"])
            ):
                raise ValueError(f"Invalid ledger for {key}")
            if r["reason"] in ("complete", "late") and (
                (r["time"] <= HORIZON) != bool(r["success"]) or r["progress"] < GOAL
            ):
                raise ValueError(f"Invalid finish for {key}")
            for q in raw["trace"]:
                if q["tracks"][run.index] != vars(run.traffic(q["t"])[run.index]):
                    raise ValueError(f"Pedestrian mismatch for {key}")
            clear = next(
                i * DT
                for i in range(round(run.start / DT), round(30 / DT))
                if not -5.15 < run.traffic(i * DT)[run.index].y < 1.65
            )
            entry = next(
                (i * DT for i, f in enumerate(frames) if f[0] >= run.original.x - FRONT_CLEARANCE),
                None,
            )
            if clear != float(row["clear"]) or entry != (
                float(row["entry"]) if row["entry"] else None
            ):
                raise ValueError(f"Incorrect crossing time for {key}")
            # Optimistic time at the requested cruise speed from the first
            # permitted entry. This diagnostic is not a physical speed limit.
            remaining = GOAL - (run.original.x - FRONT_CLEARANCE)
            earliest = clear + ENTRY_INTERVAL + remaining / run.speed
            events = raw.get("refinements", [])
            cases[key] = dict(
                initial=(frames[0], raw["trace"][0]["tracks"]),
                reason=r["reason"],
                time=r["time"],
                success=r["success"],
                margin=round(entry - clear, 5) if entry is not None else None,
                gap=r["min_gap"],
                sensor=r["sensor"],
                background_gap=r["background_gap"],
                stopped=r["stopped"],
                switches=r["changes"],
                requests=len(events),
                corrections=sum(len(e["controls"]) for e in events),
                slow=sum(e.get("end") in ("prefix_late", "suffix_late") for e in events),
                cruise_estimate=earliest,
                clear=clear,
                entry=entry,
                entry_speed=frames[round(entry / DT)][2] if entry is not None else None,
                extra_wait=entry - clear - ENTRY_INTERVAL if entry is not None else None,
                after_entry=r["time"] - entry - remaining / run.speed
                if entry is not None and r["reason"] in ("complete", "late")
                else None,
            )
    return cases


def compare(previous, current, guided):
    if not current or current.keys() != guided.keys() or not previous.keys() <= current.keys():
        raise ValueError("Unmatched cases")
    result = []
    for key, c in current.items():
        row = dict(zip(("kind", "profile", "seed"), key, strict=True))
        for prefix, source in (("before", previous), ("current", current), ("guided", guided)):
            if key not in source:
                continue
            other = source[key]
            if other["initial"] != c["initial"]:
                raise ValueError(f"Unmatched initial state for {key}")
            row.update({f"{prefix}_{k}": v for k, v in other.items() if k != "initial"})
        result.append(row)
    return result


def contrast(rows, left, right):
    """Keep maps, walking patterns and traffic responses sharing a seed together."""
    changes = {}
    for row in rows:
        case = row["course"], row["kind"], row["profile"], row["seed"]
        if case in changes:
            raise ValueError("Duplicate comparison")
        changes[case] = row[f"{right}_success"] - row[f"{left}_success"]
    cells = sorted({c[:-1] for c in changes})
    seeds = sorted({c[-1] for c in changes})
    if not cells or len(cells) * len(seeds) != len(rows):
        raise ValueError("Unbalanced comparison")
    delta = np.array([[changes[(*cell, s)] for s in seeds] for cell in cells])
    return dict(
        reference=left,
        candidate=right,
        cases=len(rows),
        seeds=len(seeds),
        **paired(delta, blocks=[list(range(len(cells)))]),
    )


def analyze(root, baseline=None):
    """Compare archived interruptions or a fresh, three-way study on held-out seeds."""
    rows = []
    courses = ("town03-67", "town05-37", "basic") if baseline else ("town04-45", "town05-38")
    for course in courses:
        old = (
            baseline / ("basic" if course == "basic" else "turns-" + course.split("-")[0])
            if baseline
            else root / (course + "-before")
        )
        current = root / (course + "-interactive")
        guided = root / (course + "-guided_refresh")
        if course != "basic":
            maps = [json.loads((p / "course.json").read_text()) for p in (old, current, guided)]
            if maps[0] != maps[1] or maps[1] != maps[2] or maps[0]["course"] != course:
                raise ValueError(f"Course changed in {course}")
        a, b = [json.loads((p / "protocol.json").read_text()) for p in (current, guided)]
        if (
            a["course"] != (None if course == "basic" else course)
            or a.pop("mode") != "interactive"
            or b.pop("mode") != "guided_refresh"
            or a.pop("diffusion") is not None
            or not b.pop("diffusion")
            or a != b
        ):
            raise ValueError(f"Protocols differ in {course}")
        if not baseline:
            prior_protocol = json.loads((old / "protocol.json").read_text())
            if prior_protocol.pop("mode") != "interactive" or prior_protocol.pop("diffusion"):
                raise ValueError("Invalid reference mode")
            for key in ("planning/recovery_choice.py", "scenarios/recovery_study.py"):
                prior_protocol["sources"].pop(key)
                a["sources"].pop(key)
            if prior_protocol != a:
                raise ValueError(f"Reference protocol differs in {course}")
        expected = {
            (kind, profile, seed)
            for kind in a["kinds"]
            for profile in ("following", "responsive")
            for seed in range(a["first"], a["first"] + a["count"])
        }
        prior, now, model = [read_trials(path) for path in (old, current, guided)]
        if now.keys() != expected or prior.keys() != {
            k for k in expected if not baseline or course == "basic" or k[0] != "normal"
        }:
            raise ValueError(f"Incomplete study in {course}")
        rows.extend(dict(course=course, **r) for r in compare(prior, now, model))
    export(root / "pairs.csv", rows)
    hard = [r for r in rows if r["course"] != "basic" and r["kind"] in ("pause", "reverse")]
    export(
        root / "effects.csv",
        [contrast(hard, "before", "current"), contrast(hard, "current", "guided")],
    )
    return rows


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path, nargs="?", help="Omit for the three-way study")
    args = parser.parse_args()
    print(len(analyze(args.root, args.baseline)), "matched cases")
