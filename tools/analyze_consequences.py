"""Audit the locked crossing study from trajectories and paired driver inputs."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from analyze_recovery import paired
from study_consequences import DEVELOPMENT, KINDS, MODES, NEW, Crossing, cases, sha


def audit(raw, key, *, deadline=20.0):
    from avlite_coordination_demo.planning.recovery_choice import ENTRY_INTERVAL, FRONT_CLEARANCE
    from avlite_coordination_demo.scenarios.recovery_study import DT, GOAL, Scene, Trial
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    course, kind, profile, seed, mode = key
    r, trace, frames = raw["result"], raw["trace"], raw["ego_inputs"]
    if (
        tuple(raw[k] for k in ("course", "kind", "profile", "seed", "mode")) != key
        or r["seed"] != seed
        or r["reason"]
        not in ("complete", "late", "contact", "boundary", "background_contact", "timeout")
        or r["family"] != "mixed"
        or (r["reason"] == "timeout" and r["time"] != 30)
        or r["mode"] != (mode if mode in ("tree", "replan") else "interactive")
        or r["success"] != int(r["reason"] == "complete")
        or not frames
        or len(frames) != round(r["time"] / DT)
        or len(trace) != (len(frames) + 7) // 8
        or r["time"] > 30
        or (
            r["reason"] in ("complete", "late")
            and (r["progress"] < GOAL or (r["time"] <= deadline + 1e-9) != bool(r["success"]))
        )
    ):
        raise ValueError(f"Invalid trial {key}")
    run = Crossing(Trial.generate("mixed", seed), kind, DT)
    if "participants" in raw:
        part = raw["participants"]
        keys = {o.key for o in Traffic(run, profile).current}
        ids = [part["sensor"], part["ego"], *part["tracks"].values()]
        if (
            set(part["tracks"]) != keys
            or len(ids) != len(set(ids))
            or min(ids) <= 0
            or part["frame"] <= 0
            or bool(raw["collisions"]) != bool(r["sensor"])
            or any(c["ego"] != part["ego"] for c in raw["collisions"])
        ):
            raise ValueError(f"Inconsistent CARLA actor log {key}")
    traffic = Traffic(run, profile)
    entry = None
    for i, frame in enumerate(frames):
        scene = Scene(i * DT, *frame, run.speed, traffic.current)
        if not scene.valid():
            raise ValueError(f"Invalid input {key} {i}")
        if i % 8 == 0:
            q = trace[i // 8]
            if (q["t"], q["x"], q["y"], q["v"]) != (scene.stamp, *frame[:3]) or q["tracks"] != [
                vars(o) for o in traffic.current
            ]:
                raise ValueError(f"Driver mismatch {key} {i}")
        if entry is None and scene.x >= run.original.x - FRONT_CLEARANCE:
            entry = scene.stamp
        traffic.advance(scene)
    if any(r[k] != v for k, v in traffic.metrics().items()):
        raise ValueError(f"Replayed traffic differs for {key}")
    clear = next(
        i * DT
        for i in range(round(run.start / DT), round(30 / DT))
        if not -5.15 < run.traffic(i * DT)[run.index].y < 1.65
    )
    events = raw["refinements"]
    if events and mode != "guided":
        raise ValueError(f"Unexpected refinement {key}")
    return dict(
        course=course,
        kind=kind,
        profile=profile,
        seed=seed,
        mode=mode,
        reason=r["reason"],
        success=r["success"],
        time=round(r["time"], 4),
        cruise=run.speed,
        crossing_m=run.original.x,
        earliest_cruise=clear
        + ENTRY_INTERVAL
        + (GOAL - run.original.x + FRONT_CLEARANCE) / run.speed,
        clear=clear,
        entry=entry,
        margin=round(entry - clear, 5) if entry is not None else None,
        gap=r["min_gap"],
        sensor=r["sensor"],
        background_gap=r["background_gap"],
        stopped=r["stopped"],
        changes=r["changes"],
        p95_ms=r["p95_ms"],
        projected=sum("outlook" in q for q in trace),
        overrides=sum(q.get("outlook", {}).get("switched", False) for q in trace),
        requests=len(events),
        applied=sum(bool(e["controls"]) for e in events),
        corrections=sum(len(e["controls"]) for e in events),
        delayed=sum(e.get("end") in ("prefix_late", "suffix_late") for e in events),
    )


def stats(rows):
    reasons = Counter(r["reason"] for r in rows)
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    return dict(
        n=len(rows),
        **{
            s: reasons[s]
            for s in ("complete", "late", "timeout", "contact", "background_contact", "boundary")
        },
        no_entry=len(rows) - len(margins),
        minimum=min(margins, default=None),
        short=sum(m < 1.25 for m in margins),
        mean_capped_s=round(
            np.mean([r["time"] if r["reason"] in ("late", "complete") else 30 for r in rows]), 4
        ),
        corrected_runs=sum(bool(r["corrections"]) for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "sensor",
                "projected",
                "overrides",
                "requests",
                "applied",
                "corrections",
                "delayed",
            )
        },
    )


def analyze(root, previous, development_only=False, repeat=None, sources=None):
    plugin = Path(__file__).resolve().parents[1]
    with (previous / "arrivals.csv").open() as f:
        old = {(r["course"], r["kind"], r["profile"], int(r["seed"])): r for r in csv.DictReader(f)}
    if len(old) != 240:
        raise ValueError("Expected 240 previous development cases")
    dev = []
    fresh = {}
    common = None
    worker = None
    for course in [*DEVELOPMENT, *(() if development_only else NEW)]:
        path = (repeat if repeat and (repeat / course).exists() else root) / course
        conf = json.loads((path / "protocol.json").read_text())
        if (
            path.parent != root
            and json.loads((root / course / "protocol.json").read_text()) != conf
        ):
            raise ValueError(f"Different protocol in repeat of {course}")
        if (
            conf["cases"] != list(map(list, cases(course)))
            or conf["course"]["course"] != course
            or (conf["goal"], conf["deadline"], conf["dt"], conf["observe_until"])
            != (175, 20, 0.05, 30)
            or any(sha((sources or plugin) / p) != h for p, h in conf["sources"].items())
            or conf["model"] != sha(plugin / "models/recovery_choice/model.json")
        ):
            raise ValueError(f"Protocol mismatch {course}")
        common = common or conf["sources"]
        worker = worker or conf["diffusion"]
        if common != conf["sources"] or (
            course in NEW and (not worker or conf["diffusion"] != worker)
        ):
            raise ValueError(f"Unmatched sources for {course}")
        for kind, profile, seed, mode in cases(course):
            prefix = f"{kind}-{profile}-{seed}"
            raw = json.loads((path / f"{prefix}-{mode}.json").read_text())
            key = course, kind, profile, seed
            row = audit(raw, (*key, mode))
            start = raw["ego_inputs"][0], raw["trace"][0]["tracks"]
            if course in DEVELOPMENT:
                base = old[key]
                ref = json.loads(
                    (previous / f"{course}-interactive" / f"{prefix}.json").read_text()
                )
                if (
                    start != (ref["ego_inputs"][0], ref["trace"][0]["tracks"])
                    or row["clear"] != float(base["current_clear"])
                    or ref["result"]["time"] != float(base["current_time"])
                    or ref["result"]["success"] != int(base["current_success"])
                ):
                    raise ValueError(f"Development mismatch {key}")
                row.update(
                    band=base["current_timing_band"],
                    old_success=int(base["current_success"]),
                    old_s=float(base["current_time"]),
                )
                dev.append(row)
            else:
                first, group = fresh.setdefault(key, (start, {}))
                if first != start or mode in group:
                    raise ValueError(f"Unpaired {key}")
                group[mode] = row
        print(course, "verified", flush=True)
    export(root / "development.csv", dev)
    summary = {}
    for band in ("all", *sorted({r["band"] for r in dev})):
        subset = [r for r in dev if band == "all" or r["band"] == band]
        summary[band] = dict(
            **stats(subset),
            old=sum(r["old_success"] for r in subset),
            gained=sum(r["success"] > r["old_success"] for r in subset),
            lost=sum(r["success"] < r["old_success"] for r in subset),
            mean_gain_s=round(np.mean([r["old_s"] - r["time"] for r in subset]), 4),
        )
    (root / "development.json").write_text(json.dumps(summary, indent=2) + "\n")
    if development_only:
        return
    if (
        len(fresh) != 108
        or len({k[-1] for k in fresh}) != len(fresh)
        or any(set(g) != set(MODES) for _, g in fresh.values())
    ):
        raise ValueError("Incomplete paired matrix")
    rows = [g[m] for _, g in fresh.values() for m in MODES]
    if repeat:
        # Preserve a separate ledger of every recorded original, including interrupted sessions.
        original = []
        for row in rows:
            name = row["course"]
            if not (repeat / name).exists():
                original.append(row)
                continue
            key = tuple(row[k] for k in ("course", "kind", "profile", "seed", "mode"))
            path = root / name / ("-".join(map(str, key[1:])) + ".json")
            if path.exists():
                original.append(audit(json.loads(path.read_text()), key))
        export(root / "original.csv", original)
        export(
            root / "sensitivity.csv",
            [dict(mode=m, **stats([r for r in original if r["mode"] == m])) for m in MODES],
        )
    export(root / "validation.csv", rows)
    export(
        root / "groups.csv",
        [
            dict(
                group=label,
                mode=m,
                **stats(
                    [
                        r
                        for r in rows
                        if r["mode"] == m and label in ("all", r["course"], r["kind"], r["profile"])
                    ]
                ),
            )
            for label in ("all", *NEW, *KINDS, "following", "responsive")
            for m in MODES
        ],
    )
    results = []
    for pre, post in [
        ("tree", "outlook"),
        ("replan", "outlook"),
        ("paced", "outlook"),
        ("outlook", "guided"),
    ]:
        delta = np.array([g[post]["success"] - g[pre]["success"] for _, g in fresh.values()])
        results.append(dict(pre=pre, post=post, **paired(delta.reshape(len(NEW), -1))))
    export(root / "paired.csv", results)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument(
        "--repeat", type=Path, help="Directory containing complete repeated courses"
    )
    parser.add_argument(
        "--sources",
        type=Path,
        help="Archived source directory to check against the protocol hashes",
    )
    args = parser.parse_args()
    analyze(args.root, args.previous, args.development_only, args.repeat, args.sources)
