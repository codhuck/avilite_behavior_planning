"""Pair the original Forecast controller with control-rate crossing updates."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_consequences import audit
from analyze_courses import export
from study_consequences import DEVELOPMENT, KINDS, NEW, PROFILES, Crossing, cases, sha

BASE = Path(__file__).resolve().parents[1]
MODEL = BASE / "models/recovery_choice/model.json"


def schedule(course):
    for kind, profile, seed, mode in cases(course):
        if mode == "outlook":
            yield "development" if course in DEVELOPMENT else "repeat", kind, profile, seed
    if course in ("town04-22", "town04-23"):
        start = 851000 if course == "town04-22" else 852000
        for group, first in (("pilot", start), ("fresh", start + 10000)):
            for i in range(24):
                yield (
                    group,
                    KINDS[i % len(KINDS)],
                    PROFILES[(i // len(KINDS)) % len(PROFILES)],
                    first + i,
                )


def protocol(course, metadata):
    from avlite_coordination_demo.planning.recovery_choice import ENTRY_INTERVAL
    from avlite_coordination_demo.scenarios import recovery_study as api

    paths = [MODEL, Path(__file__).resolve(), BASE / "planning/behavior_policy.py"]
    paths.extend(
        BASE / "tools" / x
        for x in ("study_consequences.py", "study_crossing_changes.py", "analyze_consequences.py")
    )
    for sub in ("planning", "scenarios"):
        paths.extend((BASE / sub).glob("recovery_*.py"))
    return dict(
        course=metadata,
        dt=api.DT,
        goal=api.GOAL,
        deadline=api.HORIZON,
        interval=ENTRY_INTERVAL,
        observe_until=30,
        cases=list(map(list, schedule(course))),
        sources={str(p.relative_to(BASE)): sha(p) for p in paths},
    )


def filename(kind, profile, seed, adaptive):
    return f"{kind}-{profile}-{seed}-{'updated' if adaptive else 'baseline'}.json"


def run(root, course, port):
    from avlite_coordination_demo.scenarios import recovery_carla as sim
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    weights = np.array(json.loads(MODEL.read_text())["weights"])
    sim.COURSES.update(NEW)
    folder = root / course
    folder.mkdir(exist_ok=True, parents=True)
    with closing(sim.build(port, course, feedback=True)) as road:
        record = folder / "protocol.json"
        cfg = protocol(course, road.metadata)
        if record.exists() and json.loads(record.read_text()) != cfg:
            raise ValueError("Changed control study protocol")
        record.write_text(json.dumps(cfg, sort_keys=True, indent=2))
        for i, (_, kind, profile, seed) in enumerate(schedule(course)):
            for adaptive in (bool(i % 2), not bool(i % 2)):
                dest = folder / filename(kind, profile, seed, adaptive)
                if dest.exists():
                    continue
                traffic = Traffic(
                    Crossing(api.Trial.generate("mixed", seed), kind, api.DT), profile
                )
                trace = []
                with closing(road(traffic)) as world:
                    result = api.drive(
                        traffic,
                        "interactive",
                        weights,
                        world,
                        trace=trace,
                        observe_until=30,
                        matched=True,
                        anticipate=True,
                        adaptive_entry=adaptive,
                    )
                raw = dict(
                    course=course,
                    seed=seed,
                    kind=kind,
                    profile=profile,
                    mode="outlook",
                    adaptive_entry=adaptive,
                    result=result,
                    trace=trace,
                    ego_inputs=traffic.inputs,
                    participants=world.participants,
                    collisions=world.collisions,
                    refinements=[],
                    demands=world.demands,
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw, allow_nan=False, separators=(",", ":")))
                tmp.replace(dest)
                print(
                    course, i + 1, dest.stem, result["reason"], round(result["time"], 2), flush=True
                )


def analyze(root, course):
    folder = root / course
    cfg = json.loads((folder / "protocol.json").read_text())
    if cfg["course"]["course"] != course or cfg != protocol(course, cfg["course"]):
        raise ValueError("Unexpected experiment configuration")
    rows = []
    for group, kind, profile, seed in schedule(course):
        pair = []
        for adaptive in (False, True):
            raw = json.loads((folder / filename(kind, profile, seed, adaptive)).read_text())
            if raw["adaptive_entry"] is not adaptive or "participants" not in raw:
                raise ValueError("Incorrect control variant")
            row = audit(raw, (course, kind, profile, seed, "outlook"))
            if len(raw["demands"]) != len(raw["ego_inputs"]):
                raise ValueError("Incomplete command history")
            if any(not np.isfinite(a) or not -5 <= a <= 2.4 for a, *_ in raw["demands"]):
                raise ValueError("Unexpected acceleration demand")
            pair.append((row, raw["ego_inputs"][0], raw["trace"][0]["tracks"]))
        (old, *start), (new, *other) = pair
        if start != other or old["clear"] != new["clear"]:
            raise ValueError(f"Unmatched pair {seed}")
        data = dict(
            group=group, course=course, kind=kind, profile=profile, seed=seed, clear=old["clear"]
        )
        for label, item in (("base", old), ("updated", new)):
            for k in (
                "reason",
                "time",
                "entry",
                "margin",
                "sensor",
                "gap",
                "background_gap",
                "stopped",
                "success",
            ):
                data[f"{label}_{k}"] = item[k]
        data["saved_s"] = round(old["time"] - new["time"], 4)
        rows.append(data)
    export(folder / "pairs.csv", rows)
    print(course, len(rows), "pairs verified", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(BASE.parent))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("courses", nargs="+", choices=[*NEW, *DEVELOPMENT])
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for name in args.courses:
        if not args.audit_only:
            run(args.root, name, args.port)
        analyze(args.root, name)
