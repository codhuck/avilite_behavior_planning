"""Compare a pedestrian crossing normally and turning back on paired CARLA runs."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_consequences import audit
from analyze_courses import export
from study_consequences import NEW, Crossing, sha

DEADLINES = (20, 22, 25, 28)
ROADS = ("town04-22", "town04-23")


def cases(course):
    first = 841000 + 1000 * ROADS.index(course)
    for i in range(12):
        # Balance crossing order within each traffic profile and rotate deadlines.
        profile = ("responsive", "following")[i % 2]
        kinds = ("normal", "reverse") if (i // 2) % 2 == 0 else ("reverse", "normal")
        start = i % len(DEADLINES)
        for deadline in DEADLINES[start:] + DEADLINES[:start]:
            for kind in kinds:
                yield first + i, profile, kind, deadline


def behavior(raw):
    return tuple((q["action"], q["reason"]) for q in raw["trace"])


def run(root, port):
    from avlite_coordination_demo.scenarios import recovery_carla as sim
    from avlite_coordination_demo.scenarios import recovery_study as api
    from avlite_coordination_demo.scenarios.recovery_traffic import Traffic

    base = Path(__file__).resolve().parents[1]
    model = base / "models/recovery_choice/model.json"
    weights = np.asarray(json.loads(model.read_text())["weights"])
    sources = [
        model,
        Path(__file__).resolve(),
        base / "tools/study_consequences.py",
        base / "tools/study_crossing_changes.py",
        base / "tools/analyze_consequences.py",
        base / "planning/behavior_policy.py",
    ]
    for sub in ("scenarios", "planning"):
        sources.extend((base / sub).glob("recovery_*.py"))
    hashes = {str(p.relative_to(base)): sha(p) for p in sources}
    for name in ROADS:
        sim.COURSES[name] = NEW[name]
        folder = root / name
        folder.mkdir(exist_ok=True, parents=True)
        with closing(sim.build(port, name, feedback=True)) as road:
            settings = dict(
                course=road.metadata,
                sources=hashes,
                dt=api.DT,
                goal=api.GOAL,
                observe_until=30,
                cases=list(cases(name)),
            )
            record = folder / "protocol.json"
            encoded = json.dumps(settings, sort_keys=True, indent=2)
            if record.exists() and record.read_text() != encoded:
                raise ValueError("Changed protocol")
            record.write_text(encoded)
            for i, (seed, profile, kind, deadline) in enumerate(cases(name), 1):
                dest = folder / f"{seed}-{kind}-{deadline}.json"
                if dest.exists():
                    continue
                walk = Crossing(api.Trial.generate("mixed", seed), kind, api.DT)
                traffic = Traffic(walk, profile)
                trace = []
                with closing(road(traffic)) as world:
                    result = api.drive(
                        traffic,
                        "interactive",
                        weights,
                        world,
                        trace=trace,
                        deadline=deadline,
                        observe_until=30,
                        matched=True,
                        anticipate=True,
                    )
                raw = dict(
                    course=name,
                    kind=kind,
                    profile=profile,
                    seed=seed,
                    mode="outlook",
                    deadline=deadline,
                    trace=trace,
                    result=result,
                    ego_inputs=traffic.inputs,
                    participants=world.participants,
                    collisions=world.collisions,
                    refinements=[],
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw, allow_nan=False, separators=(",", ":")))
                tmp.replace(dest)
                print(name, i, dest.stem, result["reason"], round(result["time"], 2), flush=True)


def summarize(root):
    rows = []
    for name in ROADS:
        folder = root / name
        conf = json.loads((folder / "protocol.json").read_text())
        base = Path(__file__).resolve().parents[1]
        if (
            conf["cases"] != list(map(list, cases(name)))
            or conf["course"]["course"] != name
            or any(sha(base / f) != h for f, h in conf["sources"].items())
        ):
            raise ValueError("Unexpected experiment configuration")
        starts = {}
        anchor = {}
        for seed, profile, kind, deadline in cases(name):
            d = json.loads((folder / f"{seed}-{kind}-{deadline}.json").read_text())
            key = (name, kind, profile, seed, "outlook")
            if d["deadline"] != deadline or "participants" not in d:
                raise ValueError(f"Incomplete run {key}")
            start = d["ego_inputs"][0], d["trace"][0]["tracks"]
            if starts.setdefault(seed, start) != start:
                raise ValueError(f"Unmatched launch {key}")
            row = audit(d, key, deadline=deadline)
            if deadline == DEADLINES[0]:
                anchor[seed, kind] = (behavior(d), d["ego_inputs"])
            row.update(deadline=deadline, selection=behavior(d), inputs=d["ego_inputs"])
            rows.append(row)
        for r in rows:
            if r["course"] == name:
                original, frames = anchor[r["seed"], r["kind"]]
                r.update(
                    changed=r.pop("selection") != original, motion_changed=r.pop("inputs") != frames
                )
    export(root / "runs.csv", rows)
    summary = []
    for deadline in DEADLINES:
        groups = {
            kind: {r["seed"]: r for r in rows if r["deadline"] == deadline and r["kind"] == kind}
            for kind in ("normal", "reverse")
        }
        normal, reverse = groups.values()
        if normal.keys() != reverse.keys() or len(normal) != 24:
            raise ValueError("Unmatched pair")
        for kind, g in groups.items():
            group = list(g.values())
            summary.append(
                dict(
                    deadline=deadline,
                    kind=kind,
                    n=len(g),
                    on_time=sum(r["success"] for r in group),
                    arrived=sum(r["reason"] in ("late", "complete") for r in group),
                    contacts=sum(r["reason"] in ("contact", "background_contact") for r in group),
                    boundary=sum(r["reason"] == "boundary" for r in group),
                    min_margin=min(
                        (r["margin"] for r in group if r["margin"] is not None), default=None
                    ),
                    mean_clear=np.mean([r["clear"] for r in group]),
                    mean_capped_s=np.mean(
                        [r["time"] if r["reason"] in ("late", "complete") else 30 for r in group]
                    ),
                    changed=sum(r["changed"] for r in group),
                    motion_changed=sum(r["motion_changed"] for r in group),
                )
            )
    export(root / "summary.csv", summary)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        run(args.root, args.port)
    summarize(args.root)
