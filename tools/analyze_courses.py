"""Pair mixed-traffic trials across CARLA courses, resampling by scenario seed."""

import csv
import json
from pathlib import Path

import numpy as np


def export(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(directory, courses, profiles):
    from analyze_recovery import analyze, paired

    if len(courses) < 2 or len(set(courses)) != len(courses):
        raise ValueError("Provide at least two distinct courses")
    if not profiles or len(set(profiles)) != len(profiles):
        raise ValueError("Expected distinct traffic profiles")
    reference = None
    schedules = {}
    geometry = {}
    maps = {}
    combined = []
    summary = []
    verdicts = {}
    audits = []
    modes = ("interactive", "opportunity", "replan")
    for course in courses:
        for traffic in profiles:
            source = directory / f"{course}_{traffic}"
            protocol = json.loads((source / "protocol.json").read_text())
            location = protocol.pop("course")
            if reference is None and "diffusion_sha" in protocol:
                modes = ("refresh", "diffusion", "interactive")
                if "guided_refresh" in protocol["modes"]:
                    modes = ("guided_refresh", "guided", *modes)
            if (
                location["course"] != course
                or protocol.pop("traffic") != traffic
                or protocol["backend"] != "carla"
                or protocol["families"] != ["mixed"]
                or set(protocol["modes"]) != set(modes)
            ):
                raise ValueError(f"Unexpected protocol in {source}")
            if reference is None:
                reference = protocol
            if protocol != reference:
                raise ValueError(f"Experiment settings differ in {source}")
            if (
                geometry.setdefault(course, location) != location
                or maps.setdefault(location["map"], location["map_sha"]) != location["map_sha"]
                or location["server"] != next(iter(geometry.values()))["server"]
            ):
                raise ValueError(f"Course or simulator changed in {source}")
            audit = analyze(source)
            audits.append(dict(course=course, **audit))
            with (source / "summary.csv").open() as f:
                summary.extend(dict(course=course, traffic=traffic, **r) for r in csv.DictReader(f))
            with (source / "runs.csv").open() as f:
                for r in csv.DictReader(f):
                    seed = int(r["seed"])
                    if schedules.setdefault(seed, r["traffic_sha"]) != r["traffic_sha"]:
                        raise ValueError(f"Initial schedule changed for {seed}")
                    key = (course, traffic, seed, r["mode"])
                    verdicts[key] = int(r["success"])
                    combined.append(dict(traffic=traffic, **r))
    if len(schedules) != reference["count"]:
        raise ValueError("Seeds differ between courses")
    if len({g["reference_sha"] for g in geometry.values()}) != len(courses):
        raise ValueError("Duplicated road geometry")
    comparisons = []
    for label in [*profiles, "all"]:
        cells = [(c, p) for c in courses for p in profiles if label in ("all", p)]
        for baseline in modes[1:]:
            # Each seed is reused on every course and traffic profile. Keep
            # those outcomes together in the bootstrap and sign-flip test.
            delta = np.array(
                [
                    [
                        verdicts[c, p, s, modes[0]] - verdicts[c, p, s, baseline]
                        for s in sorted(schedules)
                    ]
                    for c, p in cells
                ]
            )
            comparisons.append(
                dict(
                    traffic=label,
                    reference=modes[0],
                    baseline=baseline,
                    seeds=len(schedules),
                    **paired(delta, blocks=[list(range(len(cells)))]),
                )
            )
    export(directory / "all_runs.csv", combined)
    export(directory / "summary.csv", summary)
    export(directory / "paired.csv", comparisons)
    export(directory / "courses.csv", list(geometry.values()))
    export(directory / "audit.csv", audits)
    return len(combined)


if __name__ == "__main__":
    import argparse
    import sys

    from _bootstrap import load_plugin

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    from avlite_coordination_demo.scenarios.recovery_carla import COURSES
    from avlite_coordination_demo.scenarios.recovery_traffic import PROFILES

    names = [name for name in COURSES if name != "legacy"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--courses", nargs="+", choices=names, default=names)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    args = parser.parse_args()
    print(compare(args.directory, args.courses, args.profiles), "audited runs")
