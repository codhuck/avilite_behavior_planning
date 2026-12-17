"""Paired arrival timing and lateral refinement tests for the two-lane simulator."""

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import load_plugin
from analyze_courses import export
from analyze_crossing_changes import compare, contrast, read_trials
from analyze_recovery import analyze

MODES = ("interactive", "guided_refresh")
COHORTS = {
    "final": ("town03-67", "town05-37"),
    "holdout": ("town04-45", "town05-38"),
}


def check_protocol(directory, course, mode):
    protocol = json.loads((directory / "protocol.json").read_text())
    road = json.loads((directory / "course.json").read_text())
    if (
        protocol["mode"] != mode
        or protocol["course"] != course
        or road["course"] != course
        or not {"pause", "reverse"} <= set(protocol.pop("kinds"))
    ):
        raise ValueError(f"Wrong course or conditions at {directory}")
    if (mode == "interactive") != (protocol["diffusion"] is None):
        raise ValueError(f"Unexpected diffusion configuration at {directory}")
    protocol.pop("mode")
    return dict(road=road, **protocol)


def expected_keys(protocol):
    return {
        (kind, profile, seed)
        for kind in ("pause", "reverse")
        for profile in ("following", "responsive")
        for seed in range(protocol["first"], protocol["first"] + protocol["count"])
    }


def timing_band(row):
    """Separate missed deadlines without treating target speed as a hard limit."""
    if row["success"]:
        return "on_time"
    if row["reason"] not in ("late", "timeout"):
        return row["reason"]
    from avlite_coordination_demo.planning.recovery_choice import ENTRY_INTERVAL
    from avlite_coordination_demo.scenarios.recovery_study import HORIZON

    if row["clear"] + ENTRY_INTERVAL >= HORIZON:
        return "closed_at_deadline"
    if row["cruise_estimate"] > HORIZON:
        return "late_at_cruise"
    return "late_in_execution"


def annotated_trials(folder):
    rows = read_trials(folder)
    for row in rows.values():
        row["timing_band"] = timing_band(row)
    return rows


def paired_replication(directory, course):
    """Compare two revisions without diffusion on the same traffic seeds."""
    reference = None
    arms = {}
    for name in ("old", "current"):
        folder = directory / name / f"{course}-interactive"
        protocol = check_protocol(folder, course, "interactive")
        protocol["sources"].pop("planning/recovery_choice.py")
        if reference is not None and reference != protocol:
            raise ValueError("Unmatched replication protocol")
        reference = protocol
        trials = annotated_trials(folder)
        if not trials or set(trials) != expected_keys(protocol):
            raise ValueError("Incomplete replication")
        arms[name] = trials
    rows = []
    for key, trial in arms["current"].items():
        old = arms["old"][key]
        if old["initial"] != trial["initial"]:
            raise ValueError(f"Different initial states at {key}")
        kind, profile, seed = key
        row = dict(course=course, kind=kind, profile=profile, seed=seed)
        for prefix, data in (("before", old), ("current", trial)):
            row.update({f"{prefix}_{k}": v for k, v in data.items() if k != "initial"})
        rows.append(row)
    export(directory / "pairs.csv", rows)
    export(directory / "effects.csv", [contrast(rows, "before", "current")])


def interruption_pairs(directory, baseline, cohort):
    """Cross-check four arms per seed. Both versions must use the same test harness."""
    rows = []
    for course in COHORTS[cohort]:
        reference = None
        models = set()
        versions = {}
        arms = {}
        for name, root in (("old", baseline / cohort), ("new", directory)):
            for mode in MODES:
                folder = root / f"{course}-{mode}"
                protocol = check_protocol(folder, course, mode)
                diffusion = protocol.pop("diffusion")
                if diffusion:
                    models.add(json.dumps(diffusion, sort_keys=True))
                version = protocol["sources"].pop("planning/recovery_choice.py")
                if version != versions.setdefault(name, version):
                    raise ValueError("Planner changed between arms")
                if reference and reference != protocol:
                    raise ValueError(f"Unmatched protocol at {folder}")
                reference = protocol
                arms[name, mode] = {
                    k: v for k, v in annotated_trials(folder).items() if k[0] != "normal"
                }
        if len(models) != 1:
            raise ValueError("Different diffusion weights or sampler")
        expected = expected_keys(reference)
        if not expected or any(set(a) != expected for a in arms.values()):
            raise ValueError(f"Incomplete trial matrix on {course}")
        first = arms["old", "interactive"]
        for r in compare(first, arms["new", "interactive"], arms["new", "guided_refresh"]):
            key = r["kind"], r["profile"], r["seed"]
            old_model = arms["old", "guided_refresh"][key]
            if old_model["initial"] != first[key]["initial"]:
                raise ValueError("Different initial state in prior guided arm")
            r.update({f"old_guided_{k}": v for k, v in old_model.items() if k != "initial"})
            rows.append(dict(course=course, cohort=cohort, **r))
    return rows


def crossing_study(directory, baseline):
    rows, effects = [], []
    for cohort in COHORTS:
        matched = interruption_pairs(directory, baseline, cohort)
        rows.extend(matched)
        for kind in ("pause", "reverse", "both"):
            sample = [r for r in matched if kind == "both" or r["kind"] == kind]
            for a, b in (("before", "current"), ("old_guided", "guided"), ("current", "guided")):
                effects.append(dict(cohort=cohort, kind=kind, **contrast(sample, a, b)))
    export(directory / "arrivals.csv", rows)
    export(directory / "effects.csv", effects)


def lateral_sample(record):
    """Use the common 400 ms observation rate, including unmodified passes."""
    r = record["result"]
    trace = record["trace"]
    events = record["refinements"]
    controls = sum(len(e["controls"]) for e in events)
    if controls != r["controls"] or len(events) != r["requests"]:
        raise ValueError("Inconsistent refinement counters")
    # Terminal pose is absent from the sampled trace. A successful finish
    # also confirms that the vehicle returned to its own lane.
    entry = next((q["t"] for q in trace if q["y"] < -3.0), None)
    back = None
    if entry is not None:
        back = next((q["t"] for q in trace if q["t"] > entry and abs(q["y"]) < 0.45), None)
        if back is None and r["success"]:
            back = r["time"]
    return dict(
        success=r["success"],
        reason=r["reason"],
        time=r["time"],
        gap=r["min_gap"],
        sensor=r["sensor"],
        entries=r["entries"],
        returns=r["returns"],
        observed_return=back,
        controls=controls,
        requests=len(events),
        late=sum(e["end"] in ("suffix_late", "prefix_late") for e in events),
        overrun=max(0.0, max(-3.5 - q["y"] for q in trace)),
    )


def lateral_study(directory):
    from avlite_coordination_demo.scenarios.recovery_study import ALL_FAMILIES, FAMILIES, Trial

    protocol = json.loads((directory / "protocol.json").read_text())
    if protocol["traffic"] != "script" or set(protocol["modes"]) != set(MODES):
        raise ValueError("Expected matched lateral comparisons with scripted traffic")
    analyze(directory)
    rows = []
    for family in protocol["families"]:
        start = protocol["first"] + 100 * min(ALL_FAMILIES.index(family), len(FAMILIES))
        for seed in range(start, start + protocol["count"]):
            trial = Trial.generate(family, seed)
            data = [
                json.loads((directory / f"{family}-{seed}-{mode}.json").read_text())
                for mode in MODES
            ]
            row = dict(family=family, seed=seed)
            for record, mode in zip(data, MODES, strict=True):
                result = record["result"]
                if result["mode"] != mode or result["traffic_sha"] != trial.digest():
                    raise ValueError("Unmatched traffic schedule or mode")
                initial = record["trace"][0]
                if any(initial[k] != data[0]["trace"][0][k] for k in ("x", "y", "v", "tracks")):
                    raise ValueError("Initial state differs")
                row.update({f"{mode}_{k}": v for k, v in lateral_sample(record).items()})
            rows.append(row)
    export(directory / "lateral.csv", rows)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    load_plugin()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--replication", metavar="COURSE", help="Compare old and current on one course."
    )
    group.add_argument(
        "--baseline",
        type=Path,
        help="Compare interrupted crossings against this archive. Omit for lateral tests.",
    )
    args = parser.parse_args()
    if args.replication:
        paired_replication(args.directory, args.replication)
    elif args.baseline:
        crossing_study(args.directory, args.baseline)
    else:
        lateral_study(args.directory)
