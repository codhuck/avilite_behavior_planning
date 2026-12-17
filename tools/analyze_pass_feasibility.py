"""Audit saved pass trials and compare first proposals before the policies diverge."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from _bootstrap import load_plugin
from analyze_courses import export
from study_pass_feasibility import BASE, MODES, measure, schedule, sha


def audit(folder, course):
    from avlite_coordination_demo.scenarios.recovery_study import GOAL, HORIZON

    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol["cases"] != list(schedule(course)) or protocol["modes"] != list(MODES):
        raise ValueError("Unexpected schedule")
    if any(sha(BASE / f) != digest for f, digest in protocol["sources"].items()):
        raise ValueError("Different experiment sources")
    for case in protocol["cases"]:
        for mode in MODES:
            path = folder / f"{case['seed']}-{case['layout']}-{mode}.json"
            raw = json.loads(path.read_text())
            if (
                raw["case"] != case
                or raw["mode"] != mode
                or (course != "basic" and not raw["participants"])
            ):
                raise ValueError(f"Wrong trial {path}")
            row = measure(raw)
            x, y, _, vy = raw["terminal"]
            if row["reason"] in ("late", "complete"):
                if not (
                    x >= GOAL
                    and abs(y) < 0.45
                    and abs(vy) < 0.6
                    and (row["time"] <= HORIZON) == (row["reason"] == "complete")
                ):
                    raise ValueError(f"Inconsistent arrival {path}")
            elif row["reason"] == "timeout" and row["time"] != 30:
                raise ValueError(f"Inconsistent timeout {path}")
            actions = [q["action"] for q in raw["trace"]]
            if mode == "observe":
                reference = actions
            yield dict(course=course, **row, changes_action=actions != reference)


def report(root, courses):
    rows = [row for c in courses for row in audit(root / c, c)]
    export(root / "runs.csv", rows)
    summary = []
    for mode in MODES:
        for layout in ("all", "standard", "near"):
            group = [r for r in rows if r["mode"] == mode and layout in ("all", r["layout"])]
            counts = Counter(r["reason"] for r in group)
            summary.append(
                dict(
                    mode=mode,
                    layout=layout,
                    n=len(group),
                    on_time=counts["complete"],
                    late=counts["late"],
                    timeout=counts["timeout"],
                    other=len(group) - sum(counts[k] for k in ("complete", "late", "timeout")),
                    sensor_hits=sum(r["sensor"] for r in group),
                    min_gap=min(r["gap"] for r in group),
                    min_background_gap=min(r["background_gap"] for r in group),
                    entries=sum(r["interval"] is not None for r in group),
                    min_interval=min(
                        (r["interval"] for r in group if r["interval"] is not None), default=None
                    ),
                    held=sum(r["deferred"] > 0 for r in group),
                    staged=sum(r["staged"] > 0 for r in group),
                    changes_action=sum(r["changes_action"] for r in group),
                    protected=sum(r["protected"] for r in group),
                    median_capped_time=median(r["time"] for r in group),
                )
            )
    export(root / "summary.csv", summary)
    # Classify actual returns only in the arm that never changes the admission.
    predictions = []
    pairs = []
    for start in range(0, len(rows), len(MODES)):
        ref, *variants = rows[start : start + len(MODES)]
        pair = {k: ref[k] for k in ("course", "seed", "kind", "profile", "layout")}
        for row in [ref, *variants]:
            for k in ("reason", "time", "deferred", "protected", "interval", "forecast"):
                pair[row["mode"] + "_" + k] = row[k]
        pairs.append(pair)
        if ref["forecast"] is None:
            continue
        positive = ref["forecast"] == "feasible"
        error = None
        if positive and ref["returned"] is not None:
            error = ref["returned"] - ref["proposed"] - ref["eta"]
        predictions.append(
            dict(
                **ref,
                error_s=error,
                outcome=("T" if positive == ref["protected"] else "F") + ("P" if positive else "N"),
            )
        )
    export(root / "pairs.csv", pairs)
    if predictions:
        export(root / "forecast.csv", predictions)
    print("Observed first proposals", len(predictions), Counter(r["outcome"] for r in predictions))
    for layout in ("standard", "near"):
        print(layout, Counter(r["outcome"] for r in predictions if r["layout"] == layout))
    errors = [abs(r["error_s"]) for r in predictions if r["error_s"] is not None]
    print(
        "Matched ETA count",
        len(errors),
        "median absolute error",
        median(errors) if errors else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("courses", nargs="+")
    args = parser.parse_args()
    load_plugin()
    report(args.root, args.courses)
