"""Compare the nominal, constant-bias and calibrated clocks on one vehicle trace."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
from _bootstrap import load_plugin
from analyze_courses import export
from fit_return_timing import observed_return, proposal
from study_pass_feasibility import BASE, KINDS, MODEL, NEW, PROFILES, measure, run, sha

FIRST = {"town04-22": 901000, "town04-23": 902000, "town04-45": 903000}
TIMING = MODEL.with_name("return_timing.json")


def schedule(course):
    for i in range(36):
        yield dict(
            seed=FIRST[course] + i,
            kind=KINDS[i % len(KINDS)],
            profile=PROFILES[(i // len(KINDS)) % 2],
            layout="standard",
        )


def sources():
    paths = [
        MODEL,
        TIMING,
        Path(__file__).resolve(),
        BASE / "planning/behavior_policy.py",
        BASE / "planning/return_timing.py",
    ]
    paths.extend(
        BASE / "tools" / f
        for f in (
            "study_pass_feasibility.py",
            "study_consequences.py",
            "study_crossing_changes.py",
            "fit_return_timing.py",
        )
    )
    for sub in ("planning", "scenarios"):
        paths.extend((BASE / sub).glob("recovery_*.py"))
    return {str(p.relative_to(BASE)): sha(p) for p in paths}


def record(folder, course, port, estimator):
    from avlite_coordination_demo.scenarios import recovery_carla as sim

    weights = np.array(json.loads(MODEL.read_text())["weights"])
    sim.COURSES.update(NEW)
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sim.build(port, course, feedback=True)) as road:
        protocol = dict(sources=sources(), course=road.metadata, cases=list(schedule(course)))
        path = folder / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Experiment changed")
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True))
        for i, case in enumerate(schedule(course), 1):
            dest = folder / f"{case['seed']}.json"
            if not dest.exists():
                raw = run(road, case, "observe", weights, return_estimator=estimator)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw, allow_nan=False))
                tmp.replace(dest)
            if i % 6 == 0:
                print(course, i, flush=True)


def score(raw, estimator, bias, *, live):
    from avlite_coordination_demo.scenarios.recovery_study import Trial

    trial = Trial.generate("mixed", raw["result"]["seed"])
    first = proposal(raw, trial)
    if first is None:
        return {"status": "missing"}
    scene, plan, forecast = first
    timing = estimator.estimate(scene, plan, forecast)
    if live:
        q = next(q for q in raw["trace"] if q["action"] == "pass")
        if q.get("return_timing") != (asdict(timing) if timing else None):
            raise ValueError("Online and replay estimates differ")
    if timing is None:
        return {"status": forecast.reason}
    actual = observed_return(raw, trial, scene.stamp)
    if actual is None:
        return {"status": "censored"}
    result = dict(
        status="measured",
        start=scene.stamp,
        actual=actual,
        lower=timing.lower_s,
        upper=timing.upper_s,
        covered=timing.lower_s <= actual <= timing.upper_s,
    )
    for key, predicted in (
        ("nominal", forecast.return_s),
        ("constant", forecast.return_s + bias),
        ("calibrated", timing.eta_s),
    ):
        result[key] = predicted
        result[key + "_error"] = actual - predicted
    return result


def audit(folder, course, estimator, bias):
    protocol = json.loads((folder / "protocol.json").read_text())
    if (
        protocol["sources"] != sources()
        or protocol["cases"] != list(schedule(course))
        or protocol["course"]["course"] != course
    ):
        raise ValueError("Wrong experiment")
    for case in schedule(course):
        raw = json.loads((folder / f"{case['seed']}.json").read_text())
        if (
            raw["case"] != case
            or raw["mode"] != "observe"
            or not raw["participants"]
            or raw["result"]["seed"] != case["seed"]
        ):
            raise ValueError("Wrong record")
        check = measure(raw)
        row = score(raw, estimator, bias, live=True)
        if (
            row["status"] == "measured"
            and abs(row["actual"] + row["start"] - check["returned"]) > 1e-8
        ):
            raise ValueError("Scoring labels disagree")
        yield dict(
            course=course,
            **case,
            **row,
            interval=check["interval"],
            reason=check["reason"],
            sensor=check["sensor"],
            gap=check["gap"],
            background_gap=check["background_gap"],
        )


def summary(name, rows):
    timed = [r for r in rows if r["status"] == "measured"]
    if not timed:
        raise ValueError("No measurable returns")
    for key in ("nominal", "constant", "calibrated"):
        e = np.array([r[key + "_error"] for r in timed])
        yield dict(
            group=name,
            estimate=key,
            total=len(rows),
            n=len(timed),
            censored=sum(r["status"] == "censored" for r in rows),
            median=float(np.median(abs(e))),
            mean=float(np.mean(abs(e))),
            p90=float(np.quantile(abs(e), 0.9)),
            early_2s=int(sum(e > 2)),
            covered=sum(r["covered"] for r in timed) if key == "calibrated" else None,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=2494)
    parser.add_argument("--run", action="store_true", help="Run on a dedicated Town04_Opt server")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    load_plugin()
    from avlite_coordination_demo.planning.return_timing import ReturnEstimator

    estimator = ReturnEstimator.load(TIMING)
    bias = json.loads(TIMING.read_text())["constant_s"]
    rows = []
    groups = []
    for course in FIRST:
        folder = args.output / course
        if args.run:
            record(folder, course, args.port, estimator)
        subset = list(audit(folder, course, estimator, bias))
        groups.extend(summary(course, subset))
        rows.extend(subset)
    export(args.output / "runs.csv", rows)
    groups.extend(summary("fresh", rows))
    if args.archive:
        for name, pattern, count in (
            ("previous", "final/*/*-observe.json", 96),
            ("fixed", "fixed/*/[0-9]*.json", 72),
        ):
            old = []
            for path in sorted(args.archive.glob(pattern)):
                raw = json.loads(path.read_text())
                old.append(
                    dict(
                        file=str(path.relative_to(args.archive)),
                        **score(raw, estimator, bias, live=False),
                    )
                )
            if len(old) != count:
                raise ValueError("Incomplete historical comparison")
            export(args.output / f"{name}.csv", old)
            groups.extend(summary(name, old))
    export(args.output / "summary.csv", groups)
    for row in groups:
        print(row["group"], row["estimate"], row["n"], round(row["median"], 3))


if __name__ == "__main__":
    main()
