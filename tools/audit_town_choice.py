"""Recompute scores and selection decisions from the Town10 paired traces."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import hashlib
    import json
    from dataclasses import asdict
    from pathlib import Path

    import check_town_choice as drive

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def audit(
        output,
        model_path,
        *,
        merge_suite=False,
        modes=("early", "request"),
        cases=None,
        policies=None,
    ):
        catalog = drive.MERGE_CASES if merge_suite else drive.CASES
        cases = cases or list(catalog)
        policies = policies or (drive.MERGE_POLICIES if merge_suite else ("rules", "model"))
        require(
            set(cases) <= set(catalog) and set(policies) <= {*drive.MERGE_POLICIES, "probe"},
            "unknown run",
        )
        require(
            all(len(set(items)) == len(items) for items in (cases, modes, policies)),
            "duplicate run",
        )
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        model = drive.api.ForkSelector(**json.loads(model_path.read_text()))
        results = []
        for case in cases:
            goal = catalog[case][0] if merge_suite else drive.scenario.GOAL
            travel = drive.scenario.TravelProfile(drive.scenario.survey(goal)).duration(0)
            for mode in modes:
                for policy in policies:
                    key = f"{case}-{mode}-{policy}"
                    report = json.loads((output / (key + ".json")).read_text())
                    with gzip.open(output / (key + ".jsonl.gz"), "rt") as f:
                        rows = list(map(json.loads, f))
                    require(
                        report["case"] == case
                        and report.get("goal", drive.scenario.GOAL) == goal
                        and report["policy"] == policy
                        and report["prepare"] == mode
                        and report["sha256"] == digest
                        and report["town"].endswith("/Town10HD_Opt")
                        and report["version"] == "0.9.16",
                        key,
                    )
                    horizon = report.get("horizon", 50)
                    limit = drive.scenario.REQUEST + round(horizon / drive.suite.DT)
                    require(horizon in (50, 65) and len(rows) <= limit, key + " recording limit")
                    require(
                        len(rows) == limit or rows[-1]["dwell"] >= 10 or report["hits"],
                        key + " incomplete trace",
                    )
                    score = drive.evaluate(rows, report["hits"])
                    require(all(report[k] == v for k, v in score.items()), key + " score")
                    dwell = 0
                    for i, row in enumerate(rows):
                        station, lateral, _, speed = row["pose"]
                        stopped = (
                            abs(station - goal) < 1
                            and abs(lateral) < 0.5
                            and speed < 0.05
                            and row["reason"] == "goal"
                        )
                        dwell = dwell + 1 if stopped else 0
                        require(row["dwell"] == dwell, key + " dwell")
                        require(row["frame"] == rows[0]["frame"] + i, key + " frame")
                        for name, x, y, _, _ in drive.actors(case, i * drive.suite.DT):
                            u, v = row["positions"][name]
                            require(
                                abs(u - x) < 0.02 and abs(v - y) < 0.02, key + " script " + name
                            )
                    ranking_changes = 0
                    events = report["decisions"]
                    require(events and events[-1]["requested"] == score["road"], key + " road")
                    initial = None
                    for index, event in enumerate(events):
                        i = event["tick"] - 1
                        s = rows[i]["pose"][0]
                        now = (event["tick"] - drive.scenario.REQUEST) * drive.suite.DT
                        args = (now, goal - s, travel, drive.scenario.DEADLINE)
                        ready = event["state"] in ("pending", "ready")
                        rule = drive.api.choose_road(
                            event["tracks"], 1, event["clear"] >= 6, ready, *args
                        )
                        scene = drive.api.view(
                            event["tracks"], 1, event["clear"], 6 if ready else 0, *args
                        )
                        ranking = model.select(scene, event["state"])
                        require(
                            asdict(rule) == event["rule"]
                            and (asdict(scene) if scene else None) == event["scene"]
                            and (asdict(ranking) if ranking else None) == event["model"],
                            key + " decision",
                        )
                        if ranking:
                            free = model.rank(scene, wait_s=0).road
                            require(free == event["no_wait"], key + " ablation")
                            ranking_changes += free != ranking.road
                        expected = ranking.road if policy == "model" and ranking else rule.road
                        forecast = None
                        if ranking and (merge_suite or policy == "merge"):
                            forecast = drive.scenario.forecast_return(
                                event["tracks"][0], ranking, goal, s, scene.budget
                            )
                            if index == 0:
                                initial = forecast
                            if policy == "merge":
                                expected = forecast.road
                        if policy == "merge":
                            require(
                                event.get("forecast") == (asdict(forecast) if forecast else None),
                                key + " forecast",
                            )
                        if ranking and policy == "probe":
                            expected = "branch"
                        require(expected == event["requested"], key + " policy")
                    require(
                        score["road"] != "branch" or events[-1]["state"] == "ready",
                        key + " readiness",
                    )
                    timing = report["timing"]
                    require(timing["worker"] != timing["owner"], key + " worker")
                    require(
                        sum(e["requested"] == "branch" and e["state"] == "pending" for e in events)
                        * drive.suite.DT
                        == report["wait_s"],
                        key + " wait",
                    )
                    extra = {}
                    if merge_suite:
                        first = events[0]
                        require(
                            first["tick"] == drive.scenario.REQUEST and initial is not None,
                            key + " missing observation",
                        )
                        require(rows[first["tick"] - 1]["pose"][3] < 0.05, key + " moving request")
                        extra = dict(
                            horizon=horizon,
                            gate=goal - 26,
                            speed=catalog[case][1],
                            measured_speed=first["tracks"][0]["speed"],
                            base_s=first["model"]["branch_s"],
                            free_s=initial.free_branch_s,
                            predicted_s=initial.branch_s,
                            projected_conflict=initial.conflict,
                            delay_s=initial.delay_s,
                            predicted_arrival=initial.arrival_s,
                            first_choice=initial.road,
                        )
                    results.append(
                        dict(
                            case=case,
                            prepare=mode,
                            policy=policy,
                            road=score["road"],
                            elapsed=score["elapsed"],
                            passed=not score["errors"],
                            errors=" ".join(score["errors"]),
                            wait_s=report["wait_s"],
                            worker_ms=round(
                                (timing["finished_ns"] - timing["started_ns"]) / 1e6, 3
                            ),
                            decisions=len(events),
                            eligible=sum(e["model"] is not None for e in events),
                            wait_changed=ranking_changes,
                            peak=round(score["peak"], 4),
                            gap=round(score["gap"], 4),
                            margin=round(score["margin"], 4),
                            yield_s=score["yielded"],
                            merge_s=score["merge_wait"],
                            frames=score["frames"],
                            **extra,
                        )
                    )
        with (output / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(
            len(results),
            "runs",
            sum(r["frames"] for r in results),
            "frames",
            sum(r["decisions"] for r in results),
            "decisions",
        )

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--merge-suite", action="store_true")
        parser.add_argument(
            "--prepare", nargs="+", choices=["early", "request"], default=["early", "request"]
        )
        parser.add_argument("--cases", nargs="+")
        parser.add_argument("--policies", nargs="+", choices=(*drive.MERGE_POLICIES, "probe"))
        args = parser.parse_args()
        audit(
            args.output,
            args.model,
            merge_suite=args.merge_suite,
            modes=args.prepare,
            cases=args.cases,
            policies=args.policies,
        )
