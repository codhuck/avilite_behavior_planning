"""Fit on fixed development drives and score unseen fork configurations once per action."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import importlib
    from dataclasses import asdict
    from pathlib import Path
    from statistics import mean

    from audit_traffic_fork import evaluate, read, save, sha, suite
    from check_fork_outcomes import cases
    from check_traffic_fork import plugin
    from shapely.geometry import Point

    api = importlib.import_module(plugin.__name__ + ".planning.fork_outcomes")
    scene = importlib.import_module(plugin.__name__ + ".scenarios.fork_outcomes")

    def sustained_stop(rows):
        if rows[-1]["state"] != "COMPLETE":
            return None
        stop = None
        for row in reversed(rows):
            if abs(row["speed"]) > 0.02:
                break
            stop = row["time"]
        if stop is None:
            raise ValueError("Completion without a stopped vehicle")
        return stop

    def clearance(rows, side, now):
        for row in rows:
            if row["time"] >= now and any(
                t["lane"] * side > 0 and t["age"] == 0 and t["position"] >= 22
                for t in row["tracks"]
            ):
                return row["time"] - now
        return None

    def record(root, case, model):
        audit = evaluate(root, case)
        source = root / case.name / "drive.json"
        rows = read(source)["telemetry"]
        sim = suite.ForkTrial(case)
        observer = scene.ForkObserver(model)
        road = case.strategy
        base = dict(name=case.name, split=case.split, road=road)
        result = dict(
            **base,
            digest=sha(source),
            finish=audit["finish"],
            safe=audit["safe"],
            success=audit["success"],
            actual_road=audit["road"],
            status="no_request",
        )
        # Only this causal pass can see the model. Extract labels afterwards.
        events = [(r, event) for r in rows if (event := observer.observe(sim, r))]
        stop_time = sustained_stop(rows)
        complete = rows[-1]["time"] if stop_time is not None else None
        sample = None
        gates = []
        for row, event in events:
            now = row["time"]
            if "actions" in event:
                options = scene.options(sim, row)
                result.update(now=now, deadline=case.deadline, actions=event["actions"])
                if road not in options:
                    result.update(status="unavailable")
                    continue
                option = options[road]
                release = clearance(rows, case.side, now) if road == "main" else None
                achieved = complete is not None and audit["road"] == road
                finish = complete - now if achieved else None
                sample = api.Observation(
                    road,
                    option.moving,
                    finish - option.nominal if achieved else None,
                    release - (option.clearance or 0.0) if release is not None else None,
                    audit["safe"],
                )
                result.update(
                    status="scored",
                    moving=option.moving,
                    actual_s=finish,
                    clearance_s=release,
                    original_s=option.nominal if option.moving or road == "branch" else None,
                    action_success=achieved and audit["success"],
                )
            for gate in event.get("terminal", []):
                point = Point(row["x"], row["y"])
                line = sim.branch_line if row["branch"] else sim.line
                profile = sim.profile if row["branch"] else suite.TravelProfile(sim.nominal)
                gates.append(
                    dict(
                        **base,
                        **gate,
                        now=now,
                        actual_rest=None if complete is None else max(0.0, stop_time - now),
                        actual_complete=None if complete is None else complete - now,
                        original_s=profile.duration(line.project(point)),
                    )
                )
        return result, sample, gates

    def fit(root, training, out):
        observations, stops, records = [], [], []
        empty = api.ForkOutcomes([], [])
        for case in training:
            if case.split != "development" or case.strategy not in ("main", "branch"):
                raise ValueError("Unexpected training split")
            result, sample, gates = record(root, case, empty)
            records.append(result)
            if sample is None:
                continue
            observations.append(sample)
            for g in gates:
                if g["actual_complete"] is not None and result["actual_road"] == case.strategy:
                    stops.append(
                        api.StopSample(
                            g["landmark"],
                            g["distance"],
                            g["speed"],
                            g["actual_rest"],
                            g["actual_complete"],
                        )
                    )
        save(out / "training.json", records)
        save(
            out / "model.json",
            dict(observations=list(map(asdict, observations)), stops=list(map(asdict, stops))),
        )
        saved = read(out / "model.json")
        return api.ForkOutcomes(
            [api.Observation(**x) for x in saved["observations"]],
            [api.StopSample(**x) for x in saved["stops"]],
        )

    def errors(pairs):
        points = [
            (actual, forecast)
            for actual, forecast in pairs
            if actual is not None and forecast is not None
        ]
        if not points:
            return dict(n=0)
        return dict(
            n=len(points),
            mae=mean(abs(a - b["median"]) for a, b in points),
            coverage=mean(b["p10"] - 1e-6 <= a <= b["p90"] + 1e-6 for a, b in points),
            width=mean(b["p90"] - b["p10"] for _, b in points),
        )

    def summary(rows, gates):
        valid = [r for r in rows if r["status"] == "scored" and r["actions"][r["road"]]]

        def pred(r):
            return r["actions"][r["road"]]

        matched = [
            r
            for r in valid
            if r["actual_s"] is not None
            and r["original_s"] is not None
            and pred(r)["finish_s"] is not None
        ]
        terminal = {}
        for gate in api.LANDMARKS:
            subset = [
                g
                for g in gates
                if g["landmark"] == gate and g["forecast"] and g["actual_complete"] is not None
            ]
            if subset:
                terminal[str(gate)] = dict(
                    rest=errors((g["actual_rest"], g["forecast"]["rest_s"]) for g in subset),
                    complete=errors(
                        (g["actual_complete"], g["forecast"]["complete_s"]) for g in subset
                    ),
                    original_complete_mae=mean(
                        abs(g["original_s"] - g["actual_complete"]) for g in subset
                    ),
                )
        return dict(
            drives=len(rows),
            scored=len(valid),
            no_request=sum(r["status"] == "no_request" for r in rows),
            unavailable=sum(r["status"] == "unavailable" for r in rows),
            finished=sum(r["finish"] for r in rows),
            within_limits=sum(r["safe"] for r in rows),
            action_success=sum(r["action_success"] for r in valid),
            eta=errors((r["actual_s"], pred(r)["finish_s"]) for r in valid),
            clearance=errors((r["clearance_s"], pred(r)["clearance_s"]) for r in valid),
            paired_eta=errors((r["actual_s"], pred(r)["finish_s"]) for r in matched),
            paired_original_mae=mean(abs(r["actual_s"] - r["original_s"]) for r in matched)
            if matched
            else None,
            success_brier=mean(
                (r["action_success"] - pred(r)["p_success_by_deadline"]) ** 2 for r in valid
            )
            if valid
            else None,
            terminal=terminal,
        )

    def run(archive, new, out):
        out.mkdir(parents=True, exist_ok=True)
        fixed = [c for c in suite.cases() if c.strategy in ("main", "branch")]
        training = [c for c in fixed if c.split == "development"]
        model = fit(archive, training, out)
        results = {}
        flat = []
        for split, root, batch in (
            ("stress", archive, [c for c in fixed if c.split == "stress"]),
            ("prospective", new, list(cases())),
        ):
            if root is None:
                continue
            rows, gates = [], []
            for c in batch:
                result, _, points = record(root, c, model)
                rows.append(result)
                gates.extend(points)
                pred = result.get("actions", {}).get(c.strategy) or {}
                flat.append(
                    {
                        **{
                            k: result.get(k)
                            for k in (
                                "name",
                                "split",
                                "road",
                                "actual_road",
                                "status",
                                "deadline",
                                "now",
                                "original_s",
                                "actual_s",
                                "clearance_s",
                                "action_success",
                                "finish",
                                "safe",
                            )
                        },
                        **{
                            k: pred.get(k)
                            for k in ("support", "p_finish", "p_success_by_deadline", "p_clear")
                        },
                        **{
                            key + "_" + q: (pred.get(key) or {}).get(q)
                            for key in ("finish_s", "clearance_s")
                            for q in ("p10", "median", "p90")
                        },
                    }
                )
            save(out / (split + ".json"), dict(trials=rows, terminal=gates))
            results[split] = summary(rows, gates)
            save(out / "metrics.json", results)
            with (out / "forecasts.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat[0]))
                writer.writeheader()
                writer.writerows(flat)
            print(split, results[split]["eta"], flush=True)

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--archive", type=Path, required=True)
        parser.add_argument("--new", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        run(args.archive, args.new, args.output)
