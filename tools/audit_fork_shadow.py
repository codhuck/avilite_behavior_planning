"""Replay the live forecasts and measure the widths and coverage of frozen time bands."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import json
    from dataclasses import asdict
    from pathlib import Path
    from statistics import mean

    from audit_fork_outcomes import record, summary
    from check_fork_shadow import ROOT, checks, load_model, read, save, scene, sha, suite

    def replay(root, c, model):
        sim = suite.ForkTrial(c)
        observer = scene.ForkObserver(model)
        count = 0
        for row in read(root / c.name / "drive.json")["telemetry"]:
            forecast = observer.observe(sim, row)
            if json.loads(json.dumps(forecast)) != row.get("forecast", {}):
                raise ValueError(f"Online/replay mismatch at {c.name} {row['time']}")
            if forecast:
                count += 1
        return count

    def bands(rows, key, actual):
        pairs = []
        for r in rows:
            if r.get(actual) is None:
                continue
            band = r["actions"][r["road"]][key]
            if band:
                pairs.append((band, r[actual]))
        if not pairs:
            return dict(n=0)
        return dict(
            n=len(pairs),
            covered=sum(lo - 1e-6 <= y <= hi + 1e-6 for (lo, hi), y in pairs),
            width=mean(hi - lo for (lo, hi), _ in pairs),
        )

    def run(root, validation):
        meta = read(root / "manifest.json")
        model = load_model(validation)
        if (
            meta["cases"] != [asdict(c) for c in checks()]
            or meta["radii"] != model.radii
            or any(sha(validation / k) != v for k, v in meta["inputs"].items())
            or any(sha(ROOT / k) != v for k, v in meta["files"].items())
        ):
            raise ValueError("Live protocol or model changed")
        rows, gates, events = [], [], 0
        for c in checks():
            events += replay(root, c, model)
            result, _, points = record(root, c, model)
            if result["finish"]:
                last = read(root / c.name / "drive.json")["telemetry"][-3:]
                if len(last) != 3 or any(abs(r["speed"]) > 0.02 for r in last):
                    raise ValueError(f"Unsettled completion in {c.name}")
                result["max_final_speed"] = max(abs(r["speed"]) for r in last)
            rows.append(result)
            gates.extend(points)
        metrics = summary(rows, gates)
        metrics.update(
            exact_events=events,
            finish_band=bands(rows, "finish_band", "actual_s"),
            clearance_band=bands(rows, "clearance_band", "clearance_s"),
        )
        save(root / "metrics.json", metrics)
        save(root / "results.json", dict(trials=rows, terminal=gates))
        with (root / "forecasts.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "drive",
                    "request",
                    "deadline",
                    "p_main",
                    "p_branch",
                    "eta",
                    "low",
                    "high",
                    "actual",
                    "success",
                )
            )
            for r in rows:
                options = r.get("actions", {})

                def prob(road):
                    return (options.get(road) or {}).get("p_success_by_deadline")

                pred = options.get(r["road"]) or {}
                writer.writerow(
                    (
                        r["name"],
                        r.get("now"),
                        r.get("deadline"),
                        prob("main"),
                        prob("branch"),
                        (pred.get("finish_s") or {}).get("median"),
                        *(pred.get("finish_band") or [None, None]),
                        r.get("actual_s"),
                        r.get("action_success"),
                    )
                )
        print(events, metrics["finish_band"], metrics["clearance_band"])

    if __name__ == "__main__":
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--validation", type=Path, required=True)
        p.add_argument("--live", type=Path, required=True)
        args = p.parse_args()
        run(args.live, args.validation)
