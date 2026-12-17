"""Fit from paired AVLite drives, then replay archived configurations outside the fit."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import importlib
    from dataclasses import asdict
    from pathlib import Path
    from statistics import mean

    from check_fork_outcomes import cases
    from check_traffic_fork import plugin, read, save, sha, suite
    from shapely.geometry import Point

    api = importlib.import_module(plugin.__name__ + ".planning.fork_selector")

    def request(sim, row):
        point = Point(row["x"], row["y"])
        return (
            row["tracks"],
            sim.spec.side,
            row["streak"],
            row["matches"],
            row["time"],
            sim.line.length - sim.line.project(point),
            sim.profile.duration(sim.branch_line.project(point)),
            sim.spec.deadline,
        )

    def pairs(root, records, specs):
        table = {r["name"]: r for r in records}
        expected = {c.name: c for c in specs}
        if len(table) != len(records) or set(table) != set(expected):
            raise ValueError("Incomplete or duplicate set")
        for key in sorted(k[:-5] for k in table if k.endswith("-main")):
            main, branch = [table[key + "-" + road] for road in ("main", "branch")]
            requests = []
            configs = []
            for road, r in zip(("main", "branch"), (main, branch)):
                file = root / r["name"] / "drive.json"
                if sha(file) != r["digest"] or r["road"] != road:
                    raise ValueError("Changed recording or label")
                drive = read(file)
                c = expected[r["name"]]
                if drive["case"] != asdict(c) or r["split"] != c.split or c.strategy != road:
                    raise ValueError("Wrong episode")
                configs.append(
                    {k: v for k, v in asdict(c).items() if k not in ("name", "strategy")}
                )
                first = next((t for t in drive["telemetry"] if t["proposal"]), None)
                requests.append(first)
                if first and first["time"] != r["now"]:
                    raise ValueError("Wrong request time")
                last = drive["telemetry"][-1]
                if r["status"] == "scored":
                    observed = (
                        last["time"] - r["now"]
                        if last["state"] == "COMPLETE" and r["actual_road"] == road
                        else None
                    )
                    if observed != r["actual_s"]:
                        raise ValueError("Wrong outcome")
            if configs[0] != configs[1]:
                raise ValueError("Unmatched configurations")
            reason = next((r["status"] for r in (main, branch) if r["status"] != "scored"), None)
            if reason:
                yield key, reason, None
                continue
            if abs(main["now"] - branch["now"]) > 0.05 + 1e-6:
                raise ValueError("Requests apart by more than one frame")
            spec = expected[main["name"]]
            # Exactly one common input for all methods. Never condition on
            # the later observation after waiting for the branch to build.
            args = request(suite.ForkTrial(spec), requests[0])
            scene = api.view(*args)
            if scene is None:
                yield key, "entry_veto", None
                continue

            def cost(r):
                return r["actual_s"] if r["safe"] and r["actual_s"] is not None else 45 - r["now"]

            yield (
                key,
                None,
                (api.Pair(scene, cost(main), cost(branch), spec.preparation), args, main, branch),
            )

    def waits(timing):
        with timing.open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["mode"] == "requested" and r["state"] == "consumed"
            ]
        if len({r["name"] for r in rows}) != len(rows):
            raise ValueError("Duplicate timings")
        for r in rows:
            value = float(r["selection_delay_s"])
            if (
                abs(value - int(r["deferred_ticks"]) * 0.05) > 1e-6
                or abs(value - (float(r["pick_s"]) - float(r["request_s"]))) > 1e-6
            ):
                raise ValueError("Mismatch between clocks")
            yield value

    def build(archive, validation, new, timing, out):
        out.mkdir(exist_ok=True, parents=True)
        fixed = [c for c in suite.cases() if c.strategy in ("main", "branch")]
        train = []
        excluded = {}
        for split, records in (
            ("development", read(validation / "training.json")),
            ("stress", read(validation / "stress.json")["trials"]),
        ):
            for k, why, item in pairs(archive, records, [c for c in fixed if c.split == split]):
                if why:
                    excluded[k] = why
                else:
                    train.append(dict(name=k, split=split, pair=asdict(item[0])))
        delays = list(waits(timing))
        save(
            out / "fit.json",
            dict(
                excluded=excluded, examples=train, measured_waits_s=delays, timing_sha=sha(timing)
            ),
        )
        examples = [
            api.Pair(**{**v["pair"], "scene": api.ForkView(**v["pair"]["scene"])}) for v in train
        ]
        model = api.ForkSelector.fit(examples, delays)
        path = out / "selector.json"
        if path.exists() and read(path) != {
            **asdict(model),
            "main_weights": list(model.main_weights),
        }:
            raise ValueError("Use a new output directory for a different fit")
        save(path, asdict(model))
        test = read(validation / "prospective.json")["trials"]
        comparisons = []
        skipped = {}
        for name, why, item in pairs(new, test, cases()):
            if why:
                skipped[name] = why
                continue
            pair, args, m, b = item
            tracks, side, streak, matches, t, dist, branch, deadline = args
            rule = suite.choose_road(
                tracks,
                side,
                streak >= 6,
                matches >= 6,
                t,
                dist,
                branch + pair.preparation_s,
                deadline,
            )
            full = model.rank(pair.scene, wait_s=pair.preparation_s)
            instant = model.rank(pair.scene, wait_s=0)
            methods = dict(
                rules=rule.road,
                learned=full.road,
                ignore_wait=instant.road,
                always_main="main",
                always_branch="branch",
            )
            scored = {}
            for label, road in methods.items():
                r = m if road == "main" else b
                value = pair.main_s if road == "main" else pair.branch_s
                scored[label] = dict(
                    road=road,
                    success=r["action_success"],
                    cost=value,
                    regret=value - min(pair.main_s, pair.branch_s),
                )
            comparisons.append(
                dict(name=name, pair=asdict(pair), prediction=asdict(full), scores=scored)
            )
        summary = {}
        for method in comparisons[0]["scores"]:
            scores = [v["scores"][method] for v in comparisons]
            summary[method] = dict(
                n=len(scores),
                on_time=sum(s["success"] for s in scores),
                cost=mean(s["cost"] for s in scores),
                regret=mean(s["regret"] for s in scores),
            )
        save(
            out / "archive.json",
            dict(summary=summary, excluded=skipped, comparisons=comparisons, model_sha=sha(path)),
        )
        print(len(train), excluded, model, summary)

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ("archive", "validation", "new", "timing", "out"):
            parser.add_argument("--" + flag, type=Path, required=True)
        build(**vars(parser.parse_args()))
