"""Verify the city matrix against frame logs. No CARLA import or server needed."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import hashlib
    import itertools
    import json
    import math
    from pathlib import Path

    import numpy as np
    from check_city_stress import suite, summarize

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def first(rows, fn):
        return next((r["i"] for r in rows if fn(r)), None)

    def audit_forecast(rows):
        """Verify the decision log independently of track fitting."""
        phase = "approach"
        vetoes = interrupted = warnings = releases = 0
        paused = False
        clear = 0
        last = None
        for i, row in enumerate(rows):
            check(
                row["tracks"] >= 0 and row["candidate"] in {"approach", "bypass", "rejoin"},
                "forecast metadata",
            )
            risk = row.get("risk")
            check(("ttc" in row) == (risk is not None), "incomplete risk record")
            if risk is not None:
                warnings += 1
                check(0 <= row["ttc"] < 5 and row["tracks"] > 0, "forecast horizon")
                check(all(math.isfinite(v) for v in risk.values()), "invalid track")
                check(0 <= row["seen"] * suite.DT - risk["stamp"] <= 0.350001, "stale track")
            if last is None or row["seen"] != last + 1:
                clear = 0
            last = row["seen"]
            if row["reason"] == "predicted_conflict":
                check(risk is not None and row["action"] == "yield", "conflict response")
                vetoes += 1
                interrupted += int(phase in ("bypass", "rejoin"))
                paused = True
                clear = 0
            elif row["reason"] == "confirm_clearance":
                clear += 1
                check(
                    paused and risk is None and clear < 5 and row["action"] == "wait",
                    "invalid clearance",
                )
            else:
                check(row["reason"] == row["proposal"], "unexplained override")
                if row["action"] in ("wait", "yield"):
                    clear = 0
                elif paused:
                    check(clear >= 4 and risk is None, "premature release")
                    paused = False
                    releases += 1
            if row["action"] in ("wait", "yield"):
                check(
                    row["phase"] == phase and row["throttle"] == 0 and row["brake"] > 0,
                    "vetoed path or pedals",
                )
                if "stop_brake" in row:
                    speed = row["pose"][3]
                    gradual = (
                        row["reason"] == "right_of_way"
                        and row["seen"] >= 0
                        and not paused
                        and speed > 1
                        and row["gap"] is not None
                        and row["gap"] > 6 + 0.85 * speed + speed**2 / 8
                    )
                    demand = 0.38 if gradual else 0.75
                    check(
                        row["stop_brake"] == demand
                        and math.isclose(row["brake"], demand, abs_tol=1e-6),
                        "incorrect stop command",
                    )
            else:
                check(row["phase"] == row["candidate"], "uncommitted candidate")
                if row["reason"] == "resume_after_interruption":
                    if row["gap"] is not None:
                        track = row.get("moving_exit")
                        recent = rows[max(i - 5, 0) : i + 1]
                        check(
                            track is not None
                            and len(recent) == 6
                            and all(
                                x["seen"] == row["seen"] - 5 + j
                                and x["phase"] == ("rejoin" if j == 5 else "bypass")
                                and abs(x["pose"][1] - suite.WIDTH) < 0.45
                                and x["pose"][3] > 0.1
                                and x["gap"] is not None
                                and x["gap"] >= max(24, suite.horizon(x["pose"][3]))
                                for j, x in enumerate(recent)
                            ),
                            "missing moving lead evidence",
                        )
                        faces = [x["pose"][0] + x["gap"] for x in recent]
                        check(
                            row["exit_faces"] == faces
                            and all(0.08 < dx < 1.25 for dx in np.diff(faces))
                            and track["stamp"] == row["seen"] * suite.DT
                            and abs(track["x"] - track["half_x"] - faces[-1]) < 0.65
                            and abs(track["y"] - suite.WIDTH) < 1.0
                            and track["vx"] >= max(2, row["pose"][3])
                            and abs(track["vy"]) <= 1.0,
                            "invalid moving lead evidence",
                        )
                    check(
                        phase == "bypass"
                        and row["phase"] == "rejoin"
                        and row["seen"] >= 0
                        and abs(row["pose"][1] - suite.WIDTH) < 0.45,
                        "unexpected normal return",
                    )
            phase = row["phase"]
        return dict(
            warning_ticks=warnings,
            veto_ticks=vetoes,
            post_commit_ticks=interrupted,
            releases=releases,
        )

    def audit(folder, case, *, live=False):
        info = json.loads((folder / "result.json").read_text())
        info.setdefault("cruise_bypass", False)
        info.setdefault("short_lookahead", False)
        trace = folder / "trace.jsonl.gz"
        check(
            hashlib.sha256(trace.read_bytes()).hexdigest() == info["trace_sha256"], "trace checksum"
        )
        with gzip.open(trace, "rt") as f:
            rows = [json.loads(line) for line in f]
        protocol = folder.parent / "protocol.json"
        settings = json.loads(protocol.read_text()) if protocol.exists() else {}
        predictive = settings.get("predictive", False)
        check(all(("proposal" in row) == predictive for row in rows), "inconsistent forecast mode")
        extra = audit_forecast(rows) if predictive else {}
        pedestrian = case.event == "crossing"
        start = first(rows, lambda r: ("walker" if pedestrian else "first") in r["positions"])
        block = first(rows, lambda r: "second" in r["positions"])
        event = block if case.event == "closure" else start
        check((case.event == "pass") == settings.get("single_obstacle", False), "event protocol")
        if case.event == "pass":
            check(block is None and info["block"] is None, "unexpected second barrier")
        check(info["server"] == "0.9.16", "version")
        derived = summarize(case, rows, start, block, info["hits"])
        if live and info.get("unavailable"):
            check(not derived["finished"], "completed after interrupted injection")
            derived.update(valid=False, passed=False)
        for key, value in derived.items():
            check(info[key] == value, key)
        for i, row in enumerate(rows):
            check(
                ("yielding_npcs" in row) == settings.get("reserve_events", False),
                "reservation protocol",
            )
            for name in row.get("yielding_npcs", ()):
                check(
                    name.startswith("car") and name in row["positions"], "invalid reservation actor"
                )
            check(row["i"] == i and row["frame"] == rows[0]["frame"] + i, "missing tick")
            check(
                all(math.isfinite(x) for x in [*row["pose"], row["margin"], *row["gaps"].values()]),
                "nonfinite",
            )
            blind = case.mode == "loss" and event is not None and event <= i < event + 20
            source = -1 if blind else row["frame"] - (5 if case.mode == "lag" else 0)
            check(row["seen"] == source, "packet timing")
            if blind:
                check(
                    row["reason"] == "observation_unavailable"
                    and row["throttle"] == 0
                    and row["brake"] > 0,
                    "blind command",
                )
        if event is not None:
            for i in (event, event + 5, event + 20):
                if i >= len(rows):
                    break
                with np.load(folder / f"scan-{i}.npz") as scan:
                    check(
                        scan["frame"] == rows[i]["frame"]
                        and scan["points"].shape == (rows[i]["points"], 2)
                        and np.isfinite(scan["points"]).all(),
                        "scan",
                    )
        cars = [k for k in rows[0]["positions"] if k.startswith("car")]
        check(len(cars) == 30, "traffic count")
        if live:
            check(
                info["executor"] == "PlanningSyncExecuter" and info["ticks"] == len(rows),
                "executor coverage",
            )
            check(info["tm_seed"] == settings.get("traffic_seed_base", 417) + case.seed, "TM seed")
            tracks = np.array([[row["positions"][name] for name in cars] for row in rows])
            moving = np.linalg.norm(tracks - tracks[0], axis=2).max(axis=0) > 2
            ego = np.array([row["pose"][:2] for row in rows])
            nearby = np.linalg.norm(tracks - ego[:, None, :], axis=2).min(axis=0) < 20
            check(
                info["moving"] == sum(moving) and info["nearby"] == sum(nearby & moving),
                "traffic movement",
            )
        elif len(rows) > 20:
            check(
                all(rows[0]["positions"][k][0] - rows[20]["positions"][k][0] > 4.9 for k in cars),
                "static traffic",
            )
        if start is not None and pedestrian and start + 20 < len(rows):
            check(
                rows[start + 20]["positions"]["walker"][1] - rows[start]["positions"]["walker"][1]
                > 1.3,
                "static pedestrian",
            )
        if block is not None:
            check(
                abs(rows[block]["positions"]["second"][0] - case.second_station) < 0.1,
                "block position",
            )
            check(
                rows[block - 1]["phase"] == "bypass" and rows[block - 1]["pose"][1] > 2.9,
                "block before bypass",
            )
        rejoin = first(rows, lambda r: r["reason"] == "return_to_route")
        # Free traffic can block the lane and initiate recovery before the scripted event.
        if live:
            rejoin = first(
                rows,
                lambda r: (
                    block is not None and r["i"] >= block and r["reason"] == "return_to_route"
                ),
            )
        if rejoin is not None:
            check(
                block is not None and rejoin >= block + 39 and rows[rejoin]["pose"][3] < 0.1,
                "premature return",
            )
        response = first(rows, lambda r: event is not None and r["i"] >= event and r["brake"] > 0)
        yield_at = first(
            rows, lambda r: start is not None and r["i"] >= start and r["action"] == "yield"
        )
        at_risk = sum(
            1
            for r in rows
            if "walker" in r["positions"]
            and abs(r["positions"]["walker"][1]) < 1.65
            and r["pose"][0] + 2 >= case.station
        )
        check(not (at_risk and info["passed"]), "entered occupied crossing")
        return dict(
            key=case.key,
            town=case.town,
            event=case.event,
            seed=case.seed,
            mode=case.mode,
            speed=case.speed,
            kmh=info["kmh"],
            block_kmh=info["block_kmh"],
            valid=info["valid"],
            passed=info["passed"],
            finished=info["finished"],
            frames=len(rows),
            seconds=round(info["seconds"], 2),
            contacts=len(info["hits"]),
            gap=info["minimum"],
            road_margin=info["margin"],
            half_meter=info["margin"] >= 0.5,
            walker_gap=info["walker"],
            barrier_gap=info["second"],
            stopped=info["stopped"],
            rejoin=info["rejoin"],
            yielded=info["yielded"],
            lost=info["lost"],
            lag=info["lag"],
            brake_s=None if response is None else round((response - event) * suite.DT, 2),
            yield_s=None if yield_at is None else round((yield_at - start) * suite.DT, 2),
            rejoin_s=None if rejoin is None else round((rejoin - block) * suite.DT, 2),
            at_risk=at_risk,
            **extra,
        )

    def run(root, source_root=None, *, live=False, closure_source=None):
        base = source_root or Path(__file__).resolve().parents[1]
        cases = {}
        if (
            live
            and (root / "protocol.json").exists()
            and json.loads((root / "protocol.json").read_text()).get("single_obstacle")
        ):
            for args in itertools.product(suite.ROADS, (40,), suite.SEEDS, ("pass",), suite.MODES):
                case = suite.Case(*args)
                cases[root / case.key] = case
        elif live:
            for args in itertools.product(
                suite.ROADS, suite.SPEEDS, suite.SEEDS, suite.EVENTS, suite.MODES
            ):
                _, speed, _, event, _ = args
                closure = event == "closure"
                case = suite.Case(
                    *args,
                    cruise_bypass=closure and speed >= 40,
                    short_lookahead=closure and speed == 60,
                )
                group = root / (f"live{speed}" if closure else "walk")
                cases[group / case.key] = case
        else:
            protocol = root / "protocol.json"
            settings = json.loads(protocol.read_text()) if protocol.exists() else {}
            cruise = settings.get("cruise_bypass", False)
            short = settings.get("short_lookahead", False)
            for args in itertools.product(
                suite.ROADS,
                (60,) if short else (40, 60) if cruise else suite.SPEEDS,
                suite.SEEDS,
                ("closure",) if cruise else suite.EVENTS,
                suite.MODES,
            ):
                case = suite.Case(*args, cruise_bypass=cruise, short_lookahead=short)
                cases[root / case.key] = case
        predictive_modes = set()
        traffic_settings = set()
        for group in {p.parent for p in cases}:
            sources = json.loads((group / "sources.json").read_text())
            src = closure_source if live and closure_source and group.name != "walk" else base
            for key, sha in sources.items():
                check(hashlib.sha256((src / key).read_bytes()).hexdigest() == sha, key)
            protocol = group / "protocol.json"
            settings = json.loads(protocol.read_text()) if protocol.exists() else {}
            check(settings.get("traffic_manager", False) == live, "traffic protocol")
            traffic_settings.add(
                (settings.get("traffic_seed_base", 417), settings.get("reserve_events", False))
            )
            check(len(traffic_settings) == 1, "mixed traffic protocols")
            predictive_modes.add(settings.get("predictive", False))
            check(len(predictive_modes) == 1, "mixed predictive protocols")
            if settings.get("predictive"):
                check(
                    {"planning/predictive_behavior.py", "perception/street_tracks.py"}
                    <= sources.keys(),
                    "missing forecast sources",
                )
            check(
                {p.parent for p in group.glob("*/result.json")}
                == {p for p in cases if p.parent == group},
                "incomplete or unexpected case set",
            )
        results = []
        for folder, case in cases.items():
            try:
                row = audit(folder, case, live=live)
                if live:
                    info = json.loads((folder / "result.json").read_text())
                    row.update(
                        unavailable=info.get("unavailable"),
                        moving=info["moving"],
                        nearby=info["nearby"],
                        start=info["start"],
                        block=info["block"],
                        overlap=info["minimum"] == 0,
                    )
                results.append(row)
            except Exception as error:
                raise ValueError(case.key) from error
        with (root / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        totals = {
            k: sum(r[k] for r in results)
            for k in (
                "frames",
                "valid",
                "passed",
                "finished",
                "contacts",
                "rejoin",
                "yielded",
                "lost",
                "at_risk",
            )
        }
        audit_record = dict(
            total=len(results), **totals, failures=[r["key"] for r in results if not r["passed"]]
        )
        (root / "audit.json").write_text(json.dumps(audit_record, indent=2))
        print(audit_record)

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root", type=Path)
        parser.add_argument(
            "--source-root", type=Path, help="Verify the archived runner and policy sources"
        )
        parser.add_argument(
            "--live",
            action="store_true",
            help="Audit the 72-case city matrix or the separate 12-case single-obstacle set",
        )
        parser.add_argument(
            "--closure-source", type=Path, help="Archived sources of the live closure runs"
        )
        args = parser.parse_args()
        run(args.root, args.source_root, live=args.live, closure_source=args.closure_source)
