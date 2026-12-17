"""Replay a frozen road comparison. Partial recordings never count as completed trials."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    import statistics
    from dataclasses import asdict, replace
    from pathlib import Path

    import numpy as np
    from audit_traffic_recovery import model, replay, verify
    from check_traffic_fork import manifest, read, sample_times, save, sha, suite
    from check_traffic_shortcut import suite as shortcut
    from shapely.geometry import LineString, Point, Polygon

    class Replay(shortcut.BendPolicy):
        """Reconstruct the original corridor's limiter even after a turn."""

        def __init__(self, sim, rows):
            super().__init__(sim.nominal, sim.sensor.gate, sim.spec.side, pace=True)
            self.rows = iter(rows)
            self.route_deadline = sim.spec.deadline

        def step(self, tracks, ego_u, speed, side):
            r = next(self.rows)
            d = super().step(tracks, ego_u, speed, side)
            if r["branch_active"]:
                d = replace(d, limit=None, ceiling=None)
            if r["choice"] == "clear" and not self.inside:
                verify(
                    not r["branch"]
                    and r["pick"] is not None
                    and r["action"] == "yield"
                    and not r["hold"]
                    and self.route_deadline is not None
                    and self.request(tracks, side, ego_u, speed, r["time"], self.route_deadline),
                    "Unconfirmed main route change",
                )
                self.select()
            verify(
                self.inside == r["inside"] and not (self.inside and r["branch"]),
                "Conflicting roads",
            )
            return d

    def samples(folder, sim, rows):
        expected = sample_times(sim.spec)
        if rows[-1]["pick"]:
            expected["decision"] = rows[-1]["pick"]["time"]
        expected = {k: t for k, t in expected.items() if t <= rows[-1]["time"] + 1e-6}
        verify({p.stem for p in folder.glob("*.npz")} == set(expected), "Missing raw pair")
        frames = set()
        gate = sim.sensor.gate
        for name, at in expected.items():
            row = rows[round(at * 20) - 1]
            with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
                verify(
                    int(f["frame"]) == row["frame"]
                    and abs(float(f["stamp"]) - row["sensor_stamp"]) < 1e-6,
                    "Frame mismatch",
                )
                frames.add(row["frame"])
                cloud = None if row["outage"] == "cloud" else f["cloud"]
                ev = gate.measure(f["bgr"], f["inverse"], cloud, f["mount"])
                verify(all(row[k] == v for k, v in asdict(ev).items()), "Main gate mismatch")
                detections = model.detect(cloud, f["mount"], gate, True)
                verify([asdict(d) for d in detections] == row["detections"], "Detection mismatch")
                entry = sim.sensor.scan.measure(cloud, f["mount"])
                verify(asdict(entry) == row["entry"], "Branch LiDAR mismatch")
        return len(frames)

    def preparation_delay(c, rows):
        """Recompute the overlap from the scan history, without actor labels."""
        from check_fork_preparation import suite as preparation

        start = left = None
        for r in rows:
            t = r["time"]
            if (
                c.prefetch
                and start is None
                and left is None
                and preparation.may_prepare(r["tracks"], c.side, r["streak"])
            ):
                start = t
            if r["proposal"] is not None and left is None:
                left = c.preparation if start is None else max(0.0, start + c.preparation - t)
                if start is None and r["proposal"]["road"] == "branch":
                    start = t
            verify(
                r["build_start"] == start and r["outstanding"] == left, "Preparation clock mismatch"
            )
        return c.preparation if left is None else left

    def decisions(sim, rows, preparation, *, defer=None, select_mode=None):
        c = sim.spec
        streak = matches = 0
        branch = False
        pick = proposal = missed = risk = None
        for r in rows:
            now = r["time"]
            p = Point(r["x"], r["y"])
            verify(branch == r["branch_active"], "Wrong activation tick")
            e = r["entry"]
            clear = (
                e["required"] in (3, 6, 9, 12, 15)
                and e["covered"] == e["required"]
                and e["raised"] == 0
            )
            status = "clear" if clear else "occupied" if e["raised"] >= 3 else "unknown"
            verify(e["status"] == status, "Entry classification mismatch")
            outage = (
                c.lost_at is not None
                and now - 0.05 >= c.lost_at - 1e-8
                and (c.restore_at is None or now - 0.05 < c.restore_at - 1e-8)
            )
            verify(
                r["outage"] == (c.outage if outage else "") and not (outage and clear),
                "Fault mismatch",
            )
            streak = streak + 1 if clear else 0
            margin = None
            if not branch:
                margin = suite.lane_margin(sim.sensor.scan.path, sim.sensor.gate, r["tracks"])
                matches = matches + 1 if margin is not None and margin >= 1 else 0
            verify(
                r["streak"] == streak and r["matches"] == matches and r["lane_margin"] == margin,
                "Margin mismatch",
            )
            if branch and streak < 6:
                if r["sent_accel"] is not None:
                    verify(
                        r["interlock"] is not None and r["sent_accel"] == min(-3.0, r["interlock"]),
                        "Braking delayed or weakened on an unconfirmed branch",
                    )
                if (
                    c.deadline is not None
                    and risk is None
                    and now + sim.profile.duration(sim.branch_line.project(p)) > c.deadline
                ):
                    risk = now
            eligible = (
                r["action"] == "yield"
                and r["state"] == "RUNNING"
                and not r["hold"]
                and not r["committed"]
                and abs(r["speed"]) <= 0.02
                and abs(r["observed_speed"]) <= 0.02
                and -12.5 <= r["ego_u"] < -9
                and bool(r["tracks"])
            )
            if defer is not None and defer(sim, r, pick is None and eligible):
                verify(
                    pick is None and eligible and r["action"] == "yield", "Invalid preparation hold"
                )
                eligible = False
            if (
                pick is None
                and eligible
                and (proposal is None or now + 1e-6 >= proposal["ready_at"])
            ):
                delay = preparation if proposal is None else 0.0
                unpriced = c.strategy == "unpriced"
                mode = "adaptive" if unpriced else c.strategy
                if select_mode is not None:
                    mode = select_mode(sim, r)
                d = suite.choose_road(
                    r["tracks"],
                    c.side,
                    streak >= 6,
                    matches >= 6,
                    now,
                    sim.line.length - sim.line.project(p),
                    sim.profile.duration(sim.branch_line.project(p)) + (0.0 if unpriced else delay),
                    c.deadline,
                    mode,
                )
                if proposal is None:
                    proposal = dict(
                        time=now, ready_at=now + (delay if d.road == "branch" else 0.0), **asdict(d)
                    )
                    if risk is None and suite.schedule_risk(d, d.road == "branch", c.deadline):
                        risk = now
                if now + 1e-6 >= proposal["ready_at"]:
                    pick = dict(time=now, **asdict(d))
                    if d.road == "branch":
                        verify(
                            streak >= 6
                            and matches >= 6
                            and r["pick"]
                            and r["pick"].get("install") == "clear",
                            "Unverified turn",
                        )
                        pick["install"] = "clear"
                        branch = True
                    if risk is None and suite.schedule_risk(d, branch, c.deadline):
                        risk = now
            if proposal and not pick:
                verify(abs(r["speed"]) <= 0.02 and r["action"] == "yield", "Motion while preparing")
            verify(
                r["proposal"] == proposal and r["pick"] == pick and branch == r["branch"],
                "Road mismatch",
            )
            lower = now + max(0.0, p.distance(Point(sim.nominal[-1])) - 0.8) / 3
            if c.deadline is not None and missed is None and lower > c.deadline + 1e-6:
                missed = now
            if risk is None:
                risk = missed
            verify(r["miss_known"] == missed and r["risk_since"] == risk, "Warning mismatch")
            if r["interlock"] is not None:
                verify(
                    branch
                    and r["governor"] is None
                    and r["sent_accel"] == min(-3.0, r["interlock"]),
                    "Interlock command mismatch",
                )
            gov = r["governor"]
            if gov:
                bound = max(0.0, 1.44 + 2 * (2.966 - gov["speed"]) - 0.35 * gov["rise"])
                verify(
                    r["branch_active"]
                    and gov["rise"] >= 0
                    and bound == gov["bound"]
                    and r["sent_accel"] == min(bound, gov["request"]),
                    "Incorrect throttle limit",
                )
            if r["arrival"]:
                verify(r["sent_accel"] is None or r["sent_accel"] <= 0, "Terminal throttle")

    def footprint(x, y, heading, length, width):
        co, si = math.cos(heading), math.sin(heading)
        corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [length / 2, width / 2]
        return Polygon(corners @ np.array([[co, si], [-si, co]]) + [x, y])

    def physical(sim, rows):
        gate = sim.sensor.gate
        last = rows[-1]
        area = sim.network if last["branch"] else sim.area
        path = (
            sim.sensor.scan.path
            if last["branch"]
            else sim.sensor.follow.alternate
            if last["inside"]
            else sim.nominal
        )
        verify(np.array_equal(path[[0, -1]], sim.nominal[[0, -1]]), "Endpoint mismatch")
        line = LineString(path)
        error = 0.0
        gap = edge = math.inf
        previous = {}
        body = None
        for i, r in enumerate(rows):
            length, width, yaw = r["body"]
            verify(0 < length <= 4.0 and 0 < width <= 2.0, "Unexpected body")
            before = body
            body = footprint(r["x"], r["y"], yaw, length, width)
            swept = body if before is None else body.union(before).convex_hull
            edge = min(edge, swept.distance(area.boundary) if area.covers(swept) else -1.0)
            p = Point(r["x"], r["y"])
            error = max(error, line.distance(p))
            verify(
                abs(r["branch_error"] - sim.branch_line.distance(p)) < 1e-6,
                "Lateral error mismatch",
            )
            # A raw scan is one physics tick behind the newly commanded actors.
            labels = {a["actor"]: a for a in r["labels"]}
            verify(
                len(labels) == len(r["labels"]) and labels.keys() == previous.keys(),
                "Wrong actor IDs",
            )
            for key, poly in previous.items():
                u, v = (np.array(poly.centroid.coords[0]) - gate.center) @ gate.axes
                verify(
                    math.dist([u, v], [labels[key]["position"], labels[key]["lane"]]) < 1e-6,
                    "Wrong actor pose",
                )
            actors = sim.actors_at(r["time"] - 0.05)
            verify(len(actors) == r["actor_count"], "Wrong actor count")
            current = {a.agent_id: footprint(a.x, a.y, a.theta, a.length, a.width) for a in actors}
            if current and i:
                distance = min(
                    swept.distance(poly.union(previous.get(k, poly)).convex_hull)
                    for k, poly in current.items()
                )
                verify(abs(distance - r["gap"]) < 1e-5, "Gap mismatch")
                gap = min(gap, distance)
            previous = current
        goal = Point(*sim.nominal[-1])
        end = Point(last["x"], last["y"])
        if last["state"] == "COMPLETE":
            verify(
                end.distance(goal) <= 0.8
                and line.length - line.project(end) <= 0.8
                and abs(last["speed"]) <= 0.02,
                "Incomplete arrival",
            )
        verify(math.isfinite(gap), "Missing traffic")
        return gap, edge, error, line.length, end.distance(goal)

    def rounded(t):
        return None if t is None else round(t, 3)

    def evaluate(root, c, *, defer=None, select_mode=None):
        folder = root / c.name
        log = read(folder / "drive.json")
        rows = log["telemetry"]
        verify(
            log["case"] == asdict(c) and log["version"] == "0.9.16" and rows,
            "Case or version mismatch",
        )
        last = rows[-1]
        contact = bool(log["collision_events"]) or any(r["contacts"] for r in rows)
        overlap = any(r["collision"] for r in rows)
        finish = last["state"] == "COMPLETE"
        verify(
            len(rows) == 900
            or last["state"] in ("BLOCKED", "CANCELLED", "COMPLETE")
            or overlap
            or contact,
            "Truncated run",
        )
        sim = suite.ForkTrial(c)
        replay(c, rows, follow=Replay(sim, rows))
        scheduled = hasattr(c, "prefetch")
        remaining = preparation_delay(c, rows) if scheduled else c.preparation
        decisions(sim, rows, remaining, defer=defer, select_mode=select_mode)
        raw = samples(folder, sim, rows)
        gap, edge, error, length, distance = physical(sim, rows)
        peak = max(abs(r["speed"]) for r in rows)
        outside = any(r["outside"] for r in rows)
        safe = (
            not (contact or overlap or outside)
            and gap >= 1
            and edge >= 0.5
            and error <= 0.5
            and peak <= 3.0
        )
        on_time = finish and last["time"] <= c.deadline + 1e-6
        verify(
            not (on_time and last["miss_known"] is not None), "Incorrect infeasibility certificate"
        )
        proposal = last["proposal"] or {}
        pick = last["pick"] or {}
        stopped = sum(r["speed"] <= 0.02 for r in rows)
        vetoes = [r for r in rows if r["branch_active"] and r["streak"] < 6]
        return dict(
            name=c.name,
            group=c.name.rsplit("-", 1)[0],
            split=c.split,
            method=("warm" if c.prefetch else "cold") if scheduled else c.strategy,
            build_start=rounded(last.get("build_start")),
            outstanding=rounded(remaining),
            road="branch" if last["branch"] else "main",
            proposal=proposal.get("road"),
            reason=pick.get("reason"),
            request_s=rounded(proposal.get("time")),
            choice_s=rounded(pick.get("time")),
            main_eta=rounded(proposal.get("main_eta")),
            branch_eta=rounded(proposal.get("branch_eta")),
            preparation=c.preparation,
            deadline=c.deadline,
            risk_s=rounded(last["risk_since"]),
            miss_known=rounded(last["miss_known"]),
            elapsed=rounded(last["time"]),
            stopped_s=rounded(stopped * 0.05),
            veto_s=rounded(len(vetoes) * 0.05),
            veto_ticks=len(vetoes),
            suppressed=sum(r["interlock"] is not None and r["interlock"] > 0 for r in rows),
            finish=finish,
            held=len(rows) == 900 and last["action"] == "yield" and last["speed"] < 0.02,
            safe=safe,
            on_time=on_time,
            success=on_time and safe,
            contact=contact,
            overlap=overlap,
            outside=outside,
            gap_m=rounded(gap),
            edge_m=rounded(edge),
            error_m=rounded(error),
            length_m=rounded(length),
            goal_m=rounded(distance),
            peak=round(peak, 5),
            frames=len(rows),
            samples=raw,
        )

    def summarize(results):
        complete = [r for r in results if r["finish"]]
        late = [r for r in results if not r["on_time"]]
        warning_leads = [
            r["deadline"] - r["miss_known"]
            for r in late
            if r["miss_known"] is not None and r["miss_known"] < r["deadline"]
        ]
        return dict(
            runs=len(results),
            finished=len(complete),
            passed=sum(r["success"] for r in results),
            failures=[r["name"] for r in results if not r["safe"]],
            branches=sum(r["road"] == "branch" for r in results),
            min_gap_m=min(r["gap_m"] for r in results),
            min_edge_m=min(r["edge_m"] for r in results),
            max_error_m=max(r["error_m"] for r in results),
            peak=max(r["peak"] for r in results),
            frames=sum(r["frames"] for r in results),
            samples=sum(r["samples"] for r in results),
            early_risks=sum(
                r["risk_s"] is not None and r["risk_s"] < r["deadline"] for r in results
            ),
            false_risks=sum(r["risk_s"] is not None and r["on_time"] for r in results),
            missed_deadlines=len(late),
            early_certificates=len(warning_leads),
            certificate_lead_median_s=(
                rounded(statistics.median(warning_leads)) if warning_leads else None
            ),
            missed_without_early_certificate=[
                r["name"]
                for r in late
                if r["miss_known"] is None or r["miss_known"] >= r["deadline"]
            ],
        )

    def paired(results, candidate, baseline):
        """Keep both deadline outcomes, even when one vehicle never finishes."""
        groups = {}
        for row in results:
            group = groups.setdefault(row["group"], {})
            verify(row["method"] not in group, "Duplicate arm")
            group[row["method"]] = row
        pairs = []
        for name, arms in groups.items():
            verify(candidate in arms, "Missing candidate")
            if baseline not in arms:
                # The delay-blind control only exists when preparation takes time.
                verify(baseline == "unpriced" and not arms[candidate]["preparation"], "Missing arm")
                continue
            a, b = arms[candidate], arms[baseline]
            verify(
                all(a[k] == b[k] for k in ("deadline", "preparation", "split")),
                "Different timing or split",
            )
            pairs.append(
                dict(
                    group=name,
                    split=a["split"],
                    candidate=candidate,
                    baseline=baseline,
                    deadline=a["deadline"],
                    candidate_success=a["success"],
                    baseline_success=b["success"],
                    candidate_finish=a["finish"],
                    baseline_finish=b["finish"],
                    saved_s=(
                        rounded(b["elapsed"] - a["elapsed"])
                        if a["finish"] and b["finish"]
                        else None
                    ),
                )
            )
        saved = [p["saved_s"] for p in pairs if p["saved_s"] is not None]
        return dict(
            pairs=len(pairs),
            gained=[
                p["group"] for p in pairs if p["candidate_success"] and not p["baseline_success"]
            ],
            lost=[
                p["group"] for p in pairs if p["baseline_success"] and not p["candidate_success"]
            ],
            both_finished=len(saved),
            median_saved_s=rounded(statistics.median(saved)) if saved else None,
            rows=pairs,
        )

    def run(root, schedule=False):
        if schedule:
            from check_fork_preparation import manifest as schedule_manifest
            from check_fork_preparation import suite as preparation

            meta = schedule_manifest()
            cases = list(preparation.cases())
        else:
            meta = manifest()
            cases = list(suite.cases())
        verify(read(root / "manifest.json") == meta, "Changed code or case list")
        names = {c.name for c in cases}
        verify(
            len(names) == len(cases)
            and {p.parent.name for p in root.glob("*/drive.json")} == names,
            "Missing or extra trial",
        )
        configs = {}
        results = []
        hashes = {}
        for c in cases:
            group = c.name.rsplit("-", 1)[0]
            scenario = replace(c, name=group, strategy="adaptive")
            if schedule:
                scenario = replace(scenario, prefetch=False)
            verify(configs.setdefault(group, scenario) == scenario, "Mismatched controls")
            try:
                results.append(evaluate(root, c))
            except Exception as e:
                raise ValueError(f"{c.name} failed audit: {e}") from e
            for f in (root / c.name).iterdir():
                if f.suffix in (".npz", ".json"):
                    hashes[str(f.relative_to(root))] = sha(f)
        by_split = {}
        for split in sorted({r["split"] for r in results}):
            part = [r for r in results if r["split"] == split]
            by_split[split] = {
                k: summarize([r for r in part if r["method"] == k])
                for k in sorted({r["method"] for r in part})
            }
        with (root / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        total = summarize(results)
        candidate = "warm" if schedule else "adaptive"
        baselines = ("cold",) if schedule else ("main", "branch", "unpriced")
        comparisons = {k: paired(results, candidate, k) for k in baselines}
        pairs = [row for comparison in comparisons.values() for row in comparison["rows"]]
        with (root / "pairs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(pairs)
        save(
            root / "audit.json",
            dict(
                total=total,
                by_split=by_split,
                comparisons=comparisons,
                results=results,
                manifest=sha(root / "manifest.json"),
                traces=hashes,
                validator=sha(Path(__file__)),
            ),
        )
        print(total)
        if total["failures"]:
            raise SystemExit("One or more physical checks failed")

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root", type=Path)
        parser.add_argument("--schedule", action="store_true")
        args = parser.parse_args()
        run(args.root, args.schedule)
