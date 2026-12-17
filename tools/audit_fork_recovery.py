"""Replay return decisions and score complete CARLA recordings, including holds."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from audit_traffic_fork import Replay, decisions, model, physical, replay, verify
    from check_fork_recovery import manifest, read, sample_times, save, sha, suite
    from shapely.geometry import LineString, Point

    def samples(folder, sim, rows, returned):
        expected = sample_times(sim.spec)
        if rows[-1]["pick"]:
            expected["decision"] = rows[-1]["pick"]["time"]
        for row in rows:
            event = row["recovery"]
            if event.get("occupied") == 1:
                expected.setdefault("obstacle", row["time"])
            if event.get("switched"):
                expected["return"] = row["time"]
        expected = {k: t for k, t in expected.items() if t <= rows[-1]["time"] + 1e-6}
        verify(set(expected) == {p.stem for p in folder.glob("*.npz")}, "Missing raw evidence")
        gate = sim.sensor.gate
        normal = sim.sensor.scan
        look = suite.ObstructionScan(normal.path)
        for name, at in expected.items():
            row = rows[round(at * 20) - 1]
            with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
                verify(
                    int(f["frame"]) == row["frame"]
                    and abs(float(f["stamp"]) - row["sensor_stamp"]) < 1e-6,
                    "Sensor time mismatch",
                )
                cloud = None if row["outage"] == "cloud" else f["cloud"]
                mount = f["mount"]
                ev = gate.measure(f["bgr"], f["inverse"], cloud, mount)
                verify(
                    all(row[k] == v for k, v in asdict(ev).items()), "Crossing evidence mismatch"
                )
                detections = model.detect(cloud, mount, gate, True)
                verify([asdict(d) for d in detections] == row["detections"], "Detection mismatch")
                active = look if row["branch_active"] and sim.spec.policy != "wait" else normal
                if row["recovery"].get("switched"):
                    verify(
                        asdict(active.measure(cloud, mount)) == row["recovery"]["source"],
                        "Missing blockage",
                    )
                if row["returned"]:
                    active = returned
                verify(asdict(active.measure(cloud, mount)) == row["entry"], "LiDAR mismatch")
        return len(expected)

    def check_switch(sim, rows, path):
        """Reconstruct the candidate from the stopped pose, never from actor labels."""
        switched = None
        anchor = scan = cap = None
        occupied = clear = 0
        previous = ()
        streak = 0
        peak = 0.0
        # A fresh offline trial still has AVLite's default vehicle dimensions.
        # Recover the body measured by the CARLA bridge for the stopping check.
        ego = sim.ex.pm.ego_vehicle
        ego.length, ego.width = rows[0]["body"][:2]
        for i, r in enumerate(rows):
            verify(r["body"][:2] == [ego.length, ego.width], "Vehicle geometry changed")
            if i:
                prev = rows[i - 1]
                step = math.hypot(r["x"] - prev["x"], r["y"] - prev["y"])
                verify(step <= 0.05 * sim.spec.speed + 0.01, "Jump between physics ticks")
            e = r["recovery"]
            before = switched is None
            expected = before and r["branch_active"] and sim.spec.policy == "recover"
            verify(bool(e) == expected, "Missing or repeated decision")
            if expected:
                source = e["source"]
                blocked = source["status"] == "occupied"
                verify(
                    e["blocked"] == blocked
                    and (not blocked or (source["raised"] >= 3 and not r["outage"])),
                    "Spurious blockage",
                )
                occupied = occupied + 1 if blocked else 0
                eligible = False
                if e["stopped"]:
                    verify(
                        r["action"] == "yield"
                        and r["state"] == "RUNNING"
                        and max(abs(r["observed_speed"]), abs(r["speed"])) <= 0.02,
                        "Not stopped",
                    )
                if e["stopped"] and blocked:
                    pose = (r["x"], r["y"], r["body"][2])
                    if anchor is None or math.dist(anchor, pose) >= 0.02:
                        anchor = pose
                        clear = 0
                        scan = cap = None
                        points = suite.return_path(pose, sim.nominal, sim.spec.side, sim.network)
                        if points is not None:
                            cap = suite.cancellation_speed_limit(
                                points,
                                sim.ex.pm.ego_vehicle,
                                sim.spec.speed,
                                sim.skills.clearance,
                                sim.network,
                            )
                            if cap is not None:
                                scan = suite.BranchScan(points)
                    if scan is None:
                        verify(
                            e.get("reason") == "no_permitted_return" and "candidate" not in e,
                            "Invalid exit",
                        )
                    else:
                        verify(e["cap"] == cap, "Incorrect route speed")
                        horizon = 5 * cap + 0.8 * cap + cap**2 / 4
                        prefix = scan.path[: np.searchsorted(scan.arc, horizon) + 1]
                        margin = suite.lane_margin(prefix, sim.sensor.gate, r["tracks"])
                        verify(e["margin"] == margin, "Track margin mismatch")
                        candidate = e["candidate"]
                        eligible = (
                            candidate["status"] == "clear"
                            and candidate["required"] == candidate["covered"] == 15
                            and not candidate["raised"]
                            and margin is not None
                            and margin >= 1
                            and not r["veto"]
                            and not r["unresolved"]
                        )
                else:
                    anchor = None
                ids = tuple(sorted((t["lane"], t["id"]) for t in r["tracks"]))
                clear = (clear + 1 if ids == previous else 1) if eligible else 0
                previous = ids
                verify(
                    (occupied, clear) == (e["occupied"], e["clear"]), "Evidence counter mismatch"
                )
                ready = occupied >= 40 and clear >= 6
                if ready:
                    verify(e.get("reason"), "Missing admission verdict")
                verify(
                    bool(e.get("switched")) == (ready and e.get("reason") == "clear"),
                    "Incorrect admission",
                )
                if e.get("switched"):
                    verify(
                        np.array_equal(scan.path, path)
                        and e["candidate"] == r["entry"]
                        and clear == r["streak"],
                        "Wrong exit installed",
                    )
                    switched = i
                    streak = clear
                else:
                    verify(source == r["entry"], "Changed active scan")
            verify(r["returned"] == (switched is not None), "Route changed without handover")
            if not before:
                peak = max(peak, abs(r["speed"]))
                entry = r["entry"]
                free = (
                    entry["required"] in (3, 6, 9, 12, 15)
                    and entry["covered"] == entry["required"]
                    and not entry["raised"]
                )
                verify(
                    (entry["status"] == "clear") == free and not (r["outage"] and free),
                    "Incorrect post-switch evidence",
                )
                streak = streak + 1 if free else 0
                verify(streak == r["streak"], "Stale clearance after return")
                if streak < 6 and r["sent_accel"] is not None:
                    verify(
                        r["interlock"] is not None and r["sent_accel"] <= -3,
                        "Lost branch interlock",
                    )
                gov = r["governor"]
                limit = r["return_limit"]
                verify(bool(gov) == bool(limit), "Missing return limiter")
                if gov:
                    bound = max(0.0, 1.44 + 2 * (cap - 0.1 - gov["speed"]) - 0.45 * gov["rise"])
                    verify(
                        limit == dict(bound=bound, cap=cap)
                        and r["sent_accel"] == min(gov["request"], gov["bound"], bound),
                        "Invalid return command",
                    )
        verify((switched is None) == (path is None), "Inconsistent return path")
        decisions(sim, rows[:switched], 0.0)
        if switched is None:
            return None, None, None, None
        return switched, scan, cap, peak

    def evaluate(root, case, *, follow_factory=Replay, max_frames=900):
        folder = root / case.name
        d = read(folder / "drive.json")
        rows = d["telemetry"]
        verify(rows and d["case"] == asdict(case) and d["version"] == "0.9.16", "Wrong recording")
        last = rows[-1]
        contact = bool(d["collision_events"]) or any(r["collision"] or r["contacts"] for r in rows)
        verify(
            len(rows) <= max_frames
            and (
                len(rows) == max_frames
                or contact
                or last["state"] in ("COMPLETE", "CANCELLED", "BLOCKED")
            ),
            "Truncated drive",
        )
        sim = suite.ReturnTrial(case)
        replay(case, rows, follow=follow_factory(sim, rows))
        switch, scan, cap, after = check_switch(sim, rows, d["path"])
        raw = samples(folder, sim, rows, scan)
        # The original checker uses a single reference for the entire drive.
        # Keep its actor and body checks, then score each segment on its own road.
        fixed = []
        error = 0.0
        active = sim.branch_line
        for i, r in enumerate(rows):
            if i == switch:
                active = LineString(scan.path)
            point = Point(r["x"], r["y"])
            deviation = active.distance(point)
            verify(abs(deviation - r["branch_error"]) < 1e-6, "Wrong active centreline")
            error = max(error, deviation)
            fixed.append(dict(r, branch_error=sim.branch_line.distance(point)))
        gap, edge, _, _, distance = physical(sim, fixed)
        peak = max(abs(r["speed"]) for r in rows)
        valid = (
            not contact
            and not any(r["outside"] for r in rows)
            and edge >= 0.5
            and gap >= 1
            and peak <= 3
            and error <= 0.5
            and (after is None or after <= cap)
        )
        finish = last["state"] == "COMPLETE"
        if finish:
            verify(
                active.length - active.project(Point(last["x"], last["y"])) <= 0.8, "Short arrival"
            )

        def first(condition):
            return next((r for r in rows if condition(r)), None)

        obstacle = first(lambda r: r["branch_active"] and r["entry"]["status"] == "occupied")
        stopped = first(lambda r: r["recovery"].get("blocked") and r["recovery"].get("stopped"))
        return dict(
            case=case.name,
            group=case.name.rsplit("-", 1)[0],
            arm=case.name.rsplit("-", 1)[1],
            branch=last["branch"],
            frames=len(rows),
            raw=raw,
            contact=contact,
            gap=gap,
            edge=edge,
            error=error,
            peak=peak,
            cap=cap,
            return_peak=after,
            valid=valid,
            finish=finish,
            goal_distance=distance,
            finish_s=last["time"] if finish else None,
            on_time=None
            if case.deadline is None
            else valid and finish and last["time"] <= case.deadline + 1e-6,
            obstacle_s=obstacle and obstacle["time"],
            stop_m=sim.branch_line.project(Point(stopped["x"], stopped["y"])) if stopped else None,
            switch_s=rows[switch]["time"] if switch is not None else None,
            reason=last["recovery"].get("reason", last["reason"]),
            sha256=sha(folder / "drive.json"),
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root", type=Path)
        root = parser.parse_args().root
        verify(read(root / "manifest.json") == manifest(), "Source or cases changed")
        cases = list(suite.cases())
        verify(
            {p.parent.name for p in root.glob("*/drive.json")} == {c.name for c in cases},
            "Incomplete matrix",
        )
        results = [evaluate(root, c) for c in cases]
        with (root / "results.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        totals = {
            arm: dict(
                count=len(rs),
                finished=sum(r["finish"] and r["valid"] for r in rs),
                on_time=sum(r["on_time"] for r in rs),
            )
            for arm in ("recover", "wait", "fixed", "look")
            if (
                rs := [
                    r for r in results if r["arm"] == arm and not r["group"].startswith("onset-")
                ]
            )
        }
        save(root / "audit.json", dict(totals=totals, results=results))
        print(totals)
        verify(all(r["valid"] for r in results), "A recording violated the physical limits")

    if __name__ == "__main__":
        main()
