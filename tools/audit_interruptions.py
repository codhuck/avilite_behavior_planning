"""Replay city interruptions and moving traffic at a passenger pull-in."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import json
    import math
    from pathlib import Path

    import numpy as np
    from _city_motion import inside_bay, lane_room
    from check_passenger import sim

    def flow_evidence(data, job, check, active, stopped, release):
        """Measure the passing order from actor poses, independently of the admission code."""
        records = data["gap_checks"]
        stream = dict(data["flow_samples"])
        start = active[0][0]
        end = release if release is not None else active[-1][0]
        window = [r for r in active if r[0] <= end]
        check(stopped and all(r[8] == 0 for r in window[:-1]), "held_command")
        check(stopped and all(r[3] < 0.05 for r in window if r[0] >= stopped[0]), "held_pose")
        check(bool(records) and all(not c[-1] for c in records[:-1]), "earlier_admission")
        if release is not None:
            approved = records[-8:]
            check(
                len(approved) == 8
                and approved[-1][-1]
                and all(
                    c[0] == round(release - (7 - i) * 0.05, 2)
                    and c[5]
                    and c[1] in ("gap_available", "confirm_gap")
                    and all(v is None or v >= 0 for v in c[2:4])
                    for i, c in enumerate(approved)
                ),
                "unconfirmed_gap",
            )
        else:
            check(all(not c[-1] for c in records), "unexpected_admission")
        sample_ids = {r[0] for r in stream[start]}
        check(
            len(sample_ids) == len(job["flow"])
            and all(r[0] in stream and {a[0] for a in stream[r[0]]} == sample_ids for r in active),
            "missing_traffic",
        )
        angle = math.radians(data["paths"]["main"][111][3])
        axis = np.array([math.cos(angle), math.sin(angle)])
        origin = active[0][1:3]

        def along(t):
            return {r[0]: float((np.array(r[1:3]) - origin) @ axis) for r in stream[t]}

        initial, final = along(start), along(end)
        check(all(x < 0 for x in initial.values()), "initial_order")
        check(all(final[k] - x > 0.2 for k, x in initial.items()), "stream_motion")
        ahead = sum(x > 0 for x in final.values())
        minimum = [math.inf, math.inf]
        reserve = math.inf
        if release is not None:
            check(ahead < len(initial), "empty_lane_only")
            if job.get("rolling") and data.get("launch_profile", "accelerate") == "accelerate":
                check(ahead == (1 if job["case"] == "queued" else 0), "launch_order")
                records_in_motion = data["in_motion"]
                check(
                    bool(records_in_motion)
                    and all(
                        c[5] and c[6] and c[0] == round(release + (i + 1) / 20, 2)
                        for i, c in enumerate(records_in_motion)
                    ),
                    "launch_interrupted",
                )
            else:
                check(0 < ahead if job["case"] != "slow" else ahead == 0, "passing_order")
                if job.get("rolling"):
                    check(
                        data.get("launch_profile") == "slow"
                        and all(c[4] >= 10 for c in records[-8:])
                        and all(
                            r[8] <= 2.5
                            for r in active
                            if release <= r[0] < (data["stats"]["returned_at"] or active[-1][0])
                        ),
                        "queue_profile",
                    )
            check(data["stats"]["state"] == "COMPLETE", "incomplete_trip")
            # All staged vehicles have the same Audi body as ego. Use a
            # circumscribing radius to lower-bound longitudinal separation
            # for any heading, without using the planner's predictions.
            ox, oy, _, length, width = data["ego_box"]
            diameter = 2 * (math.hypot(ox, oy) + math.hypot(length, width))
            for r in active:
                if release <= r[0] <= (data["stats"]["returned_at"] or active[-1][0]):
                    ego_s = (np.array(r[1:3]) - origin) @ axis
                    speeds = {a[0]: max(0, a[3:5] @ axis) for a in stream[r[0]]}
                    for k, station in along(r[0]).items():
                        leading = final[k] > 0
                        separation = station - ego_s if leading else ego_s - station
                        minimum[leading] = min(minimum[leading], float(separation) - diameter)
                        if not leading:
                            reserve = min(reserve, separation - diameter - 2 - 0.8 * speeds[k])
            check(0 < minimum[0] < math.inf and minimum[1] > 0, "passing_during_merge")
            if job.get("rolling"):
                check(0 <= reserve < math.inf, "measured_rear_reserve")
        return dict(
            profile=data.get("launch_profile", "original") if release is not None else "held",
            passed=ahead,
            waited_s=round(end - start, 2),
            checked=len(records),
            rear_vetoes=sum(c[1] == "short_rear_gap" and c[5] for c in records),
            rear_margin=round(records[-1][3], 2)
            if release and records[-1][3] is not None
            else None,
            min_rear_m=round(minimum[0], 2) if math.isfinite(minimum[0]) else None,
            min_front_m=round(minimum[1], 2) if math.isfinite(minimum[1]) else None,
            measured_rear_reserve_m=round(float(reserve), 3) if math.isfinite(reserve) else None,
        )

    def audit(path, job):
        with gzip.open(path / "trace.json.gz", "rt") as stream:
            data = json.load(stream)
        s = data["stats"]
        if s != json.loads((path / "result.json").read_text()):
            raise ValueError(f"Result mismatch in {path}")
        rows, events = data["rows"], data["events"]
        trip = sim.Journal.replay(events)
        failures = []

        def check(ok, label):
            if not ok:
                failures.append(label)

        def row(t):
            return rows[round(20 * t)]

        check(trip.entrance == s["entrance"] and trip.drop_by == 78, "contract")
        check(
            s["case"] == job["case"] and all(r[0] == i / 20 for i, r in enumerate(rows)), "record"
        )
        check(rows[-1][4] == s["state"] and rows[-1][0] == s["t"], "terminal")
        check(not s["contacts"], "contact")
        check(s["signal"] not in ("Red", "Yellow"), "signal")
        check(
            s["moving"] == job["traffic"] + len(job.get("flow", []))
            and s["walkers_moved"] == job["walkers"],
            "traffic",
        )
        e = s["interruption"]
        if not e:
            raise ValueError(f"No interruption in {path}")
        kind = job["incident"]
        t = e["time"]
        progress = (row(t)[6] - s["bay_switch"] - 3) / 15
        check(
            kind == e["kind"] and job["fraction"] <= progress <= job["fraction"] + 0.02, "trigger"
        )
        check(row(t)[3] > 0.05 and row(t)[5] == "bay", "moving")
        check(
            any(
                x["action"] == "REPLY"
                and x["reason"] == "yes"
                and x["facts"]["target"] == "bay"
                and x["time"] < t
                for x in events
            ),
            "consent",
        )
        active = [r for r in rows if r[0] >= t]
        actions = {}
        for event in events:
            if event["time"] >= t:
                actions.setdefault(event["reason"], event["time"])
        stop = next((r for r in active if r[3] < 0.05), None)
        check(stop is not None and stop[0] <= t + 2, "standstill")
        body = data["ego_box"]
        road = np.array(data["paths"]["main"])
        margin = None
        evidence = {}
        if kind in ("merge", "vehicle", "pedestrian"):
            samples = data["hazard_samples"]
            # A completed trip can end before the scripted walker is removed.
            lifetime = 7 if kind == "pedestrian" else 5
            removed = e.get("removed")
            last = removed if removed is not None else s["t"]
            timed = (
                kind == "pedestrian" and s["t"] < t + lifetime
                if removed is None
                else lifetime - 1e-6 <= removed - t <= lifetime + 0.050001 and removed <= s["t"]
            )
            check(
                e.get("actor")
                and timed
                and samples
                and [x[0] for x in samples] == [r[0] for r in active if t < r[0] <= last],
                "actor",
            )
        if kind == "flow":
            evidence = flow_evidence(
                data, job, check, active, stop, actions.get("return_corridor_clear")
            )
            evidence["exit_margin_m"] = None
        if kind == "flow" and job["case"] == ("convoy" if job.get("rolling") else "short"):
            release = None
            check(
                actions.get("passenger_changed_destination") == t
                and "return_corridor_clear" not in actions
                and "return_timeout" in actions
                and s["returned_at"] is None
                and s["state"] == "ASSISTANCE",
                "blocked_flow",
            )
        elif kind in ("merge", "change", "flow"):
            returned = s["returned_at"]
            rollback = actions.get("return_corridor_clear")
            release = rollback
            check(
                actions.get("passenger_changed_destination") == t and rollback is not None, "abort"
            )
            if rollback is not None:
                check(row(rollback)[3] < 0.05 and t <= rollback, "start_from_rest")
            if kind == "merge":
                check(
                    "return_occupied" in actions
                    and rollback is not None
                    and removed is not None
                    and rollback >= removed
                    and all(r[8] == 0 for r in active if r[0] < removed),
                    "merge_wait",
                )
            check(
                returned is not None
                and actions.get("lane_verified") == returned
                and rollback is not None
                and returned > rollback
                and trip.entrance == "central",
                "return",
            )
            if returned is not None:
                r = row(returned)
                yaw = math.radians(r[10])
                margin = float(lane_room(road[90:131], [[*r[1:3], yaw]], body)[0])
                check(
                    margin >= 0.1
                    and math.cos(yaw - math.radians(road[round(r[6]), 3]))
                    >= math.cos(math.radians(5)),
                    "alignment",
                )
                corridor = road[89:131].copy()
                angle = np.deg2rad(corridor[:, 3])
                width = data["paths"]["bay"][-1][7]
                corridor[:, :2] += np.column_stack([-np.sin(angle), np.cos(angle)]) * width / 2
                corridor[:, 7] += width
                poses = [[*r[1:3], math.radians(r[10])] for r in active if r[0] <= returned]
                check(lane_room(corridor, poses, body).min() >= 0, "outside_return_corridor")
                if kind == "flow":
                    path_out = np.array(data["paths"][trip.entrance])
                    # Extend the lane tangent beyond the stop so that the front
                    # bumper is measured laterally even on the last sample.
                    extension = path_out[-1].copy()
                    direction = math.radians(extension[3])
                    extension[:2] += 5 * np.array([math.cos(direction), math.sin(direction)])
                    after = [[*r[1:3], math.radians(r[10])] for r in active if r[0] >= returned]
                    room = lane_room(np.vstack((path_out, extension)), after, body).min()
                    evidence["exit_margin_m"] = round(float(room), 3)
                    check(room >= 0, "outside_exit_lane")
        else:
            reason, resume = (
                ("crossing", "observation_restored")
                if kind == "pedestrian"
                else ("pull_in_blocked", "pull_in_clear")
            )
            check(
                reason in actions
                and resume in actions
                and t <= actions[reason] < actions[resume]
                and actions[reason] - t < 0.35
                and all(r[8] == 0 for r in active if actions[reason] <= r[0] < actions[resume]),
                "wait_resume",
            )
            if kind == "pedestrian":
                check(e.get("walked", 0) > 3, "walker_motion")
                point = road[e["index"]]
                angle = math.radians(point[3])
                side = np.array([-math.sin(angle), math.cos(angle)])
                offsets = {u: (np.array([x, y]) - point[:2]) @ side for u, x, y, _ in samples}
                clear = actions.get(resume)
                check(
                    clear in offsets
                    and offsets[clear] < -2
                    and max(offsets.values()) > 4
                    and all(offset < -2 for u, offset in offsets.items() if u >= clear),
                    "crossing_clear",
                )
            release = actions.get(resume)
            if kind == "vehicle":
                check(
                    release is not None and removed is not None and release >= removed,
                    "vehicle_release",
                )
            check(trip.entrance == "bay" and s["returned_at"] is None, "retain_contract")
        if release is not None and stop is not None:
            check(
                stop[0] <= release
                and all(r[3] < 0.05 for r in active if stop[0] <= r[0] <= release)
                and all(r[8] == 0 for r in active if t < r[0] < release),
                "continuous_wait",
            )
        completed = s["state"] == "COMPLETE" and s["dropped"]
        if completed:
            route = np.array(data["paths"][trip.entrance])
            check(
                s["t"] <= trip.drop_by
                and len(rows) >= 21
                and all(r[3] < 0.05 and abs(len(route) - 1 - r[6]) < 0.65 for r in rows[-21:]),
                "dwell",
            )
            if trip.entrance == "bay":
                check(
                    s["bay_verified"]
                    and all(
                        inside_bay(route, np.array(r[1:3]), math.radians(r[10]), body)
                        for r in rows[-21:]
                    ),
                    "bay",
                )
        else:
            check(
                not s["dropped"] and s["state"] == "ASSISTANCE" and rows[-1][3] < 0.05, "incomplete"
            )
        return dict(
            case=s["case"],
            at=t,
            progress=round(progress * 100, 2),
            speed=round(row(t)[3], 3),
            stop_s=round(stop[0] - t, 2) if stop is not None else None,
            stop_m=round(stop[6] - row(t)[6], 3) if stop is not None else None,
            released=release,
            returned=s["returned_at"],
            margin_m=round(margin, 3) if margin is not None else None,
            contact_count=len(s["contacts"]),
            target=s["entrance"],
            end=s["t"],
            state=s["state"],
            issues=" ".join(failures),
            **evidence,
        )

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("batch", type=Path)
        parser.add_argument("--partial", action="store_true")
        args = parser.parse_args()
        jobs = json.loads((args.batch / "protocol.json").read_text())
        results = []
        for job in jobs:
            case = args.batch / job["case"]
            if args.partial and not (case / "result.json").exists():
                continue
            results.append(audit(case, job))
        if not results:
            raise SystemExit("No completed runs")
        with (args.batch / "audit.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        expected = {
            f"{k}_{x}"
            for k in ("change", "merge", "vehicle", "pedestrian")
            for x in (10, 30, 60, 90)
        }
        if all(j["incident"] == "flow" for j in jobs):
            expected = {"slow", "medium", "fast", "closing", "short"}
            if any(j.get("rolling") for j in jobs):
                if not all(j.get("rolling") for j in jobs):
                    raise SystemExit("Mixed merge policies")
                expected.update(("queued", "convoy"))
        print(
            f"{len(results)} reviewed, {sum(r['state'] == 'COMPLETE' for r in results)} completed"
        )
        if not args.partial and (
            len(results) != len(expected) or {r["case"] for r in results} != expected
        ):
            raise SystemExit("Incomplete test matrix")
        for r in results:
            if r["issues"]:
                print(r["case"], r["issues"])
        if any(r["issues"] for r in results):
            raise SystemExit(1)

    if __name__ == "__main__":
        main()
