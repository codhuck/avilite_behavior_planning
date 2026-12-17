"""Check the pairing, recoveries and command bounds from CARLA trial logs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from audit_multi_crossing import evidence_type, match, model, score
    from audit_sensor_crossing import geometry, scene, verify
    from check_correction_review import read, save
    from check_traffic_recovery import manifest, matrix, split_candidate, suite

    def samples(folder, c, rows, sample_times=None, detector=model.detect):
        expected = (
            {"start": 2.0, "middle": 6.0, "end": 12.0}
            if c.revised and c.layout in {"pull", "long-screen", "buses", "cars"}
            else {}
        )
        if sample_times is not None:
            expected = sample_times(c)
        first = next((r for r in rows if split_candidate(r)), None)
        if sample_times is None and expected and first:
            expected["split"] = first["time"]
        verify({p.stem for p in folder.glob("*.npz")} == set(expected), "Missing raw pair")
        path = geometry(c)
        gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
        frames = {r["frame"]: r for r in rows}
        for sample in expected:
            with np.load(folder / (sample + ".npz"), allow_pickle=False) as f:
                r = frames[int(f["frame"])]
                verify(abs(r["time"] - expected[sample]) < 1e-6, "Wrong sample time")
                verify(abs(float(f["stamp"]) - r["sensor_stamp"]) < 1e-6, "Mismatched sample")
                ev = gate.measure(f["bgr"], f["inverse"], f["cloud"], f["mount"])
                verify(all(r[k] == v for k, v in asdict(ev).items()), "Evidence mismatch")
                det = detector(f["cloud"], f["mount"], gate, c.layout == "pull")
                verify([asdict(d) for d in det] == r["detections"], "Detection mismatch")
        return len(expected)

    def replay(c, rows, follow=None, crossing_limit=None, memory=None):
        if memory is None:
            memory = suite.ScreenMemory(resolve_fragments=c.stable)
        tracker = model.LaneTracker()
        if follow is None:
            follow = suite.GapPolicy()
        guard = scene.CrossingGuard()
        limited = 0
        for i, r in enumerate(rows):
            verify(
                r["frame"] == rows[0]["frame"] + i
                and abs(r["time"] - (i + 1) * 0.05) < 1e-5
                and abs(r["sensor_stamp"] - rows[0]["sensor_stamp"] - i * 0.05) < 0.001,
                "Discontinuous stream",
            )
            stamp = r["sensor_stamp"]
            u = r["ego_u"]
            detections = [model.Detection(**d) for d in r["detections"]]
            if c.revised and c.layout != "pull":
                tracks = memory.step(stamp, detections, u, r["ego_v"])
                verify(
                    memory.recovered == r["recovered"]
                    and sorted(memory.unresolved) == r["unresolved"],
                    "Identity mismatch",
                )
            else:
                tracks = tracker.step(stamp, detections)
            verify(tracks == r["tracks"], "Tracker mismatch")
            verify(len({t["id"] for t in tracks}) == len(tracks), "Duplicate identity")
            if c.revised and c.layout == "pull":
                if hasattr(follow, "ego_v"):
                    follow.ego_v = r["ego_v"]
                choice = follow.step(tracks, u, r["observed_speed"], c.side)
                if "separated" in r:
                    verify(
                        r["separated"] == getattr(follow, "separated", False), "Separation mismatch"
                    )
                veto = list(choice.veto)
                limit = choice.limit
                ceiling = choice.ceiling if c.stable else limit
            else:
                veto = sorted(
                    memory.unresolved
                    | {t["id"] for t in tracks if model.conflict(t, u, c.side, c.layout == "pull")}
                )
                limit = ceiling = crossing_limit(tracks, u) if crossing_limit else None
            if c.revised and (c.layout == "pull" or crossing_limit is not None):
                verify(limit == r["limit"], "Speed bound mismatch")
                f = r["filter"]
                active = limit is not None and (c.stable or limit < 3.0)
                if active and not f:
                    # A skill handover resets the last command while stationary.
                    if r["sent_accel"] is None:
                        verify(
                            i and r["action"] != rows[i - 1]["action"] and r["speed"] < 0.05,
                            "Missing handover",
                        )
                    else:
                        verify(r["sent_accel"] <= 0, "Missing limiter")
                if f:
                    verify(
                        active and f["bound"] == max(-5.0, 2 * (ceiling - f["speed"])),
                        "Wrong bound",
                    )
                    verify(
                        min(f["request"], f["bound"]) == f["output"] == r["sent_accel"],
                        "Command bypassed",
                    )
                    limited += int(f["request"] > f["output"] and limit > 0)
            verify(sorted(r["veto"]) == veto and bool(veto) == r["track"], "Conflict mismatch")
            hold = guard.update(r["frame"], evidence_type(r["camera"], r["lidar"]), bool(veto))
            verify(hold == r["hold"] and guard.reason == r["guard"], "Guard mismatch")
        return limited

    def dropout(rows):
        # The first bus pass starts before 4 s. Limit scoring to the
        # crossing approach so later out-of-range losses do not count.
        span = [r for r in rows if 2.0 <= r["time"] <= 15.0]
        visible = [any(d["lane"] == 4.5 for d in r["detections"]) for r in span]
        intervals = [
            (i, j)
            for i, j in zip(
                [k for k, ok in enumerate(visible) if ok],
                [k for k, ok in enumerate(visible) if ok][1:],
            )
            if j > i + 1
        ]
        verify(bool(intervals), "Missing bounded screen interval")
        i, j = max(intervals, key=lambda pair: pair[1] - pair[0])

        def identity(row):
            far = [t["id"] for t in row["tracks"] if t["lane"] == 4.5 and not t["age"]]
            verify(len(far) == 1, "Ambiguous scoring target")
            actors = match(row["tracks"], row["labels"])
            ids = [k for k, (track, _) in actors.items() if track == far[0]]
            verify(len(ids) == 1, "Missing target label")
            return far[0], ids[0]

        left, prior_actor = identity(span[i])
        right, actor = identity(span[j])
        verify(prior_actor == actor, "Different actor after occlusion")
        return dict(
            actor=actor,
            last_visible_s=round(span[i]["time"], 2),
            return_s=round(span[j]["time"], 2),
            gap_s=round((j - i - 1) * 0.05, 2),
            before=left,
            after=right,
            same_id=left == right,
            held_in_gap=all(r["hold"] for r in span[i + 1 : j]),
            peak_gap_speed=round(max(abs(r["speed"]) for r in span[i + 1 : j]), 4),
            reacquired=right in span[j].get("recovered", []),
            no_track_frames=sum(
                not any(t["lane"] == 4.5 for t in r["tracks"]) for r in span[i + 1 : j]
            ),
        )

    def following(rows, departure):
        """Measure response after lead departure and speed loss before the finish zone."""
        run = [r for r in rows if r["time"] >= departure - 1e-6]
        start = next((r for r in run if r["speed"] > 0.2), None)
        # Both paths finish beyond u=34 m. Exclude the final braking zone.
        loss = sum(
            max(0.0, a["speed"] - b["speed"]) for a, b in zip(run, run[1:]) if b["ego_u"] < 30.0
        )
        return dict(
            response_s=round(start["time"] - departure, 2) if start else None,
            speed_loss_mps=round(loss, 3) if run and run[-1]["ego_u"] >= 30.0 else None,
        )

    def near_lane(rows):
        """Score with withheld actor centres, independently of association IDs."""
        duplicate = veto = dual = visible = both = retained = extra = 0
        for r in rows:
            labels = [a for a in r["labels"] if abs(a["lane"]) < 0.01]
            tracks = [t for t in r["tracks"] if t["lane"] == 0.0]
            buses = [t for t in tracks if t["length"] >= 7]
            if len(labels) == 1 and len(buses) > 1:
                duplicate += 1
                veto += int(r["committed"] and any(t["id"] in r["veto"] for t in buses))
            if len(labels) == 2:
                extra += int(len(tracks) > len(labels))
                observed = [t for t in tracks if not t["age"]]
                dual += int(len(match(observed, labels)) == 2)
                # Compare against the same detections without filtering.
                raw = [dict(d, id=i) for i, d in enumerate(r["detections"]) if d["lane"] == 0.0]
                if len(match(raw, labels)) == 2:
                    visible += 1
                    both += int(len(match(observed, labels)) == 2)
                    retained += int(len(match(tracks, labels)) == 2)
        return dict(
            duplicate_bus_frames=duplicate,
            veto_frames=veto,
            dual_frames=dual,
            dual_visible=visible,
            dual_retained=both,
            dual_with_predictions=retained,
            surplus_tracks=extra,
        )

    def audit(
        root,
        c,
        *,
        follow=None,
        crossing_limit=None,
        sample_times=None,
        detector=model.detect,
        memory=None,
    ):
        folder = root / c.name
        run = read(folder / "drive.json")
        rows = run["telemetry"]
        verify(run["case"] == asdict(c) and rows, "Case mismatch")
        last = rows[-1]
        overlap = any(r["collision"] for r in rows)
        sensor = bool(run["collision_events"]) or any(r["contacts"] for r in rows)
        verify(
            len(rows) == 900
            or last["state"] in {"BLOCKED", "CANCELLED", "COMPLETE"}
            or overlap
            or sensor,
            "Partial trace",
        )
        result = dict(
            name=c.name,
            elapsed=round(last["time"], 2),
            finish=last["state"] == "COMPLETE",
            held=len(rows) == 900 and last["speed"] < 0.05 and last["action"] == "yield",
            overlap=overlap,
            contact=sensor,
            outside=any(r["outside"] for r in rows),
            clearance=round(min(r["gap"] for r in rows if "gap" in r), 3),
            stopped_s=round(0.05 * sum(r["speed"] < 0.05 for r in rows), 2),
            limited=replay(c, rows, follow, crossing_limit, memory),
            frames=len(rows),
            samples=samples(folder, c, rows, sample_times, detector),
            **score(rows),
        )
        if c.layout in {"long-screen", "blocked"}:
            result.update(dropout(rows))
        if c.layout == "pull":
            result.update(following(rows, c.departure))
        else:
            result.update(near_lane(rows))
        return result, rows

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        meta = read(root / "manifest.json")
        stability = meta["stability"]
        verify(meta == manifest(stability), "Source or matrix changed")
        results = []
        paired = {}
        controls = None
        for c in matrix(stability):
            data, rows = audit(root, c)
            results.append(data)
            if not c.revised or (stability and not c.stable):
                controls = rows
                continue
            verify(
                controls is not None
                and all(a["labels"] == b["labels"] for a, b in zip(controls, rows)),
                "Actor mismatch",
            )
            paired[c.name[:-4]] = min(len(controls), len(rows))
            controls = None
        verify(len(paired) * 2 == len(results), "Unpaired data")
        with (root / "results.csv").open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
            w.writeheader()
            w.writerows(results)
        save(
            root / "audit.json",
            dict(
                paired_frames=paired,
                results=results,
                frames=sum(r["frames"] for r in results),
                samples=sum(r["samples"] for r in results),
            ),
        )
        print(len(paired), "matched pairs reconciled")

    if __name__ == "__main__":
        main()
