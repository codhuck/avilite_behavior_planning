"""Replay tracking and score synchronized CARLA traffic trials against withheld labels."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import importlib
    import math
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from audit_sensor_crossing import geometry, scene, verify
    from check_correction_review import ROOT, plugin, read, save, sha
    from check_multi_crossing import cases
    from scipy.optimize import linear_sum_assignment

    model = importlib.import_module(plugin.__name__ + ".perception.crossing_tracks")

    def samples(folder, case, run):
        path = geometry(case)
        gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
        rows = {r["frame"]: r for r in run["telemetry"]}
        expected = []
        if case.tracking and case.side == 1:
            if case.layout == "screen":
                expected = ["before", "hidden", "after"]
            elif case.layout == "late":
                expected = ["veto", "patch", "hold"]
            elif case.layout in ("return", "pull"):
                expected = ["6", "9", "13"]
        verify(sorted(run["samples"]) == sorted(expected), "Incomplete raw samples")
        for name in expected:
            with np.load(folder / (name + ".npz"), allow_pickle=False) as raw:
                r = rows[int(raw["frame"])]
                verify(abs(float(raw["stamp"]) - r["sensor_stamp"]) < 1e-6, "Sample out of sync")
                ev = gate.measure(raw["bgr"], raw["inverse"], raw["cloud"], raw["mount"])
                verify(all(r[k] == v for k, v in asdict(ev).items()), "Evidence changed")
                det = model.detect(raw["cloud"], raw["mount"], gate, case.layout == "pull")
                verify([asdict(d) for d in det] == r["detections"], "Cluster mismatch")
        return len(expected)

    def match(tracks, labels):
        # Same survey lane, centre distance at most half a passenger car.
        costs = np.full((len(tracks), len(labels)), 1e6)
        for i, t in enumerate(tracks):
            for j, a in enumerate(labels):
                delta = abs(t["position"] - a["position"])
                if abs(t["lane"] - a["lane"]) < 0.01 and delta <= 2.0:
                    costs[i, j] = delta
        return {
            labels[j]["actor"]: (tracks[i]["id"], float(costs[i, j]))
            for i, j in zip(*linear_sum_assignment(costs))
            if costs[i, j] < 1e6
        }

    def score(rows):
        previous = {}
        switches = missed = extra = labels = 0
        errors = []
        for r in rows:
            confirmed = [t for t in r["tracks"] if t["hits"] >= 3]
            found = match(confirmed, r["labels"])
            missed += len(r["labels"]) - len(found)
            labels += len(r["labels"])
            extra += len(confirmed) - len(found)
            for key, (identity, error) in found.items():
                switches += int(previous.get(key, identity) != identity)
                previous[key] = identity
                errors.append(error)
        return dict(
            labels=labels,
            matched=len(errors),
            missed=missed,
            extra=extra,
            switches=switches,
            mae_m=round(float(np.mean(errors)), 3) if errors else None,
        )

    def screen(rows):
        # Only the interval when the near bus passes the far lane.
        span = [r for r in rows if 2 <= r["time"] <= 8]
        missing = [
            i for i, r in enumerate(span) if not any(d["lane"] == 4.5 for d in r["detections"])
        ]
        verify(missing and min(missing) > 0 and max(missing) < len(span) - 1, "No bounded dropout")
        i, j = min(missing), max(missing)
        verify(len(missing) == j - i + 1, "Fragmented dropout")
        ids = []
        for r in span[i - 1 : j + 2]:
            far = [t for t in r["tracks"] if t["lane"] == 4.5]
            ids.append(far[0]["id"] if len(far) == 1 else None)
        return dict(
            hidden_s=round(len(missing) * 0.05, 2),
            retained=bool(ids[0] and len(set(ids)) == 1),
            target_veto_during_gap=all(ids[0] in r["veto"] for r in span[i : j + 1]),
            held_during_gap=all(r["hold"] for r in span[i : j + 1]),
        )

    def reentry(rows, turn, tracking):
        def first(start, test):
            return next((r for r in rows if r["time"] >= start - 1e-6 and test(r)), None)

        def stamp(r):
            return round(r["time"], 2) if r is not None else None

        revoked = first(
            turn,
            lambda r: (
                bool(r["veto"])
                if tracking
                else (r["lidar"] == "occupied" if r["committed"] else r["hold"])
            ),
        )
        stop = first(turn, lambda r: r["speed"] < 0.05)
        restart = first(stop["time"], lambda r: r["speed"] > 0.2) if stop else None
        moved = any(7.0 < r["time"] < turn and r["speed"] > 1.0 for r in rows)
        return dict(
            moving_before_return=moved,
            revoked=stamp(revoked),
            cancel=stamp(first(turn, lambda r: r["state"] == "CANCELLING")),
            stopped=stamp(stop),
            resumed=stamp(restart),
            committed_at_veto=revoked["committed"] if revoked else None,
            patch_occupied=stamp(first(turn, lambda r: r["lidar"] == "occupied")),
        )

    def audit(folder, case):
        run = read(folder / "drive.json")
        rows = run["telemetry"]
        verify(
            run["case"] == asdict(case) and len(rows) == run["frames"] and rows, "Incomplete case"
        )
        verify(
            run["elapsed"] == rows[-1]["time"] and run["state"] == rows[-1]["state"],
            "Wrong final state",
        )
        tracker = model.LaneTracker()
        guard = scene.CrossingGuard()
        for index, r in enumerate(rows):
            verify(
                r["frame"] == rows[0]["frame"] + index
                and abs(r["sensor_stamp"] - rows[0]["sensor_stamp"] - 0.05 * index) < 0.001
                and abs(r["time"] - 0.05 * (index + 1)) < 1e-5,
                "Time mismatch",
            )
            tracks = tracker.step(
                r["sensor_stamp"], [model.Detection(**d) for d in r["detections"]]
            )
            verify(tracks == r["tracks"], "Track replay mismatch")
            veto = [
                t["id"]
                for t in tracks
                if model.conflict(t, r["ego_u"], case.side, case.layout == "pull")
            ]
            verify(veto == r["veto"], "Veto replay mismatch")
            active = bool(veto) if case.tracking else r["lidar"] == "occupied"
            evidence = evidence_type(r["camera"], r["lidar"])
            hold = guard.update(r["frame"], evidence, active)
            verify(
                hold == r["hold"] and guard.reason == r["guard"] and r["track"] == active,
                "Guard replay mismatch",
            )
        gap = min((r["gap"] for r in rows if "gap" in r), default=None)
        verify(
            run["gap"] == gap and run["outside"] == any(r["outside"] for r in rows),
            "Geometry mismatch",
        )
        overlap = any(r["collision"] for r in rows)
        sensor = bool(run["collision_events"]) or any(r["contacts"] for r in rows)
        verify(run["contact"] == (sensor or overlap), "Inconsistent contact")
        complete = run["state"] == "COMPLETE"
        held = bool(
            len(rows) == 900
            and not complete
            and rows[-1]["speed"] < 0.05
            and rows[-1]["action"] == "yield"
        )
        result = dict(
            name=case.name,
            frames=len(rows),
            samples=samples(folder, case, run),
            elapsed=round(run["elapsed"], 2),
            complete=complete,
            within24=complete and run["elapsed"] <= 24.00001,
            held=held,
            contact=run["contact"],
            overlap=overlap,
            sensor_contact=sensor,
            outside=run["outside"],
            gap_m=round(gap, 3) if gap is not None else None,
            **score(rows),
        )
        if case.layout in ("screen", "blocked"):
            result.update(screen(rows))
        if case.layout in ("return", "late"):
            result.update(reentry(rows, 11.0 if case.layout == "late" else 8.5, case.tracking))
        return result

    evidence_type = importlib.import_module(
        plugin.__name__ + ".perception.crossing_evidence"
    ).Evidence

    def paired(root, case):
        # The ego can change speed. Compare scripted traffic at equal ticks
        # up to the first termination, without assuming equal sensor views.
        a = read(root / case.name / "drive.json")["telemetry"]
        b = read(root / (case.name + "-patch") / "drive.json")["telemetry"]
        for left, right in zip(a, b):
            verify(left["labels"] == right["labels"], "Traffic differs in " + case.name)
        return min(len(a), len(b))

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root", type=Path)
        root = parser.parse_args().root
        meta = read(root / "manifest.json")
        verify(meta["cases"] == [asdict(c) for c in cases()], "Expected the full traffic suite")
        for file, digest in meta["files"].items():
            verify(sha(ROOT / file) == digest, "Source changed: " + file)
        results = [audit(root / c.name, c) for c in cases()]
        common = {c.name: paired(root, c) for c in cases() if c.side == 1 and c.tracking}
        with (root / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in results for k in r))
            )
            writer.writeheader()
            writer.writerows(results)
        save(
            root / "audit.json",
            dict(
                cases=results,
                common_frames=common,
                frames=sum(r["frames"] for r in results),
                samples=sum(r["samples"] for r in results),
            ),
        )
        print(len(results), "drives reconciled")

    if __name__ == "__main__":
        main()
