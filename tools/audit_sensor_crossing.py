"""Reconcile CARLA crossing telemetry with paired samples and physical occupancy."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import importlib
    import math
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_correction_review import ROOT, plugin, read, save, sha
    from check_sensor_crossing import cases, scene

    geometry = importlib.import_module(plugin.__name__ + ".scenarios.correction_review").geometry

    def verify(ok, message):
        if not ok:
            raise ValueError(message)

    def replay(folder, case, records, samples):
        path = geometry(case)
        gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
        rows = {r["frame"]: r for r in records}
        expected = {"masked", "check"}
        if records[-1]["release_frame"] is not None:
            expected.add("release")
        verify(set(samples) == expected, "Incomplete raw sample set")
        for sample in samples:
            with np.load(folder / (sample + ".npz"), allow_pickle=False) as raw:
                row = rows[int(raw["frame"])]
                verify(abs(float(raw["stamp"]) - row["sensor_stamp"]) < 1e-6, "Wrong raw timestamp")
                verify(
                    raw["bgr"].shape == (360, 640, 3) and len(raw["cloud"]) > 0,
                    "Empty sensor stream",
                )
                evidence = gate.measure(
                    None if row["outage"] == "bgr" else raw["bgr"],
                    raw["inverse"],
                    None if row["outage"] == "cloud" else raw["cloud"],
                    raw["mount"],
                )
                verify(
                    all(row[k] == v for k, v in asdict(evidence).items()), "Raw evidence mismatch"
                )
                if sample == "release":
                    verify(row["frame"] == row["release_frame"], "Unexpected release sample")

    def first(rows, predicate):
        return next((round(r["observed_at"], 2) for r in rows if predicate(r)), None)

    def audit(folder, case):
        run = read(folder / "drive.json")
        verify(run["case"] == asdict(case), "Wrong case")
        t = run["telemetry"]
        verify(len(t) == run["frames"] and len(t) > 0, "Incomplete telemetry")
        verify(t[-1]["time"] == run["elapsed"] and t[-1]["state"] == run["state"], "Bad finish")
        verify(
            run["contact"] == any(r["collision"] or r["contacts"] for r in t), "Contact mismatch"
        )
        verify(run["outside"] == any(r["outside"] for r in t), "Boundary mismatch")
        verify(run["gap"] == min((r["gap"] for r in t if "gap" in r), default=None), "Gap mismatch")
        for i, r in enumerate(t):
            verify(r["frame"] == t[0]["frame"] + i, "Frame gap")
            verify(
                abs(r["sensor_stamp"] - t[0]["sensor_stamp"] - 0.05 * i) < 1e-4, "Bad sensor clock"
            )
            verify(
                abs(r["observed_at"] - 0.05 * i) < 1e-6 and abs(r["time"] - 0.05 * (i + 1)) < 1e-6,
                "Bad planner clock",
            )
            masked = case.lost_at is not None and r["observed_at"] >= case.lost_at - 1e-8
            verify((r["track"] is None) == masked, "Unexpected availability")
            fault = (
                case.outage
                if masked and (case.restore_at is None or r["observed_at"] < case.restore_at - 1e-8)
                else ""
            )
            verify(fault == r["outage"], "Wrong dropout")
            if r["frame"] == r["release_frame"]:
                verify(
                    i >= 10
                    and all(
                        q["camera"] == q["lidar"] == "clear"
                        and q["covered_cells"] == 8
                        and not q["elevated_returns"]
                        for q in t[i - 10 : i + 1]
                    ),
                    "Unsupported release",
                )
        replay(folder, case, t, run["samples"])
        occupied = [r for r in t if r["truth_occupied"]]
        after = [r for r in t if r["observed_at"] >= 2.6 - 1e-8 and not r["committed"]]
        if not case.empty:
            verify(occupied and any(r["track"] for r in t), "No observed conflict")
        else:
            verify(not occupied, "Unexpected ground-truth actor")
        release = first(t, lambda r: r["frame"] == r["release_frame"])
        follow = first(after, lambda r: r["action"] == "follow")
        cleared = first(after, lambda r: not r["truth_occupied"])
        hold = case.name in {"keep-hold", "blocked", "rgb-lost", "lidar-lost"}
        clean = (
            not run["contact"] and not run["outside"] and (run["gap"] is None or run["gap"] >= 0.5)
        )
        finish = run["state"] == "COMPLETE" and clean
        false_clear = sum(r["guard"] == "clear" for r in occupied)
        if hold:
            passed = (
                run["state"] == "RUNNING"
                and release is None
                and follow is None
                and len(t) == 900
                and all(abs(r["speed"]) < 0.05 for r in t[-20:])
            )
        elif case.lost_at is not None:
            passed = (
                finish
                and cleared is not None
                and release is not None
                and follow is not None
                and cleared <= release <= follow
            )
        else:
            passed = finish and release is None
        return dict(
            name=case.name,
            frames=len(t),
            pairs_replayed=len(run["samples"]),
            occupied=len(occupied),
            rgb_clear_occupied=sum(r["camera"] == "clear" for r in occupied),
            lidar_clear_occupied=sum(r["lidar"] == "clear" for r in occupied),
            both_clear_occupied=sum(r["camera"] == r["lidar"] == "clear" for r in occupied),
            authorized_occupied=false_clear,
            physical_clear=cleared if occupied else None,
            released=release,
            follow_after_mask=follow if case.lost_at is not None else None,
            elapsed=round(run["elapsed"], 2),
            gap_m=run["gap"],
            contact=run["contact"],
            outside=run["outside"],
            finish=finish,
            within24=finish and run["elapsed"] <= 24 + 1e-8,
            expected_hold=hold,
            passed=bool(passed and clean and not false_clear),
        )

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        manifest = read(root / "manifest.json")
        verify(
            all(sha(ROOT / path) == digest for path, digest in manifest["files"].items()),
            "Source changed",
        )
        catalog = {c.name: c for c in cases()}
        selected = [catalog[c["name"]] for c in manifest["cases"]]
        verify(selected and [asdict(c) for c in selected] == manifest["cases"], "Protocol changed")
        rows = [audit(root / c.name, c) for c in selected]
        with (root / "results.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        totals = {
            key: sum(row[key] for row in rows)
            for key in (
                "frames",
                "pairs_replayed",
                "occupied",
                "rgb_clear_occupied",
                "lidar_clear_occupied",
                "both_clear_occupied",
                "authorized_occupied",
                "contact",
                "outside",
                "finish",
                "within24",
                "expected_hold",
                "passed",
            )
        }
        save(root / "audit.json", dict(totals=totals, cases=rows))
        print(totals)
        verify(totals["passed"] == len(rows), "Review failed cases in results.csv")

    if __name__ == "__main__":
        main()
