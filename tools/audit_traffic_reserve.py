"""Replay the paired sensor trials and check conditional deadline bounds offline."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    from pathlib import Path

    import numpy as np
    from audit_multi_crossing import reentry
    from audit_traffic_recovery import audit, geometry, verify
    from check_traffic_recovery import read, save
    from check_traffic_recovery import suite as recovery
    from check_traffic_reserve import manifest, sample_times, suite

    DEADLINE = 24.0
    TOLERANCE = 0.8

    def deadline(c, rows):
        """Optimistic geometry only. A positive slack does not guarantee arrival."""
        path = geometry(c)
        goal = path[-1]
        final = rows[-1]
        finished = final["state"] == "COMPLETE"
        verify(
            not finished or math.dist(goal, (final["x"], final["y"])) <= TOLERANCE,
            "Unexpected finish radius",
        )
        last_stop = next(
            (r for r in reversed(rows) if r["time"] <= DEADLINE + 1e-6 and abs(r["speed"]) < 0.05),
            None,
        )
        bound = None
        if last_stop:
            distance = max(0, math.dist(goal, (last_stop["x"], last_stop["y"])) - TOLERANCE)
            bound = last_stop["time"] + distance / c.speed
        result = dict(
            by_24=finished
            and final["time"] <= DEADLINE + 1e-6
            and not any(r["collision"] or r["contacts"] or r["outside"] for r in rows),
            last_stop_s=round(last_stop["time"], 2) if last_stop else None,
            earliest_s=round(bound, 3) if bound is not None else None,
            too_late_from_stop=bound is not None and bound > DEADLINE + 1e-6,
            peak_speed=round(max(r["speed"] for r in rows), 3),
        )
        if c.layout == "pull":
            # This is conditional on retaining longitudinal following on the
            # original tangent even as the ego path curves away. Actor 3 is
            # 4 m long. Use zero uncertainty and instantaneous acceleration.
            axis = path[49] - path[47]
            goal_u = float((goal - path[48]) @ (axis / np.linalg.norm(axis))) - TOLERANCE
            lead_u = recovery.travel(DEADLINE - c.departure, c.cruise, c.pause)
            deficit = goal_u + 2.0 + 2.0 + 1.0 - lead_u
            progress = next((r for r in rows if r["time"] >= 2.0 and r["speed"] > 0.2), None)
            result.update(
                approach_s=round(progress["time"], 2) if progress else None,
                lead_at_24=round(lead_u, 3),
                required_lead=round(goal_u + 5.0, 3),
                shortfall_m=round(max(0, deficit), 3),
                too_late_if_following=deficit > 1e-6,
            )
        return result

    def evaluate(root, case):
        options = dict(sample_times=sample_times)
        if case.reserve:
            if case.layout == "pull":
                options["follow"] = suite.StagedApproach()
            else:
                options["crossing_limit"] = suite.crossing_ceiling
        data, rows = audit(root, case, **options)
        data.update(deadline(case, rows))
        data["by_24"] &= not data["contact"]
        if case.layout == "late" and case.crossing_speed:
            data.update(reentry(rows, case.reversal, True))
            data["return_clearance"] = round(
                min(r["gap"] for r in rows if r["time"] >= case.reversal - 1e-6), 3
            )
            data["return_speed"] = case.crossing_speed
            data["reversal"] = case.reversal
        if case.layout == "pull" and case.departure > 45:
            data["max_u"] = round(max(r["ego_u"] for r in rows), 3)
        return data, rows

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        verify(read(root / "manifest.json") == manifest(), "Source or matrix changed")
        results = []
        paired = {}
        controls = None
        for c in suite.cases():
            data, rows = evaluate(root, c)
            results.append(data)
            if not c.reserve:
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
