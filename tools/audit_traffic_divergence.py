"""Score separation, side coverage and deadline feasibility without exposing labels to AVLite."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    from pathlib import Path

    import numpy as np
    from audit_traffic_recovery import audit, geometry, scene, verify
    from audit_traffic_reserve import DEADLINE, TOLERANCE, deadline, recovery, reentry
    from check_traffic_divergence import manifest, read, sample_times, save, suite
    from check_traffic_reserve import suite as reserve
    from shapely.geometry import LineString, Point, box

    def make_policy(c):
        path = geometry(c)
        gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
        return suite.RouteFollowing(path, gate)

    def bound(c, rows):
        """Conditional lower bound at the 25 m lead milestone on the shallow bend.

        Until this point, following requires 5 m projected centre spacing.
        Allow 0.5 m slack for longitudinal error and discretization. The
        certificate is conditional on the route tube and spacing, both
        checked against the trace. A faster arrival may need another route.
        """
        if c.layout != "pull" or c.variant != 1:
            return {}
        policy = make_policy(c)
        uv = policy.uv

        def travel(t):
            return recovery.travel(t - c.departure, c.cruise, c.pause)

        if travel(DEADLINE) < 25:
            return {}
        # Use the last tick before the milestone. Check that even with
        # a half-metre overestimate no separation can yet be certified.
        stamp = max(i / 20 for i in range(481) if travel(i / 20) <= 25)
        lane = c.side * 3.25
        rear = 25.5 - 2
        tube = 0.5 + policy.padding
        margin = math.hypot(2, 1) + tube + 1
        distance = np.hypot(
            np.maximum(0, rear - uv[:, 0]), np.maximum(0, abs(uv[:, 1] - lane) - 1.1)
        )
        if distance.min() > margin:
            return {}
        prefix = [r for r in rows if r["time"] <= stamp + 1e-6]
        verify(prefix and prefix[-1]["time"] >= stamp - 1e-6, "Missing deadline checkpoint")
        valid = True
        for r in prefix:
            u, v = r["ego_u"], r["ego_v"]
            if np.hypot(uv[:, 0] - u, uv[:, 1] - v).min() > tube or r["separated"]:
                valid = False
            leaders = [a for a in r["labels"] if a["actor"] == 3]
            if leaders and leaders[0]["position"] - u < 4.5:
                valid = False
        # Allow every point in that tube, a direct chord to the goal and
        # zero time to accelerate or stop. Account for the finish radius.
        candidate = uv[uv[:, 0] <= 25 - 4.5 + tube]
        remaining = max(
            0.0, float(np.min(np.linalg.norm(candidate - uv[-1], axis=1))) - tube - TOLERANCE
        )
        # ego_u and ego_v come from the scan preceding the control step.
        measured_at = stamp - 0.05
        earliest = measured_at + remaining / c.speed
        return dict(
            checkpoint=round(measured_at, 2),
            conditions_met=bool(valid),
            earliest_in_corridor=round(earliest, 3),
            misses_in_corridor=bool(valid and earliest > DEADLINE + 1e-6),
        )

    def release_margin(c, rows):
        """Independently check the continuous line against withheld actor centres."""
        path = make_policy(c).uv
        line = LineString(path)
        rear = math.inf
        for r in rows:
            leaders = [a for a in r["labels"] if a["actor"] == 3]
            verify(len(leaders) == 1, "Missing reference lead")
            leader = leaders[0]
            verify(abs(leader["lane"] - c.side * 3.25) < 1e-5, "Unexpected lane")
            verify(line.distance(Point(r["ego_u"], r["ego_v"])) <= 0.5, "Outside separation tube")
            rear = min(rear, leader["position"] - 2)
        lane = c.side * 3.25
        corridor = box(rear, lane - 1.1, max(rear, line.bounds[2]) + 1, lane + 1.1)
        margin = line.distance(corridor) - math.hypot(2, 1) - 0.5
        verify(margin >= 1.0, "Release without reference clearance")
        return round(margin, 3)

    def first_miss(goal, rows, speed):
        """First observable deadline miss even with a direct, full-speed finish."""
        for r in rows:
            if r["time"] > DEADLINE + 1e-6:
                break
            distance = max(0.0, math.dist(goal, (r["x"], r["y"])) - TOLERANCE)
            if r["time"] + distance / speed > DEADLINE + 1e-6:
                return round(r["time"], 2)
        return None

    def evaluate(root, c):
        options = dict(sample_times=sample_times)
        if c.layout == "pull":
            options["follow"] = make_policy(c) if c.updated else reserve.StagedApproach()
        else:
            options["crossing_limit"] = suite.crossing_ceiling
            if c.updated:
                options.update(detector=suite.detect_faces, memory=suite.SideMemory())
        data, rows = audit(root, c, **options)
        timing = deadline(c, rows)
        data["miss_known_s"] = first_miss(geometry(c)[-1], rows, c.speed)
        # The earlier permanent-following bound no longer applies after separation.
        data.update(
            {
                k: timing[k]
                for k in ("by_24", "last_stop_s", "earliest_s", "peak_speed", "too_late_from_stop")
            }
        )
        data["by_24"] &= not data["contact"]
        if c.layout == "pull":
            data.update(bound(c, rows))
            clear = [r for r in rows if r["separated"]]
            if clear:
                data.update(
                    reference_margin=release_margin(c, clear),
                    released_s=round(clear[0]["time"], 2),
                    released_min_gap=round(min(r["gap"] for r in clear), 3),
                    post_release_veto=sum(
                        bool(r["veto"]) for r in rows if r["time"] >= clear[0]["time"]
                    ),
                )
        elif c.crossing_speed:
            data.update(reentry(rows, c.reversal, True))
        else:
            side = [r for r in rows if -1.5 < r["ego_u"] < 2]
            observed = [
                r for r in side if any(t["lane"] == 0 and not t["age"] for t in r["tracks"])
            ]
            ids = {t["id"] for r in side for t in r["tracks"] if t["lane"] == 0}
            data.update(
                side_frames=len(side),
                side_missing=len(side) - len(observed),
                side_ids=len(ids),
                side_veto=sum(bool(r["veto"]) for r in side),
                side_stopped=sum(r["speed"] < 0.05 for r in side),
            )
        return data, rows

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        verify(read(root / "manifest.json") == manifest(), "Source or matrix changed")
        results = []
        paired = {}
        control = None
        for c in suite.cases():
            item, rows = evaluate(root, c)
            results.append(item)
            if not c.updated:
                control = rows
                continue
            verify(
                control and all(a["labels"] == b["labels"] for a, b in zip(control, rows)),
                "Traffic mismatch",
            )
            paired[c.name[:-4]] = min(len(control), len(rows))
            control = None
        verify(len(paired) * 2 == len(results), "Unmatched trials")
        with (root / "results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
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
        print(len(paired), "pairs checked")

    if __name__ == "__main__":
        main()
