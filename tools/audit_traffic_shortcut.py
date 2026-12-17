"""Verify the sensor replay and compute conditional bounds for a stopped route choice."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import math
    from pathlib import Path

    import numpy as np
    from audit_traffic_divergence import (
        audit,
        deadline,
        first_miss,
        geometry,
        make_policy,
        scene,
        verify,
    )
    from check_traffic_shortcut import manifest, read, sample_times, save, suite
    from shapely.geometry import LineString, Point, Polygon, box

    DT = 0.05
    SLACK = 0.2  # Relax centre spacing and grant earlier release by 20 cm.

    def cut_bound(policy, rows, side):
        """A necessary time for this line and following order, not a prediction.

        Offline only. Use the actual lead positions in the pre-control scans.
        Even an optimistic follower must keep the braking envelope until the
        full line can be separated from the lane in six consecutive scans.
        At that instant allow a straight, full-speed chord and instant stop.
        """
        uv = policy.uv * np.array([1, side])
        lateral = np.maximum(0, np.abs(uv[:, 1] - 3.25) - 1.1)
        radius = math.hypot(2, 1) + 0.5 + 1 + policy.padding
        conflict = lateral < radius
        if not conflict.any():
            return {}
        rear = (uv[conflict, 0] + np.sqrt(radius**2 - lateral[conflict] ** 2)).max()
        threshold = float(rear) + 2 - SLACK
        streak = 0
        upper = rows[0]["ego_u"]
        tube = 0.5 + policy.padding
        minimum = math.inf
        for i, r in enumerate(rows):
            actors = [a for a in r["labels"] if a["actor"] == 3]
            if not actors:
                verify(i < 30, "Missing actor after spawn")
                if i:
                    upper += DT * 3
                continue
            verify(len(actors) == 1 and abs(actors[0]["lane"] * side - 3.25) < 1e-6, "Wrong lane")
            lead = actors[0]["position"]
            streak = streak + 1 if lead > threshold else 0
            if streak >= 6:
                break
            verify(not r["separated"], "Earlier release than permitted by the bound")
            # If x is last tick's progress and w is forward displacement
            # per second, x + dt*w + .4*w + w^2/6 <= lead - 5 + slack.
            # This upper envelope is monotone in x. A tick can add at most
            # 15 cm, even if the car accelerates instantaneously.
            gap = lead - 5 + SLACK - upper
            b = 3 * (0.4 + DT)
            upper += DT * min(3, math.sqrt(b * b + 6 * max(0, gap)) - b)
            w = max(0.0, (r["ego_u"] - rows[i - 1]["ego_u"]) / DT)
            minimum = min(minimum, lead - 5 - r["ego_u"] - 0.4 * w - w * w / 6)
            verify(w <= 3 + 1e-5 and minimum >= -SLACK, "Following bound assumption failed")
            verify(r["ego_u"] <= upper + 1e-5, "Recorded progress exceeds upper bound")
        else:
            return {}
        # The scan preceding the earliest release opportunity. Cover every
        # point of the polyline with discs of radius half a sample plus .5 m.
        checkpoint = rows[i - 1]
        pos = [checkpoint["ego_u"], side * checkpoint["ego_v"]]
        verify(LineString(uv).distance(Point(pos)) <= 0.5, "Outside the route tube")
        viable = uv[uv[:, 0] <= upper + tube]
        dx = np.maximum(0, viable[:, 0] - upper)
        vmax = float(np.max(viable[:, 1] + np.sqrt(np.maximum(0, tube**2 - dx**2))))
        remaining = max(0.0, math.hypot(max(0, uv[-1, 0] - upper), max(0, uv[-1, 1] - vmax)) - 0.8)
        stamp = checkpoint["time"] - DT
        return dict(
            checkpoint=round(stamp, 2),
            lead_threshold=round(threshold, 3),
            u_upper=round(upper, 3),
            v_upper=round(vmax, 3),
            braking_surplus=round(minimum, 3),
            earliest=math.floor((stamp + remaining / 3) * 1000) / 1000,
        )

    def passing_window(c, rows, choice):
        """Can we be ahead of the lead at the 11.5 m cross-section?

        The admissible centre interval is deliberately too wide. Two points
        on a 1.38 m inscribed disc (car half-width + 0.5 m edge margin)
        must both be on the pad. Evaluate each whole 50 ms interval with
        both traffic boxes at their most favourable longitudinal separation.
        The result assumes lane-bound traffic and a forward pass.
        """
        path = geometry(c)
        gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
        road = LineString(((path - gate.center) @ gate.axes) * [1, c.side]).buffer(4)
        u = 11.5
        dy = math.sqrt(1.38**2 - 0.4**2)
        floor = road.intersection(box(u + 0.4, -100, 100, 100)).bounds[1] + dy
        top = road.intersection(LineString([(u - 0.4, -100), (u - 0.4, 100)])).bounds[3] - dy
        start = next(r for r in rows if r["time"] >= choice - 1e-6)
        verify(start["body"][1] / 2 + 0.5 >= 1.38, "Different ego width")
        earliest = start["time"] - DT + (u - start["ego_u"]) / 3
        radius = math.hypot(2, 1) + 0.5 + 1
        verify(floor > 3.25 - 1.1 - radius, "Later outside pass requires a separate check")
        examined = 0
        for r, n in zip(rows, rows[1:]):
            if r["time"] < earliest or r["time"] - DT > 24:
                continue
            now = {a["actor"]: a for a in r["labels"]}
            nxt = {a["actor"]: a for a in n["labels"]}
            if min(now[3]["position"], nxt[3]["position"]) > u:
                continue
            examined += 1
            low, high = floor, top
            for actor in (3, 4):
                lane = now[actor]["lane"] * c.side
                verify(abs(nxt[actor]["lane"] * c.side - lane) < 1e-6, "Lateral traffic")
                dx = max(
                    0, abs(now[actor]["position"] - u) - 2, abs(nxt[actor]["position"] - u) - 2
                )
                if dx >= radius:
                    continue
                reach = 1.1 + math.sqrt(radius**2 - dx**2)
                if lane > 0 and lane + reach > high:
                    high = min(high, lane - reach)
                elif lane < 0 and lane - reach < low:
                    low = max(low, lane + reach)
            if low <= high:
                return dict(pass_excluded=False)
        verify(rows[-1]["time"] >= 24, "Missing traffic for pass check")
        return dict(
            pass_excluded=True,
            cut_first_s=round(earliest, 3),
            cut_intervals=examined,
            cut_low=round(floor, 3),
            cut_high=round(top, 3),
        )

    class Replay(suite.BendPolicy):
        """Repeat the stopped decision after the same scan as the live trial."""

        def __init__(self, path, c, rows):
            gate = scene.Crossing(*path[48], math.atan2(*(path[49] - path[47])[::-1]))
            super().__init__(path, gate, c.side, pace=c.mode == "pace")
            self.rows = iter(rows)
            self.selected_at = None

        def step(self, tracks, ego_u, speed, side):
            r = next(self.rows)
            decision = super().step(tracks, ego_u, speed, side)
            if (
                r["action"] == "yield"
                and r["state"] == "RUNNING"
                and not r["hold"]
                and not r["committed"]
                and r["speed"] < 0.05
                and self.request(tracks, side, ego_u, speed, r["time"], 24.0)
            ):
                verify(r["choice"] == "clear", "Choice not admitted")
                self.select()
                self.selected_at = round(r["time"], 2)
            verify(self.inside == r["inside"], "Choice mismatch")
            return decision

    def evaluate(root, c):
        nominal = geometry(c)
        if c.mode == "reference":
            policy = make_policy(c)
        else:
            policy = Replay(nominal, c, read(root / c.name / "drive.json")["telemetry"])
        data, rows = audit(root, c, sample_times=sample_times, follow=policy)
        choice = getattr(policy, "selected_at", None)
        path = nominal if choice is None else policy.alternate
        verify(np.array_equal(nominal[[0, -1]], path[[0, -1]]), "Endpoint changed")
        verify(
            all(r["inside"] == (choice is not None and r["time"] >= choice - 1e-6) for r in rows),
            "Unexpected route",
        )
        timing = deadline(c, rows)
        data = {
            key: data[key]
            for key in (
                "name",
                "elapsed",
                "finish",
                "held",
                "contact",
                "overlap",
                "outside",
                "clearance",
                "frames",
                "samples",
            )
        }
        area = LineString(nominal).buffer(4)
        line = LineString(path)
        border = math.inf
        max_error = 0.0
        for r in rows:
            length, width, angle = r["body"]
            verify(0 < length <= 4 and 0 < width <= 2, "Ego dimensions outside envelope")
            co, si = math.cos(angle), math.sin(angle)
            corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [length / 2, width / 2]
            body = Polygon(corners @ np.array([[co, si], [-si, co]]) + [r["x"], r["y"]])
            verify(area.covers(body), "Outside original footprint")
            border = min(border, body.distance(area.boundary))
            max_error = max(max_error, line.distance(Point(r["x"], r["y"])))
        verify(max_error <= 0.5 and border >= 0.5, "Drivable or tracking margin failed")
        verify(not (data["contact"] or data["overlap"] or data["outside"]), "Unsafe run")
        verify(data["clearance"] >= 1 and max(r["speed"] for r in rows) <= 3, "Clearance or speed")
        data.update(
            peak=timing["peak_speed"],
            by_24=timing["by_24"],
            choice_s=choice,
            length=round(line.length, 3),
            edge_m=round(border, 3),
            error_m=round(max_error, 3),
            miss_known=first_miss(path[-1], rows, 3),
        )
        clear = [r for r in rows if r["separated"]]
        if clear:
            rear = min(
                next(a["position"] for a in r["labels"] if a["actor"] == 3) - 2 for r in clear
            )
            lane = 3.25 * c.side
            strip = box(rear, lane - 1.1, max(rear, 50) + 1, lane + 1.1)
            margin = LineString(policy.uv).distance(strip) - math.hypot(2, 1) - 0.5
            verify(margin >= 1, "Insufficient margin at release")
            data.update(release_s=round(clear[0]["time"], 2), margin=round(margin, 3))
        if c.name.split("-")[0] not in ("waiting", "moving"):
            data.update(cut_bound(policy, rows, c.side))
            if choice is not None:
                data.update(passing_window(c, rows, choice))
        return data, rows

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        verify(read(root / "manifest.json") == manifest(), "Different source or cases")
        results = []
        matched = {}
        for c in suite.cases():
            result, rows = evaluate(root, c)
            results.append(result)
            if c.mode == "reference":
                ref = rows
            else:
                verify(
                    all(a["labels"] == b["labels"] for a, b in zip(rows, ref)), "Different traffic"
                )
                matched[c.name] = min(len(rows), len(ref))
        with (root / "results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
            w.writeheader()
            w.writerows(results)
        save(
            root / "audit.json",
            dict(
                results=results,
                matched=matched,
                frames=sum(r["frames"] for r in results),
                samples=sum(r["samples"] for r in results),
            ),
        )
        print(len(results), "drives checked")

    if __name__ == "__main__":
        main()
