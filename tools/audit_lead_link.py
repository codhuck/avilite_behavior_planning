"""Replay post-outage identity decisions from raw LiDAR and the original tracks."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    from dataclasses import asdict, replace
    from pathlib import Path

    import numpy as np
    from audit_fork_recovery import evaluate as evaluate_return
    from audit_traffic_fork import Replay, model, verify
    from check_lead_link import ProgressMonitor, manifest, read, save, suite

    def observed_actor(row, key):
        """Use withheld simulator labels only for scoring the recorded link."""
        tracks = [t for t in row["tracks"] if t["id"] == key and t["age"] == 0]
        verify(len(tracks) == 1, "Missing fresh lead for scoring")
        track = tracks[0]
        matches = [
            label["actor"]
            for label in row["labels"]
            if abs(label["lane"] - track["lane"]) <= 0.5
            and abs(label["position"] - track["position"]) <= 0.5
        ]
        verify(len(matches) == 1, "Missing or ambiguous lead label")
        return matches[0]

    def score_link(rows, link):
        """Check both ends and every supporting scan against the same car."""
        e = link["lead_link"]
        start = next((i for i, row in enumerate(rows) if row["outage"] == "cloud"), None)
        verify(start is not None and start > 0, "No pre-outage observation")
        actor = observed_actor(rows[start - 1], e["previous"])
        last = link["frame"] - rows[0]["frame"]
        support = rows[last + 1 - e["frames"] : last + 1]
        verify(len(support) == e["frames"], "Incomplete confirmation sequence")
        for i, row in enumerate(support, 1):
            event = row["lead_link"]
            verify(
                event
                and event["clear"]
                and event["frames"] == i
                and event["previous"] == e["previous"]
                and event["current"] == e["current"]
                and observed_actor(row, e["current"]) == actor,
                "Association changed actors or lost support",
            )
        return actor

    class LinkReplay(Replay):
        def __init__(self, sim, rows, folder):
            super().__init__(sim, rows)
            self.stream = iter(rows)
            self.gate = sim.sensor.gate
            self.linker = (
                suite.LeadLink(sim.spec.side) if sim.spec.name.endswith("-linked") else None
            )
            self.proof = folder / "proof"

        def step(self, tracks, ego_u, speed, side):
            row = next(self.stream)
            decision = super().step(tracks, ego_u, speed, side)

            def witness(old, new):
                with np.load(self.proof / f"{row['frame']}.npz", allow_pickle=False) as raw:
                    verify(
                        abs(float(raw["stamp"]) - row["sensor_stamp"]) < 1e-6, "Wrong LiDAR frame"
                    )
                    cloud, mount = raw["cloud"], raw["mount"]
                    det = model.detect(cloud, mount, self.gate, True)
                    verify([asdict(d) for d in det] == row["detections"], "Wrong lead detections")
                    return suite.passage(cloud, mount, self.gate, old, new)

            event = None
            if self.linker:
                event = self.linker.update(
                    row, self.pending, witness, missing=row["outage"] == "cloud"
                )
            verify(row["lead_link"] == event, "Invalid lead transfer")
            return decision

    def progress_metrics(rows, result, deadline):
        monitor = ProgressMonitor(suite.HZ)
        detected = result["obstacle_s"]
        brake = resume = ready = stopped = None
        last = rows[-1]
        for row in rows:
            monitor.update(row)
            if deadline is None:
                verify(
                    row["miss_known"] is None and row["risk_since"] is None,
                    "Schedule warning in an untimed mission",
                )
            if detected is None or row["time"] < detected:
                continue
            if (
                brake is None
                and row["interlock"] is not None
                and row["sent_accel"] is not None
                and row["sent_accel"] <= -3
            ):
                brake = row["time"]
            if stopped is None and max(abs(row["speed"]), abs(row["observed_speed"])) <= 0.02:
                stopped = row["time"]
            if stopped is None or resume is not None:
                continue
            if row["entry"]["status"] != "clear" or row["streak"] < 6 or row["outage"]:
                ready = None
                continue
            if ready is None:
                ready = row["time"]
            if row["speed"] > 0.1 and row["action"] == "follow":
                resume = row["time"]
        metrics = monitor.summary()
        if not result["valid"]:
            outcome = "invalid"
        elif result["finish"]:
            outcome = "finished"
        elif last["state"] in ("CANCELLED", "BLOCKED"):
            outcome = last["state"].lower()
        elif metrics["last_cause"] == "both_blocked":
            outcome = "waiting_for_clearance"
        elif metrics["last_cause"] == "no_motion" and metrics["no_motion_s"] is not None:
            outcome = "possible_stall"
        elif metrics["last_cause"] == "moving":
            outcome = "moving_at_limit"
        else:
            outcome = "unresolved_at_limit"
        return dict(
            **metrics,
            outcome=outcome,
            duration_s=last["time"],
            deadline=deadline,
            brake_delay_s=None if brake is None else brake - detected,
            first_stop_s=stopped,
            resumed_s=resume,
            restart_delay_s=None if resume is None else resume - ready,
            route_changes=sum(bool(r["recovery"].get("switched")) for r in rows),
            finish_by_45=bool(
                result["valid"] and result["finish"] and result["finish_s"] <= 45 + 1e-6
            ),
        )

    def held_while_blocked(rows, case):
        """Score the two scripted closures after replay, independent of the veto."""
        if case.departure < case.remove_at or case.obstruction is None:
            return None
        # Allow the original 2 s obstruction confirmation interval for stopping.
        window = [r for r in rows if case.obstacle_at + 2 <= r["time"] < case.remove_at]
        if not window:
            return False
        start = window[0]
        return all(
            r["action"] == "yield"
            and not r["returned"]
            and abs(r["speed"]) <= 0.02
            and (r["x"] - start["x"]) ** 2 + (r["y"] - start["y"]) ** 2 <= 0.1**2
            for r in window
        )

    def evaluate(root, c):
        folder = root / c.name
        result = evaluate_return(
            root,
            c,
            max_frames=suite.HZ * suite.HORIZON_S,
            follow_factory=lambda s, r: LinkReplay(s, r, folder),
        )
        recording = read(folder / "drive.json")
        rows = recording["telemetry"]
        metrics = progress_metrics(rows, result, c.deadline)
        verify(
            all(metrics[k] == v for k, v in recording["progress"].items())
            and set(recording["progress"]) == set(ProgressMonitor(suite.HZ).summary()),
            "Progress diagnostics mismatch",
        )
        result.update(metrics)
        result["held_while_blocked"] = held_while_blocked(rows, c)
        verify(result["held_while_blocked"] is not False, "Moved during a scripted closure")
        evidence = [r for r in rows if r["lead_link"]]
        verify(
            {f.stem for f in (folder / "proof").glob("*.npz")}
            == {str(r["frame"]) for r in evidence},
            "Wrong proof frames",
        )
        links = [r for r in evidence if r["lead_link"]["linked"]]
        verify(len(links) <= 1, "Unexpected repeated link")
        link = links[0] if links else None
        if link:
            e = link["lead_link"]
            verify(
                e["frames"] >= 6
                and link["veto"] == [e["previous"]]
                and e["current"] != e["previous"],
                "Bad identities",
            )
            if result["switch_s"] is not None:
                verify(
                    result["switch_s"] - link["time"] >= 0.30 - 1e-6,
                    "Return without fresh confirmation",
                )
        result.update(
            proof=len(evidence),
            link_s=link and link["time"],
            prior=link and e["previous"],
            current=link and e["current"],
            actor=score_link(rows, link) if link else None,
            streak_at_link=link and e["frames"],
        )
        return result

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("root", type=Path)
        root = p.parse_args().root
        meta = read(root / "manifest.json")
        deadline = meta.get("deadline")
        verify(meta == manifest(deadline), "Source or matrix changed")
        cases = list(suite.cases(deadline))
        verify(
            {f.parent.name for f in root.glob("*/drive.json")} == {c.name for c in cases},
            "Incomplete matrix",
        )
        results = [evaluate(root, c) for c in cases]
        for left, right in zip(cases[::2], cases[1::2]):
            verify(
                replace(left, name=right.name) == right
                and left.name.removesuffix("-linked") == right.name.removesuffix("-original"),
                "Unpaired cases",
            )
        with (root / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        totals = {
            arm: dict(
                finished=sum(r["valid"] and r["finish"] for r in results if r["arm"] == arm),
                finished_by_45=sum(r["finish_by_45"] for r in results if r["arm"] == arm),
                on_time=None
                if deadline is None
                else sum(r["on_time"] for r in results if r["arm"] == arm),
                waiting=sum(
                    r["outcome"] == "waiting_for_clearance" for r in results if r["arm"] == arm
                ),
                lost_lead=sum(r["lost_lead_s"] is not None for r in results if r["arm"] == arm),
                no_motion=sum(r["no_motion_s"] is not None for r in results if r["arm"] == arm),
            )
            for arm in ("original", "linked")
        }
        pairs = []
        for linked, original in zip(results[::2], results[1::2]):
            complete = all(r["valid"] and r["finish"] for r in (linked, original))
            pairs.append(
                dict(
                    group=linked["group"],
                    original=original["outcome"],
                    linked=linked["outcome"],
                    saved_s=round(original["finish_s"] - linked["finish_s"], 3)
                    if complete
                    else None,
                )
            )
        save(root / "audit.json", dict(totals=totals, results=results, pairs=pairs))
        print(totals)
        verify(all(r["valid"] for r in results), "Recording outside physical limits")

    if __name__ == "__main__":
        main()
