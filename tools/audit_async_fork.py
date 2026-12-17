"""Verify measured preparation, then run the existing sensor and trajectory audit."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    from dataclasses import asdict
    from pathlib import Path
    from statistics import median

    from audit_traffic_fork import evaluate, verify
    from check_async_fork import ROOT, read, save, sha, suite
    from shapely.geometry import Point

    class BuildReplay:
        def __init__(self):
            self.submitted = self.requested = None
            self.picked = False

        def __call__(self, sim, row, eligible):
            now = row["time"]
            case = sim.spec
            mode = case.build_mode
            if (
                not self.picked
                and mode == "early"
                and self.submitted is None
                and suite.may_prepare(row["tracks"], case.side, row["streak"])
            ):
                self.submitted = now
            wants = False
            if eligible:
                point = Point(row["x"], row["y"])
                choice = suite.choose_road(
                    row["tracks"],
                    case.side,
                    row["streak"] >= 6,
                    row["matches"] >= 6,
                    now,
                    sim.line.length - sim.line.project(point),
                    sim.profile.duration(sim.branch_line.project(point)),
                    case.deadline,
                )
                wants = choice.road == "branch"
                if wants and self.requested is None:
                    self.requested = now
                    if self.submitted is None:
                        self.submitted = now
            verify(
                row["submitted"] == self.submitted and row["requested"] == self.requested,
                "Unexpected preparation trigger",
            )
            deferred = wants and row["job_state"] == "pending" and now - self.requested < 1.0
            verify(row["deferred"] == deferred, "Unexplained delay")
            if deferred:
                verify(
                    mode != "inline"
                    and row["pick"] is None
                    and not row["branch"]
                    and abs(row["speed"]) <= 0.02,
                    "Moved before admission",
                )
            if row["branch"]:
                verify(row["job_state"] == "consumed", "Branch without prepared route")
            self.picked = row["pick"] is not None
            return deferred

    def audit(root, case):
        data = read(root / case.name / "drive.json")
        rows = data["telemetry"]
        timing = data["timing"]
        result = evaluate(root, case, defer=BuildReplay())
        last = rows[-1]
        if result["finish"]:
            verify(max(abs(r["speed"]) for r in rows[-3:]) <= 0.02, "Unsettled finish")
        requested = last["requested"]
        mode = case.build_mode
        request_row = next((r for r in rows if r["time"] == requested), None)
        record = dict(
            name=case.name,
            mode=mode,
            road=result["road"],
            reason=result["reason"],
            elapsed=result["elapsed"],
            finish=result["finish"],
            safe=result["safe"],
            on_time=result["success"],
            contact=result["contact"],
            gap=result["gap_m"],
            peak=result["peak"],
            samples=result["samples"],
            state=last["job_state"],
            start_s=last["submitted"],
            request_s=requested,
            pick_s=result["choice_s"],
            deferred_ticks=sum(r["deferred"] for r in rows),
            decision_ms=None if request_row is None else request_row["choice_ns"] / 1e6,
            request_tick_ms=None if request_row is None else request_row["tick_ns"] / 1e6,
            check_ms=None if data["validation_ns"] is None else data["validation_ns"] / 1e6,
        )
        if requested is not None:
            verify(last["pick"] is not None, "Unresolved request")
            # Count all synchronous selector work including early submission
            # and the subsequent admission. Include any intervening polls.
            window = [r for r in rows if last["submitted"] <= r["time"] <= last["pick"]["time"]]
            record["selector_total_ms"] = sum(r["choice_ns"] for r in window) / 1e6
            record["selector_peak_ms"] = max(r["choice_ns"] for r in window) / 1e6
        if last["submitted"] is None:
            verify(not timing and requested is None and not last["branch"], "Missing submission")
            return record
        verify(
            timing["submitted_ns"]
            <= timing["started_ns"]
            <= timing["finished_ns"]
            <= timing["observed_ns"],
            "Bad clock order",
        )
        verify((timing["owner"] == timing["worker"]) == (mode == "inline"), "Wrong thread")
        verify((requested is not None) == ("requested_ns" in timing), "Missing request clock")
        record.update(
            build_ms=(timing["finished_ns"] - timing["started_ns"]) / 1e6,
            queue_ms=(timing["started_ns"] - timing["submitted_ns"]) / 1e6,
            cpu_ms=timing["cpu_ns"] / 1e6,
            poll_ms=(timing["observed_ns"] - timing["finished_ns"]) / 1e6,
        )
        if requested is not None:
            offset = (timing["finished_ns"] - timing["requested_ns"]) / 1e6
            record.update(
                before_request=offset <= 0,
                remaining_ms=max(0, offset),
                observed_wait_ms=max(0, (timing["observed_ns"] - timing["requested_ns"]) / 1e6),
                selection_delay_s=round(last["pick"]["time"] - requested, 4),
            )
        return record

    def summaries(rows):
        report = {}
        for mode in suite.MODES:
            runs = [r for r in rows if r["mode"] == mode]
            asked = [r for r in runs if r["request_s"] is not None]
            builds = [r for r in runs if r["start_s"] is not None]
            facts = dict(
                drives=len(runs),
                built=len(builds),
                requests=len(asked),
                unused=sum(r["state"] == "ready" for r in runs),
                finished=sum(r["finish"] for r in runs),
                within_limits=sum(r["safe"] for r in runs),
                success=sum(r["on_time"] for r in runs),
                before_request=sum(r["before_request"] for r in asked),
                deferred=sum(r["deferred_ticks"] > 0 for r in runs),
            )
            for field in (
                "build_ms",
                "cpu_ms",
                "queue_ms",
                "poll_ms",
                "decision_ms",
                "selector_total_ms",
                "selector_peak_ms",
                "remaining_ms",
                "observed_wait_ms",
                "selection_delay_s",
                "check_ms",
                "request_tick_ms",
            ):
                values = [r[field] for r in runs if r.get(field) is not None]
                if values:
                    facts[field] = dict(n=len(values), median=median(values), maximum=max(values))
            report[mode] = facts
        return report

    def run(root, validation):
        meta = read(root / "manifest.json")
        cases = list(suite.cases())
        verify(meta["cases"] == [asdict(c) for c in cases], "Changed case matrix")
        verify(all(sha(ROOT / k) == v for k, v in meta["files"].items()), "Changed build")
        verify(all(sha(validation / k) == v for k, v in meta["inputs"].items()), "Changed model")
        verify(
            {p.parent.name for p in root.glob("*/drive.json")} == {c.name for c in cases},
            "Incomplete matrix",
        )
        rows = [audit(root, c) for c in cases]
        by_name = {row["name"]: row for row in rows}
        pairs = []
        for row in rows:
            if row["mode"] != "early":
                continue
            scene = row["name"].rsplit("-", 1)[0]
            triple = [by_name[scene + "-" + mode] for mode in suite.MODES]
            common = all(
                item["state"] == "consumed" and item["road"] == "branch" for item in triple
            )
            pair = {"scene": scene, "same_branch": common}
            for item in triple:
                mode = item["mode"]
                pair[mode + "_s"] = item["elapsed"]
                pair[mode + "_peak_ms"] = item.get("selector_peak_ms")
                pair[mode + "_road"] = item["road"]
            pairs.append(pair)
        save(root / "comparison.json", pairs)
        save(root / "audit.json", summaries(rows))
        with (root / "timing.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)
        print("Audited", len(rows), "drives")

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--validation", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        run(args.output, args.validation)
