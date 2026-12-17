"""Audit saved moving trials and export compact counts without dropping failures."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from collections import Counter
    from pathlib import Path

    def audit(root):
        summary = json.loads((root / "summary.json").read_text())
        if (
            not summary["complete"]
            or not summary.get("sources_unchanged")
            or not summary.get("core_unchanged")
        ):
            raise ValueError("Series is incomplete or sources changed")
        protocol = summary["protocol"]
        expected = (
            len(protocol["cases"])
            * len(protocol["seeds"])
            * len(protocol["speeds"])
            * len(protocol["efforts"])
        )
        if len(summary["reports"]) != expected:
            raise ValueError("Missing episode outcomes")
        hashes, groups, keys, handovers = {}, {}, set(), []
        for report in summary["reports"]:
            key = tuple(report[k] for k in ("case", "seed", "speed", "effort"))
            if key in keys:
                raise ValueError("Duplicate episode")
            keys.add(key)
            path = root / report["file"]
            raw = json.loads(path.read_text())
            hashes[report["file"]] = hashlib.sha256(path.read_bytes()).hexdigest()
            for k in (
                "case",
                "seed",
                "speed",
                "effort",
                "success",
                "contacts",
                "reason",
                "boundary_violations",
            ):
                if raw[k] != report[k]:
                    raise ValueError("Raw/summary mismatch")
            if not raw["trace"] or abs(raw["trace"][-1]["time"] - raw["sim_seconds"]) > 1e-8:
                raise ValueError("Missing final trace sample")
            if report["success"] and (
                report["state"] != "STOPPED"
                or report["reason"] != "reference_complete"
                or report["contacts"]
                or report["boundary_violations"]
            ):
                raise ValueError("Invalid success label")
            group = groups.setdefault(report["case"], Counter())
            group["episodes"] += 1
            group["completed_maneuvers"] += int(report["success"])
            group["contact_episodes"] += int(report["contacts"] > 0)
            group["boundary_episodes"] += int(report["boundary_violations"] > 0)
            group["reason:" + report["reason"]] += 1
            handovers.extend(
                e["speed"] for e in report["events"] if e["event"] == "handover" and e["accepted"]
            )
        return dict(
            episodes=expected,
            cases=groups,
            completed=sum(r["success"] for r in summary["reports"]),
            contacts=sum(r["contacts"] for r in summary["reports"]),
            boundary_violations=sum(r["boundary_violations"] for r in summary["reports"]),
            moving_acceptances=len(handovers),
            acceptance_speeds=sorted(set(handovers)),
            max_tracking_error=max(r["max_tracking_error"] for r in summary["reports"]),
            max_steering_rate=max(r["max_steering_rate"] for r in summary["reports"]),
            source_snapshot=str(root / "sources.zip"),
            raw_sha256=hashes,
            sources_unchanged=True,
            core_unchanged=True,
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--short-window", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        result = dict(integration=audit(args.input), short_window=audit(args.short_window))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            {
                k: (v["episodes"], v["completed"], v["contacts"], v["boundary_violations"])
                for k, v in result.items()
            }
        )

    if __name__ == "__main__":
        main()
