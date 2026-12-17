"""Audit stress trials without discarding contacts, invalid scenes or limit failures."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    from collections import Counter
    from pathlib import Path

    from summarize_moving_maneuvers import audit

    def summarize(root):
        checked = audit(root)
        summary = json.loads((root / "summary.json").read_text())
        groups, speeds = {}, {}
        for r in summary["reports"]:
            for group in (
                groups.setdefault(r["case"], Counter()),
                speeds.setdefault(str(r["speed"]), Counter()),
            ):
                group["episodes"] += 1
                group["route_completed"] += int(r["route_completed"])
                group["all_criteria_passed"] += int(r["success"])
                group["contact_episodes"] += int(r["contacts"] > 0)
                group["carla_sensor_contact_episodes"] += int(bool(r["physical_contacts"]))
                group["boundary_episodes"] += int(r["boundary_violations"] > 0)
                group["motion_limit_episodes"] += int(r["motion_limit_exceeded"])
                group["invalid_environment"] += int(bool(r["environment_failures"]))
                group["reason:" + r["reason"]] += 1
            raw = json.loads((root / r["file"]).read_text())
            for field in (
                "route_completed",
                "success",
                "motion_limit_exceeded",
                "initial_speed",
                "actor_count",
            ):
                if raw[field] != r[field]:
                    raise ValueError("Stress raw/summary mismatch")
        reports = summary["reports"]
        checked.update(
            backend=summary["protocol"]["backend"],
            by_case=groups,
            by_initial_target_speed=speeds,
            route_completed=sum(r["route_completed"] for r in reports),
            all_criteria_passed=sum(r["success"] for r in reports),
            contact_episodes=sum(bool(r["contacts"]) for r in reports),
            carla_sensor_contact_episodes=sum(bool(r["physical_contacts"]) for r in reports),
            motion_limit_episodes=sum(r["motion_limit_exceeded"] for r in reports),
            invalid_environment=sum(bool(r["environment_failures"]) for r in reports),
            measured_initial_speed_range=[
                min(r["initial_speed"] for r in reports),
                max(r["initial_speed"] for r in reports),
            ],
            maximum_actor_count=max(r["actor_count"] for r in reports),
            peak_acceleration=max(r["peak_acceleration"] for r in reports),
            peak_lateral_acceleration=max(r["peak_lateral_acceleration"] for r in reports),
        )
        return checked

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", nargs="+", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        result = {str(root): summarize(root) for root in args.input}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for root, result in result.items():
            print(
                root,
                {
                    key: result[key]
                    for key in (
                        "episodes",
                        "route_completed",
                        "all_criteria_passed",
                        "contact_episodes",
                        "motion_limit_episodes",
                        "invalid_environment",
                    )
                },
            )

    if __name__ == "__main__":
        main()
