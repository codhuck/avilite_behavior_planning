"""Export one outcome per intervention, preserving paired cases and hidden metadata."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from collections import Counter, defaultdict
    from pathlib import Path

    def fingerprint(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def summarize(root):
        summary = json.loads((root / "summary.json").read_text())
        if summary["finished"] != summary["total"]:
            raise ValueError("Do not export an unfinished grid")
        cases = summary["cases"]
        if not all(c["valid"] for c in cases):
            raise ValueError("Failed checkpoint checks; inspect retained cases before exporting")
        rows, pairs = [], defaultdict(dict)
        feature_outcomes = defaultdict(list)
        feature_winners = defaultdict(set)
        for c in cases:
            case = c["case"]
            # Speed/readiness variants of a traffic layout belong together.
            group = [case["traffic_start"]]
            # Match readiness only within the same execution/traffic contract.
            # Factorial controls share the scene but must never overwrite each other.
            contract = [
                case.get("continuous_bypass", False),
                case.get("reactive_bus", False),
                case.get("moving_checkpoint", False),
                case.get("decision_time", 1.0),
                case.get("settle_seconds", 0.0),
                case.get("allow_rejoin", False),
                case.get("timed_clearance", False),
                case.get("cancellation_clearance", False),
                case.get("smooth_cancellation", False),
                case.get("admission_guard", False),
                case.get("sustained_gap", False),
                case.get("compact_bypass", False),
                case.get("stage_approach", False),
                case.get("wide_clearance", False),
                case.get("mission_deadline") or 0.0,
                *(
                    case.get(k)
                    for k in (
                        "traffic_initial_speed",
                        "traffic_target_speed",
                        "traffic_change_time",
                        "traffic_acceleration",
                        "pedestrian_start",
                        "pedestrian_speed",
                        "pedestrian_x",
                    )
                ),
            ]
            key = tuple(group + [case["speed"], case["bus_departure"]] + contract)
            delay = case["preparation_delay"]
            if delay in pairs[key]:
                raise ValueError("Duplicate readiness condition within one contract")
            pairs[key][delay] = c
            feature_winners[fingerprint(c["outcomes"][0]["features"])].add(c["winner"])
            for outcome in c["outcomes"]:
                row = dict(
                    case_id=case["name"],
                    split="pilot_only",
                    split_group=fingerprint(group),
                    features=outcome["features"],
                    intervention=outcome["intent"],
                    targets={
                        k: outcome[k]
                        for k in (
                            "completed",
                            "safe_completion",
                            "collision",
                            "outside",
                            "elapsed",
                            "timeout",
                        )
                    },
                )
                for k in ("post_completion_collision", "observation_elapsed", "on_time"):
                    if k in outcome:
                        row["targets"][k] = outcome[k]
                rows.append(row)
                feature_outcomes[fingerprint(outcome["features"])].append(row)
        comparisons = []
        for key, variants in pairs.items():
            if set(variants) != {0, 4}:
                continue
            warm, cold = variants[0], variants[4]
            a = dict(warm["outcomes"][0]["features"])
            b = dict(cold["outcomes"][0]["features"])
            a.pop("bypass_ready")
            b.pop("bypass_ready")
            wait_warm, bypass_warm = warm["outcomes"]
            wait_cold, bypass_cold = cold["outcomes"]
            comparisons.append(
                dict(
                    scenario_parameters=key,
                    same_observed_scene=a == b,
                    same_wait_duration=wait_warm["elapsed"] == wait_cold["elapsed"],
                    ready_winner=warm["winner"],
                    preparing_winner=cold["winner"],
                    strict_reversal={warm["winner"], cold["winner"]}
                    == {"wait_for_bus", "request_bypass"},
                    ready_bypass_seconds=bypass_warm["elapsed"],
                    preparing_bypass_seconds=bypass_cold["elapsed"],
                )
            )
        report = dict(
            cases=len(cases),
            unique_interventions=len(rows),
            physical_runs=4 * len(cases),
            repeat_runs_are_not_independent_samples=True,
            checkpoint_checks_passed=True,
            winners=dict(Counter(c["winner"] for c in cases)),
            safe_completions=sum(r["targets"]["safe_completion"] for r in rows),
            collision_outcomes=sum(r["targets"]["collision"] for r in rows),
            boundary_outcomes=sum(r["targets"]["outside"] for r in rows),
            unique_feature_states=len(feature_outcomes),
            feature_states_with_conflicting_hindsight_winners=sum(
                len(winners - {None, "tie"}) > 1 for winners in feature_winners.values()
            ),
            layout_groups=len({r["split_group"] for r in rows}),
            matched_readiness=comparisons,
            strict_reversals=sum(p["strict_reversal"] for p in comparisons),
            scope="One synthetic bus family, injected readiness; see checkpoint strata",
            training_status="Not trained: diagnostic pilot, no held-out benchmark",
        )
        strata = defaultdict(list)
        for c in cases:
            case = c["case"]
            key = (
                case.get("moving_checkpoint", False),
                case.get("continuous_bypass", False),
                case.get("reactive_bus", False),
                case.get("settle_seconds", 0.0),
                case.get("allow_rejoin", False),
                case.get("timed_clearance", False),
            )
            key += (
                case.get("cancellation_clearance", False),
                case.get("smooth_cancellation", False),
                case.get("admission_guard", False),
                case.get("sustained_gap", False),
                case.get("compact_bypass", False),
                case.get("stage_approach", False),
                case.get("wide_clearance", False),
                case.get("mission_deadline") or 0.0,
            )
            strata[key].append(c)
        report["strata"] = []
        for (
            moving,
            continuous,
            reactive,
            settle,
            rejoin,
            timed,
            cancellation,
            smooth,
            admission,
            sustained_gap,
            compact_bypass,
            stage_approach,
            wide_clearance,
            deadline,
        ), members in sorted(strata.items()):
            outcomes = [o for c in members for o in c["outcomes"]]
            report["strata"].append(
                dict(
                    moving_checkpoint=moving,
                    continuous_bypass=continuous,
                    reactive_bus=reactive,
                    settle_seconds=settle,
                    allow_rejoin=rejoin,
                    timed_clearance=timed,
                    cancellation_clearance=cancellation,
                    smooth_cancellation=smooth,
                    admission_guard=admission,
                    sustained_gap=sustained_gap,
                    compact_bypass=compact_bypass,
                    stage_approach=stage_approach,
                    wide_clearance=wide_clearance,
                    mission_deadline=deadline or None,
                    on_time=sum(o.get("on_time", o["safe_completion"]) for o in outcomes),
                    cases=len(members),
                    outcomes=len(outcomes),
                    safe_completions=sum(o["safe_completion"] for o in outcomes),
                    collisions=sum(o["collision"] for o in outcomes),
                    post_completion_collisions=sum(
                        o.get("post_completion_collision", False) for o in outcomes
                    ),
                    continuation_events=sum(o.get("continuation_events", 0) for o in outcomes),
                    winners=dict(Counter(c["winner"] for c in members)),
                )
            )
        return report, rows

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("run", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        report, rows = summarize(args.run)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output / "outcomes.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
        print(json.dumps(report, indent=2))
        return 0

    if __name__ == "__main__":
        raise SystemExit(main())
