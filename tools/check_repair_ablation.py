"""Paired repair-mechanism ablations; not a Plan-and-Patch paper reproduction."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    from collections import defaultdict
    from dataclasses import replace
    from pathlib import Path

    import numpy as np
    from _bootstrap import load_plugin
    from shapely.affinity import translate
    from shapely.geometry import box

    ROOT = Path(__file__).resolve().parents[1]

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", required=True, type=Path)
        parser.add_argument("--models", type=Path, default=ROOT / "models/plan_repair")
        parser.add_argument("--count", type=int, default=24)
        parser.add_argument("--repeats", type=int, default=2)
        parser.add_argument("--budget", type=float, default=0.4)
        args = parser.parse_args()
        if not 4 <= args.count <= 1000 or not 1 <= args.repeats <= 20:
            parser.error("Unsupported context or repeat count")
        if not 0.01 <= args.budget <= 5:
            parser.error("Budget must be in [0.01, 5] seconds")
        package = load_plugin().__name__
        bench = importlib.import_module(package + ".scenarios.plan_repair")
        search = importlib.import_module(package + ".planning.repair_search")
        motion = importlib.import_module(package + ".planning.repair_motion")
        moving = importlib.import_module(package + ".planning.moving_handover")
        model_api = importlib.import_module(package + ".planning.repair_model")
        models = {
            kind: model_api.RepairModel.load(args.models / f"{kind}-72.npz")
            for kind in ("diffusion", "ar")
        }
        variants = []
        for kind in models:
            for name, scope, feedback in (
                ("leaf", "current", 0),
                ("dependency", "dependency", 0),
                ("learned", None, 0),
                ("feedback", None, 2),
            ):
                variants.append((f"{kind}-{name}", kind, scope, feedback))
        variants.append(("full-search", "full", None, 0))
        args.output.mkdir(parents=True, exist_ok=False)
        protocol = dict(
            purpose="component ablation, NOT published Plan-and-Patch reproduction",
            contexts=args.count,
            repeats=args.repeats,
            context_seed_start=40000,
            budget=args.budget,
            samples=24,
            order="rotate by context and repeat; paired seeds",
            training_changed=False,
            models={k: m.digest for k, m in models.items()},
            sources={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for folder in ("planning", "scenarios", "tools")
                for p in sorted((ROOT / folder).glob("*.py"))
            },
            platform=platform.platform(),
            metric="geometric repair acceptance; not closed-loop success",
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        rows, timing = [], []
        with (args.output / "results.jsonl").open("w") as output:
            for i in range(args.count):
                request, road = bench.snapshot_case(40000 + i, family="test")
                request = replace(request, budget=args.budget)
                for repeat in range(args.repeats):
                    offset = (i + repeat) % len(variants)
                    for name, policy, scope, feedback in variants[offset:] + variants[:offset]:
                        result = search.solve_repair(
                            request,
                            road,
                            policy=policy,
                            model=models.get(policy),
                            scope_override=scope,
                            feedback_rounds=feedback,
                            seed=50000 + 1000 * repeat + i,
                        )
                        row = dict(
                            context=40000 + i,
                            repeat=repeat,
                            variant=name,
                            initial_conflict=request.conflict.status.value,
                            status=result.status.value,
                            tokens=None if result.behavior is None else result.behavior.tokens,
                            **result.diagnostics,
                        )
                        rows.append(row)
                        output.write(json.dumps(row) + "\n")
                        output.flush()
                        if name != "diffusion-feedback" or repeat or result.motion is None:
                            continue
                        # Counterfactual installation audit only: a stale result is
                        # never installed in a live simulator by this experiment.
                        for delay in (0.2, 0.8, 1.2):
                            state = request.active.at(request.state.stamp + delay)
                            tracks = tuple(
                                replace(t, polygon=translate(t.polygon, t.vx * delay, t.vy * delay))
                                for t in request.observation.tracks
                            )
                            target = result.motion.at(state.stamp + 3)
                            obstacle = moving.ActorTrack(
                                "new_obstacle",
                                box(target.x - 2, target.y - 1, target.x + 2, target.y + 1),
                                0,
                                0,
                            )
                            for condition in ("unchanged", "new_obstacle"):
                                observation = replace(
                                    request.observation,
                                    stamp=state.stamp,
                                    tracks=tracks
                                    + ((obstacle,) if condition == "new_obstacle" else ()),
                                )
                                check = motion.validate_install(
                                    request,
                                    result.behavior,
                                    result.motion,
                                    state,
                                    observation,
                                    road,
                                    current_version=request.behavior.version,
                                    current_generation=request.generation,
                                )
                                timing.append(
                                    dict(
                                        context=40000 + i,
                                        delay=delay,
                                        condition=condition,
                                        snapshot_accepted=True,
                                        latest_status=check.status.value,
                                        latest_reason=check.reason,
                                    )
                                )
                print(f"Completed paired context {i + 1}/{args.count}", flush=True)
        groups = defaultdict(list)
        for row in rows:
            groups[row["variant"]].append(row)
        summary = {}
        for name, group in groups.items():
            conflicts = [r for r in group if r["initial_conflict"] == "conflict"]
            summary[name] = dict(
                trials=len(group),
                accepted=sum(r["status"] == "accepted" for r in group),
                conflict_trials=len(conflicts),
                repaired=sum(r["status"] == "accepted" for r in conflicts),
                median_seconds=float(np.median([r["wall_seconds"] for r in group])),
                feedback_trials=sum(bool(r["feedback"]) for r in group),
            )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (args.output / "handover-audit.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

    if __name__ == "__main__":
        main()
