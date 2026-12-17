"""Calibrate on validation contexts and compare on the untouched test geometry."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    import time
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--models", type=Path, required=True)
        parser.add_argument("--mode", choices=("calibrate", "evaluate"), required=True)
        parser.add_argument("--count", type=int, default=24)
        parser.add_argument("--budget", type=float, default=0.4)
        args = parser.parse_args()
        if args.count < 4:
            parser.error("At least four contexts required")
        args.output.mkdir(parents=True, exist_ok=False)
        package = load_plugin().__name__
        bench = importlib.import_module(package + ".scenarios.plan_repair")
        contract = importlib.import_module(package + ".planning.plan_repair")
        motion = importlib.import_module(package + ".planning.repair_motion")
        search = importlib.import_module(package + ".planning.repair_search")
        model_api = importlib.import_module(package + ".planning.repair_model")
        models = [
            (p.stem, model_api.RepairModel.load(p)) for p in sorted(args.models.glob("*.npz"))
        ]
        if not models:
            parser.error("No trained checkpoints found")
        sources = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("planning", "scenarios", "tools")
            for p in sorted((ROOT / folder).glob("*.py"))
        }
        (args.output / "protocol.json").write_text(
            json.dumps(
                dict(
                    mode=args.mode,
                    count=args.count,
                    budget=args.budget,
                    models={k: m.digest for k, m in models},
                    sources=sources,
                    platform=platform.platform(),
                    metric="observed-CV geometric validity; not mission success",
                ),
                indent=2,
            )
        )
        if args.mode == "calibrate":
            for name, model in models:
                if model.kind != "diffusion":
                    continue
                options = []
                for steps, samples in ((2, 8), (4, 16), (8, 24)):
                    durations, valid = [], []
                    for i in range(args.count):
                        request, road = bench.snapshot_case(20000 + i, family="validation")
                        start = time.perf_counter()
                        features = contract.request_features(request)
                        scope = search.SCOPES[int(model.scopes(features).argmax())]
                        mask = contract.repair_mask(request, scope)
                        candidates = model.sample(
                            features,
                            request.behavior.tokens,
                            mask,
                            count=samples,
                            steps=steps,
                            seed=20000 + i,
                        )
                        found = False
                        for tokens in dict.fromkeys(candidates):
                            try:
                                plan = request.behavior.patch(tokens, mask, request.anchor)
                                compiled = motion.compile_repair(request, plan)
                                found |= (
                                    motion.geometric_check(
                                        compiled, plan, request.observation, road
                                    ).status
                                    == contract.CheckStatus.ACCEPTED
                                )
                            except ValueError:
                                pass
                        durations.append(time.perf_counter() - start)
                        valid.append(bool(found))
                    options.append(
                        dict(
                            steps=steps,
                            samples=samples,
                            p95_seconds=float(np.quantile(durations, 0.95)),
                            valid_fraction=float(np.mean(valid)),
                            durations=durations,
                            valid=valid,
                        )
                    )
                report = dict(
                    model_digest=model.digest,
                    options=options,
                    split="validation",
                    platform=platform.platform(),
                    caution="empirical calibration, not a hard deadline guarantee",
                )
                (args.output / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
                print(
                    name,
                    [(o["steps"], o["p95_seconds"], o["valid_fraction"]) for o in options],
                    flush=True,
                )
            return
        records = []
        policies = [(p, p, None) for p in ("full", "incremental", "current", "dependency")]
        policies += [(name, m.kind, m) for name, m in models]
        from dataclasses import replace

        for index in range(args.count):
            seed = 30000 + index
            request, road = bench.snapshot_case(seed, family="test")
            request = replace(request, budget=args.budget)
            # Paired contexts; rotate execution order to reduce thermal/order bias.
            order = policies[index % len(policies) :] + policies[: index % len(policies)]
            for name, policy, model in order:
                result = search.solve_repair(request, road, policy=policy, model=model, seed=seed)
                record = dict(
                    name=name,
                    seed=seed,
                    status=result.status.value,
                    has_conflict=request.conflict.status == contract.CheckStatus.CONFLICT,
                    tokens=None if result.behavior is None else result.behavior.tokens,
                    mask=result.mask,
                    **result.diagnostics,
                )
                records.append(record)
                with (args.output / "results.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
            print("test", index + 1, "/", args.count, flush=True)
        summary = {}
        for name, _, _ in policies:
            rows = [r for r in records if r["name"] == name]
            conflicts = [r for r in rows if r["has_conflict"]]
            summary[name] = dict(
                contexts=len(rows),
                accepted=sum(r["status"] == "accepted" for r in rows),
                conflicts=len(conflicts),
                repaired=sum(r["status"] == "accepted" for r in conflicts),
                median_seconds=float(np.median([r["wall_seconds"] for r in rows])),
                mean_evaluated=float(np.mean([r["evaluated"] for r in rows])),
            )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

    if __name__ == "__main__":
        main()
