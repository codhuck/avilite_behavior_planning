"""Compare trained D3PM, direct classifier, rules and untrained D3PM in AVLite."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").exists():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--models", type=Path, default=ROOT / "models/behavior_diffusion")
        parser.add_argument(
            "--usability-models", type=Path, default=ROOT / "models/behavior_usability"
        )
        parser.add_argument("--branches", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--scenes", type=int, default=8)
        parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
        parser.add_argument("--injected-delay", type=float, default=0)
        parser.add_argument(
            "--policies", nargs="+", default=["joint", "classifier", "diffusion", "untrained"]
        )
        args = parser.parse_args()
        if not 1 <= args.scenes <= 50 or any(
            p
            not in {
                "joint",
                "classifier",
                "diffusion",
                "untrained",
                "guided_diffusion",
                "adaptive_diffusion",
                "guided_classifier",
            }
            for p in args.policies
        ):
            parser.error("Invalid evaluation configuration")
        p = load_plugin()
        scenario = importlib.import_module(p.__name__ + ".scenarios.compute_motion")
        data = importlib.import_module(p.__name__ + ".scenarios.diffusion_data")
        scheduler = importlib.import_module(p.__name__ + ".planning.diffusion_scheduler")
        math_api = importlib.import_module(p.__name__ + ".planning.discrete_diffusion")
        temporal = importlib.import_module(p.__name__ + ".planning.temporal_diffusion")
        records = json.loads(args.branches.read_text())["records"]
        test = [r for r in records if r["split"] == "test"]
        trained = math_api.CategoricalDenoiser.load(args.models / "d3pm.npz")
        excluded = set(trained.metadata["split_geometry_ids"]["train"]["geometry_ids"])
        excluded |= set(trained.metadata["split_geometry_ids"]["validation"]["geometry_ids"])
        if excluded & {r["id"] for r in test}:
            raise ValueError("Evaluation geometries overlap model fitting or selection")
        if any(label in temporal.TEMPORAL_POLICIES for label in args.policies):
            usability = temporal.UsabilityModel.load(args.usability_models / "usability.npz")
            used = set(usability.metadata["splits"]["train"]) | set(
                usability.metadata["splits"]["validation"]
            )
            if used & {r["id"] for r in test}:
                raise ValueError("Usability fitting geometry overlaps evaluation")
        args.output.mkdir(parents=True, exist_ok=False)
        rng = np.random.default_rng(3941)
        random_weights = {
            k: (
                rng.normal(0, 0.12, v.shape).astype(np.float32)
                if "weight" in k
                else np.zeros_like(v)
            )
            for k, v in trained.weights.items()
        }
        random_path = args.output / "untrained.npz"
        np.savez_compressed(
            random_path,
            **random_weights,
            metadata=np.array(
                json.dumps({**trained.metadata, "training_status": "untrained_ablation"})
            ),
        )
        runtime, calibration = scenario.calibrate(3)
        reports = []
        for scene in range(args.scenes):
            # Fixed grouping independent of model decisions; at least one physically
            # measured successful branch, otherwise no policy could complete the task.
            chosen = [test[(scene * 2) % len(test)], test[(scene * 2 + 1) % len(test)]]
            if not any(r["results"]["full"]["success"] for r in chosen):
                chosen[1] = next(r for r in test if r["results"]["full"]["success"])
            options, obstacles = [], []
            for i, record in enumerate(chosen):
                option, obs = data.geometry_option(record, 5.0 + i * 7.0, f"bay_{i}")
                options.append(option)
                obstacles.extend(obs)
            for seed in args.seeds:
                offset = (scene + args.seeds.index(seed)) % len(args.policies)
                for label in args.policies[offset:] + args.policies[:offset]:
                    path = (
                        random_path
                        if label == "untrained"
                        else args.models
                        / f"{'classifier' if label in {'classifier', 'guided_classifier'} else 'd3pm'}.npz"
                    )
                    mode = "diffusion" if label == "untrained" else label
                    factory = (
                        None
                        if label == "joint"
                        else lambda r, cp=path, sd=seed: scheduler.DiffusionComputeScheduler(
                            r, cp, seed=sd
                        )
                    )
                    if label in temporal.TEMPORAL_POLICIES:

                        def factory(r, cp=path, sd=seed, mode=label):
                            return temporal.TemporalDiffusionScheduler(
                                r,
                                cp,
                                args.usability_models / "usability.npz",
                                args.usability_models / "budgets.json"
                                if mode == "adaptive_diffusion"
                                else None,
                                seed=sd,
                            )

                    report = scenario.run_episode(
                        runtime,
                        policy=mode,
                        options=options,
                        scheduler_factory=factory,
                        observation_fn=lambda t, obs=obstacles: obs,
                        injected_delay=args.injected_delay,
                    )
                    report["evaluated_policy"] = label
                    report["geometry_ids"] = [r["id"] for r in chosen]
                    report["seed"] = seed
                    name = f"scene-{scene}-{label}-{seed}.json"
                    (args.output / name).write_text(json.dumps(report, allow_nan=False) + "\n")
                    report.pop("trace")
                    report["file"] = name
                    reports.append(report)
                    print(
                        scene,
                        label,
                        seed,
                        report["state"],
                        round(report["simulated_seconds"], 2),
                        flush=True,
                    )
                    (args.output / "summary.json").write_text(
                        json.dumps(
                            dict(
                                schema=1,
                                calibration=calibration,
                                reports=reports,
                                model_sha256=trained.digest,
                                branches_sha256=hashlib.sha256(
                                    args.branches.read_bytes()
                                ).hexdigest(),
                                sources={
                                    str(f.relative_to(ROOT)): hashlib.sha256(
                                        f.read_bytes()
                                    ).hexdigest()
                                    for folder in ("planning", "execution", "parking", "scenarios")
                                    for f in (ROOT / folder).glob("*.py")
                                },
                                observation_source="simulated polygons",
                                physics="AVLite BasicSim, wall-paced while worker pending",
                                injected_delay_seconds=args.injected_delay,
                            ),
                            indent=2,
                            allow_nan=False,
                        )
                        + "\n"
                    )

    if __name__ == "__main__":
        main()
