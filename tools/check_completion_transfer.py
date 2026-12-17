"""Audit new completion probabilities and execute held-out protocols in AVLite."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def probability_comparison(data, old, new, single):
        rows = [r for r in data["records"] if r["split"] == "test"]
        x = np.asarray([r["features"] for r in rows], np.float32)
        y = np.asarray([r["success"] for r in rows], np.float32)
        predictions = {
            "previous": old.predict(x),
            "ensemble": new.predict(x),
            "single_fresh": single.predict(x),
        }
        predictions["training_prior"] = np.full(
            len(y), np.mean([r["success"] for r in data["records"] if r["split"] == "train"])
        )
        metrics = {
            name: dict(brier=float(np.mean((p - y) ** 2)), accuracy=float(np.mean((p >= 0.5) == y)))
            for name, p in predictions.items()
        }
        groups = sorted({r["geometry_id"] for r in rows})
        errors = {}
        for name, p in predictions.items():
            errors[name] = np.asarray(
                [
                    np.mean(
                        (
                            p[[r["geometry_id"] == g for r in rows]]
                            - y[[r["geometry_id"] == g for r in rows]]
                        )
                        ** 2
                    )
                    for g in groups
                ]
            )
        rng = np.random.default_rng(9017)
        indices = rng.integers(len(groups), size=(2000, len(groups)))
        intervals = {
            name: np.quantile(
                (errors["ensemble"] - errors[name])[indices].mean(axis=1), [0.025, 0.975]
            ).tolist()
            for name in ("previous", "single_fresh", "training_prior")
        }
        return dict(
            attempts=len(rows),
            independent_geometries=len(groups),
            metrics=metrics,
            paired_group_bootstrap_brier_difference_95=intervals,
            bootstrap_replicates=2000,
            bootstrap_seed=9017,
            note="Negative difference favors ensemble; intervals use geometry groups, not individual actions.",
            previous_sha256=old.digest,
            ensemble_sha256=new.digest,
            single_fresh_sha256=single.digest,
            deadline_support_counts={
                name: int(
                    np.sum(
                        (x[:, 2] * 120 >= m.metadata["deadline_bounds"][0] - 1e-4)
                        & (x[:, 2] * 120 <= m.metadata["deadline_bounds"][1] + 1e-4)
                    )
                )
                for name, m in (("previous", old), ("ensemble", new), ("single_fresh", single))
            },
            probability_scope="Raw predictions on all test attempts, including deadline extrapolation; execution guards may disable guidance.",
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--outcomes", type=Path, required=True)
        parser.add_argument("--models", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--single-models", type=Path, required=True)
        parser.add_argument("--seeds", type=int, nargs="+", default=[41])
        parser.add_argument("--candidates", type=int, choices=[1, 2], default=1)
        parser.add_argument(
            "--policies",
            nargs="+",
            default=[
                "classifier",
                "diffusion",
                "guided_classifier",
                "guided_diffusion",
                "adaptive_diffusion",
            ],
        )
        args = parser.parse_args()
        allowed = {
            "classifier",
            "diffusion",
            "guided_classifier",
            "guided_diffusion",
            "adaptive_diffusion",
        }
        if (
            not args.policies
            or set(args.policies) - allowed
            or len(set(args.seeds)) != len(args.seeds)
        ):
            parser.error("Invalid policies or repeated seeds")
        p = load_plugin()
        temporal = importlib.import_module(p.__name__ + ".planning.temporal_diffusion")
        plain = importlib.import_module(p.__name__ + ".planning.diffusion_scheduler")
        audit = importlib.import_module(p.__name__ + ".planning.usability_dataset")
        scene = importlib.import_module(p.__name__ + ".scenarios.compute_motion")
        geometry = importlib.import_module(p.__name__ + ".scenarios.diffusion_data")
        data = json.loads(args.outcomes.read_text())
        audit.validate_outcomes(data)
        old = temporal.UsabilityModel.load(ROOT / "models/behavior_usability/usability.npz")
        new = temporal.UsabilityModel.load(args.models / "usability.npz")
        single = temporal.UsabilityModel.load(args.single_models / "usability.npz")
        test_ids = set(data["splits"]["test"])
        for model in (old, new, single):
            fitted = set(model.metadata["splits"]["train"]) | set(
                model.metadata["splits"]["validation"]
            )
            if test_ids & fitted:
                raise ValueError("Fitted completion geometry in evaluation")
        if hashlib.sha256(args.outcomes.read_bytes()).hexdigest() != new.metadata["source_sha256"]:
            raise ValueError("Wrong ensemble outcomes")
        args.output.mkdir(parents=True, exist_ok=False)
        runtime, calibration = scene.calibrate(3)
        protocol = [r for r in data["protocol"]["records"] if r["split"] == "test"]
        if {r["id"] for r in protocol} != test_ids:
            raise ValueError("Incomplete test protocol")
        if len(protocol) % args.candidates:
            raise ValueError("Test groups must divide evenly into candidate sets")
        candidate_sets = [
            protocol[i : i + args.candidates] for i in range(0, len(protocol), args.candidates)
        ]
        result = dict(
            candidate_count=args.candidates,
            composite_protocol="Adjacent test groups in saved order; entries 4 and 13 m, initial speed 2 m/s, deadline 50 s. No outcome-based selection."
            if args.candidates == 2
            else None,
            probabilities=probability_comparison(data, old, new, single),
            calibration=calibration,
            outcomes_sha256=hashlib.sha256(args.outcomes.read_bytes()).hexdigest(),
            budgets_sha256=hashlib.sha256((args.models / "budgets.json").read_bytes()).hexdigest(),
            physics_dt=0.1,
            reports=[],
            complete=False,
            source_hashes={
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for folder in ("planning", "execution", "parking", "scenarios", "tools")
                for f in (ROOT / folder).glob("*.py")
            },
        )
        for seed in args.seeds:
            for i, records in enumerate(candidate_sets):
                record = records[0]
                items, obstacles = [], []
                for j, candidate in enumerate(records):
                    entry = candidate["entry"] if args.candidates == 1 else 4.0 + 9 * j
                    item, obs = geometry.geometry_option(candidate, entry, f"bay_{j}")
                    items.append(item)
                    obstacles.extend(obs)
                deadline = (
                    next(r["deadline"] for r in data["records"] if r["geometry_id"] == record["id"])
                    if args.candidates == 1
                    else 50.0
                )
                velocity = record["velocity"] if args.candidates == 1 else 2.0
                policies = (
                    args.policies[i % len(args.policies) :]
                    + args.policies[: i % len(args.policies)]
                )
                for mode in policies:
                    actor = (
                        ROOT
                        / "models/behavior_diffusion"
                        / ("classifier.npz" if "classifier" in mode else "d3pm.npz")
                    )

                    def factory(r, cp=actor, label=mode):
                        if label in temporal.TEMPORAL_POLICIES:
                            return temporal.TemporalDiffusionScheduler(
                                r,
                                cp,
                                args.models / "usability.npz",
                                args.models / "budgets.json"
                                if label == "adaptive_diffusion"
                                else None,
                                seed=seed,
                            )
                        return plain.DiffusionComputeScheduler(r, cp, seed=seed)

                    report = scene.run_episode(
                        runtime,
                        policy=mode,
                        options=items,
                        dt=0.1,
                        deadline=deadline,
                        initial_velocity=velocity,
                        scheduler_factory=factory,
                        observation_fn=lambda t, obs=obstacles: obs,
                    )
                    name = f"{record['id']}-{mode}-{seed}.json"
                    (args.output / name).write_text(json.dumps(report, allow_nan=False) + "\n")
                    report.pop("trace")
                    result["reports"].append(
                        dict(
                            report,
                            geometry_id=record["id"],
                            candidate_geometry_ids=[c["id"] for c in records],
                            seed=seed,
                            deadline=deadline,
                            file=name,
                        )
                    )
                    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(record["id"], mode, report["state"], report["reason"], flush=True)
        result["complete"] = True
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

    if __name__ == "__main__":
        main()
