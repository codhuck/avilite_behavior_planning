"""Run measured asynchronous planning inside AVLite's BasicSim executor."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--policies", nargs="+", default=["early", "stop", "slow", "compute_only", "joint"]
        )
        parser.add_argument(
            "--cases",
            nargs="+",
            default=["open", "coarse_failure", "missed_near", "changed_obstacle"],
        )
        parser.add_argument("--deadline", type=float, default=110.0)
        parser.add_argument("--repeats", type=int, default=1)
        parser.add_argument("--calibration-repeats", type=int, default=3)
        parser.add_argument("--models", type=Path, default=ROOT / "models/behavior_diffusion")
        parser.add_argument(
            "--usability-models", type=Path, default=ROOT / "models/behavior_usability"
        )
        parser.add_argument(
            "--injected-delay",
            type=float,
            default=0.0,
            help="Explicit stress delay in each worker; not solver runtime",
        )
        args = parser.parse_args()
        if not 1 <= args.repeats <= 20:
            parser.error("repeats must be in [1, 20]")
        plugin = load_plugin()
        experiment = importlib.import_module(plugin.__name__ + ".scenarios.compute_motion")
        if any(p not in experiment.POLICIES for p in args.policies):
            parser.error("unknown policy")
        for case in args.cases:
            experiment.make_options(case)
        args.output.mkdir(parents=True, exist_ok=False)
        model, calibration = experiment.calibrate(args.calibration_repeats)
        model.save(args.output / "runtime.json")
        (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        reports = []
        for repeat in range(args.repeats):
            # Rotate method order to reduce systematic startup/load-order effects.
            policies = (
                args.policies[repeat % len(args.policies) :]
                + args.policies[: repeat % len(args.policies)]
            )
            for case in args.cases:
                for policy in policies:
                    factory = None
                    if policy in {
                        "diffusion",
                        "classifier",
                        "guided_diffusion",
                        "adaptive_diffusion",
                        "guided_classifier",
                    }:
                        module = importlib.import_module(
                            plugin.__name__ + ".planning.diffusion_scheduler"
                        )
                        checkpoint = args.models / (
                            "classifier.npz"
                            if policy in {"classifier", "guided_classifier"}
                            else "d3pm.npz"
                        )

                        def factory(r, cp=checkpoint, sd=repeat):
                            return module.DiffusionComputeScheduler(r, cp, seed=sd)

                        if policy.startswith(("guided_", "adaptive_")):
                            temporal = importlib.import_module(
                                plugin.__name__ + ".planning.temporal_diffusion"
                            )

                            def factory(r, cp=checkpoint, sd=repeat, mode=policy):
                                return temporal.TemporalDiffusionScheduler(
                                    r,
                                    cp,
                                    args.usability_models / "usability.npz",
                                    args.usability_models / "budgets.json"
                                    if mode == "adaptive_diffusion"
                                    else None,
                                    seed=sd,
                                )

                    report = experiment.run_episode(
                        model,
                        policy=policy,
                        deadline=args.deadline,
                        case=case,
                        injected_delay=args.injected_delay,
                        scheduler_factory=factory,
                    )
                    name = f"{case}-{policy}-{repeat}.json"
                    (args.output / name).write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n"
                    )
                    report.pop("trace")
                    report["file"] = name
                    reports.append(report)
                    print(
                        case,
                        policy,
                        report["state"],
                        report["reason"],
                        f"{report['simulated_seconds']:.2f}s sim",
                        flush=True,
                    )
        sources = {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in ("planning", "execution", "parking", "scenarios", "tools")
            for path in sorted((ROOT / folder).glob("*.py"))
        }
        summary = dict(
            protocol="BasicSim; geometric observations; wall-paced during outstanding work",
            python=sys.version,
            platform=platform.platform(),
            sources=sources,
            limitations=[
                "straight surveyed approaches",
                "static observed polygons",
                "no CARLA sensor validation",
                "runtime quantiles are empirical",
                "injected latency is separately labeled",
            ],
            reports=reports,
        )
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )

    if __name__ == "__main__":
        main()
