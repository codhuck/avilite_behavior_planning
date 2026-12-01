"""Train on physical replay branches and evaluate complete shuttle missions."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--episodes", type=int, default=8)
        parser.add_argument(
            "--regime", choices=("correlated", "independent", "both"), default="both"
        )
        parser.add_argument(
            "--training",
            type=Path,
            help="Reuse recorded physical training batches; checkpoint identities are rechecked",
        )
        parser.add_argument("--budgets", type=float, nargs="+", default=[100.0])
        parser.add_argument(
            "--extensions",
            action="store_true",
            help="Also run early-credit and passenger-response experiments",
        )
        args = parser.parse_args()
        plugin = load_plugin()
        experiment = importlib.import_module(plugin.__name__ + ".scenarios.mission_experiment")
        regimes = ("correlated", "independent") if args.regime == "both" else (args.regime,)
        if len(regimes) == 2:
            args.output.mkdir(parents=True, exist_ok=False)
        models = {}
        for regime in regimes:
            output = args.output / regime if len(regimes) == 2 else args.output
            training = (
                args.training / regime / "training.json"
                if args.training and len(regimes) == 2
                else args.training
            )
            model, report = experiment.campaign(
                output,
                args.episodes,
                regime,
                training_file=training,
                budgets=tuple(args.budgets),
                progress=lambda message: print(message, flush=True),
            )
            models[regime] = model
            print(regime, json.dumps(report["by_budget"], indent=2), flush=True)
            if any(row["collisions"] or row["boundary_violations"] for row in report["runs"]):
                raise SystemExit("Physical safety audit failed")
        if args.extensions:
            extension = importlib.import_module(plugin.__name__ + ".scenarios.mission_extensions")
            extension.extensions_study(args.output / "extensions", models.get("correlated", model))
        files = [
            *ROOT.glob("missions/*.py"),
            ROOT / "execution/recovery_mission.py",
            *ROOT.glob("scenarios/mission_*.py"),
            Path(__file__),
        ]
        (args.output / "sources.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in files
                },
                indent=2,
            )
            + "\n"
        )

    if __name__ == "__main__":
        main()
