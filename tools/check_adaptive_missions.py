"""Fit a mission observation model and compare recovery policies on held-out seeds."""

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
        parser.add_argument("--seeds", type=int, default=10)
        parser.add_argument("--regime", choices=("correlated", "independent"), default="correlated")
        args = parser.parse_args()
        if args.seeds < 1:
            parser.error("--seeds must be positive")
        args.output.mkdir(parents=True, exist_ok=False)
        plugin = load_plugin()
        experiment = importlib.import_module(plugin.__name__ + ".scenarios.task_recovery")
        model, result = experiment.campaign(
            range(args.seeds), correlated=args.regime == "correlated"
        )
        result["source_sha256"] = {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "planning/task_model.py",
                "planning/task_planner.py",
                "execution/adaptive_mission.py",
                "scenarios/task_recovery.py",
            )
        }
        model.save(args.output / "model.json")
        (args.output / "report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result["summary"], indent=2))

    if __name__ == "__main__":
        main()
