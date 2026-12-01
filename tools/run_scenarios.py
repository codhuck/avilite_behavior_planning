"""Run, compare or replay declarative scenarios through AVLite."""

# ruff: noqa: E402 -- tools must not run while AVLite discovers plugin modules
if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import logging
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        run = commands.add_parser("run", help="Run one resolved scenario")
        run.add_argument("scenario", type=Path)
        run.add_argument("--seed", type=int)
        run.add_argument("--strategy", choices=["road-rules", "road-tree"])
        repeat = commands.add_parser("replay", help="Replay saved inputs and check trace identity")
        repeat.add_argument("manifest", type=Path)
        repeat.add_argument("--allow-source-change", action="store_true")
        suite = commands.add_parser("suite", help="Compare the same parameter realizations")
        suite.add_argument("scenarios", nargs="+", type=Path)
        suite.add_argument("--seeds", type=int, nargs="+", default=[0])
        suite.add_argument(
            "--strategies",
            nargs="+",
            choices=["road-rules", "road-tree"],
            default=["road-rules", "road-tree"],
        )
        search = commands.add_parser("search", help="Explore seeded cases until a driving failure")
        search.add_argument("scenario", type=Path)
        search.add_argument("--trials", type=int, default=8)
        search.add_argument("--start-seed", type=int, default=0)
        search.add_argument(
            "--strategies",
            nargs="+",
            choices=["road-rules", "road-tree"],
            default=["road-rules", "road-tree"],
        )
        minimize = commands.add_parser(
            "minimize", help="Remove irrelevant actors/faults from a reproducible failure"
        )
        minimize.add_argument("manifest", type=Path)
        minimize.add_argument("--max-runs", type=int, default=16)
        minimize.add_argument(
            "--target",
            choices=[
                "completion",
                "collisions",
                "red_light_entries",
                "occupied_crossing_entries",
                "stop_sign_violations",
                "max_acceleration_mps2",
                "max_deceleration_mps2",
                "max_abs_jerk_mps3",
                "offroad_seconds",
                "stopped_seconds",
            ],
        )
        report = commands.add_parser(
            "report", help="Build an offline HTML viewer and comparison files"
        )
        report.add_argument("directory", type=Path)
        for command in (run, repeat, suite, search, minimize):
            command.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        logging.basicConfig(level=logging.ERROR)
        plugin = load_plugin()
        module = importlib.import_module(plugin.__name__ + ".scenarios.runner")
        try:
            if args.command == "run":
                spec, sampled = module.load_scenario(args.scenario, args.seed, args.strategy)
                result = module.run_scenario(spec, args.output, sampled)
            elif args.command == "replay":
                result = module.replay(args.manifest, args.output, args.allow_source_change)
            elif args.command == "search":
                campaign = importlib.import_module(plugin.__name__ + ".scenarios.campaign")
                result = campaign.search(
                    args.scenario, args.output, args.trials, args.start_seed, args.strategies
                )
            elif args.command == "minimize":
                campaign = importlib.import_module(plugin.__name__ + ".scenarios.campaign")
                reduced = campaign.minimize(args.manifest, args.output, args.max_runs, args.target)
                result = dict(passed=reduced["preserved"], reduction=reduced, total=reduced["runs"])
            elif args.command == "report":
                reporting = importlib.import_module(plugin.__name__ + ".scenarios.report")
                print(reporting.write_report(args.directory))
                return
            else:
                if len(args.scenarios) * len(args.seeds) * len(args.strategies) > 128:
                    parser.error("Limit each suite to 128 runs")
                result = module.run_suite(args.scenarios, args.seeds, args.strategies, args.output)
            reporting = importlib.import_module(plugin.__name__ + ".scenarios.report")
            reporting.write_report(
                args.output / "minimal" if args.command == "minimize" else args.output
            )
        except (ValueError, OSError, KeyError) as error:
            parser.exit(2, f"Scenario input error: {error}\n")
        print(
            json.dumps(
                dict(
                    passed=result["passed"],
                    output=str(args.output),
                    failures=result.get("failures", []),
                    total=result.get("total", 1),
                ),
                indent=2,
            )
        )
        raise SystemExit(0 if result["passed"] else 1)

    if __name__ == "__main__":
        main()
