"""Prepare and run Town10HD urban fixtures with an explicit execution backend."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--map", type=Path, default=ROOT.parent / "avlite/data/Town10HD_Opt.xodr"
        )
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--seeds", type=int, nargs="+", default=[301, 302])
        parser.add_argument("--speeds", type=float, nargs="+", default=[5, 8])
        parser.add_argument("--cases", nargs="+", default=None)
        parser.add_argument("--prepare-only", action="store_true")
        parser.add_argument("--backend", choices=["basicsim", "carla"], default="basicsim")
        parser.add_argument("--port", type=int, default=2000)
        parser.add_argument(
            "--control-profile",
            choices=["baseline", "urban"],
            default="baseline",
            help="Town10 CARLA only. Urban starts braking earlier and ramps acceleration.",
        )
        parser.add_argument("--record", action="store_true")
        parser.add_argument(
            "--free-traffic",
            action="store_true",
            help="Let CARLA choose background routes and lane changes",
        )
        parser.add_argument(
            "--clear-branch",
            action="store_true",
            help="Separate 180 s bus/queue test with the obstacle 10 m farther and traffic spawned outside the junction",
        )
        parser.add_argument(
            "--upstream",
            action="store_true",
            help="Start before the last upstream fork with the same traffic and destination",
        )
        parser.add_argument(
            "--walkers",
            choices=["curb", "together", "staggered"],
            help="Matched pedestrian conditions at the first upstream diversion crosswalk",
        )
        args = parser.parse_args()
        if args.control_profile != "baseline" and args.backend != "carla":
            parser.error("--control-profile urban requires --backend carla")
        if args.walkers and not args.upstream:
            parser.error("--walkers requires --upstream")
        if args.free_traffic and args.backend != "carla":
            parser.error("--free-traffic requires --backend carla")
        plugin = load_plugin()
        urban = importlib.import_module(plugin.__name__ + ".scenarios.urban_town")
        runner = importlib.import_module(plugin.__name__ + ".scenarios.runner")
        physical = (
            importlib.import_module(plugin.__name__ + ".scenarios.urban_carla")
            if args.backend == "carla"
            else None
        )
        cases = urban.CASES if args.cases is None else args.cases
        if not set(cases) <= set(urban.CASES) or any(not 0 < v <= 10 for v in args.speeds):
            parser.error("Invalid scene or city speed")
        blocked_cases = {"stopped_bus", "queue_spillback"}
        if args.upstream and (
            args.clear_branch or not set(cases) <= blocked_cases or physical is None
        ):
            parser.error(
                "--upstream requires explicit CARLA bus/queue cases without --clear-branch"
            )
        if args.clear_branch and (not set(cases) <= blocked_cases or physical is None):
            parser.error("--clear-branch needs CARLA and explicit bus or queue cases")
        for values in (cases, args.seeds, args.speeds):
            if len(values) != len(set(values)):
                parser.error("Duplicate coordinates")
        args.output.mkdir(parents=True, exist_ok=False)
        identity = runner.source_identity()
        summary = dict(
            complete=False,
            backend="AVLite BasicSim on Town10HD geometry"
            if physical is None
            else "AVLite with CARLA Town10 physics",
            carla_verified=False,
            prepare_only=args.prepare_only,
            free_traffic=args.free_traffic,
            upstream=args.upstream,
            control_profile=args.control_profile,
            walkers=args.walkers,
            source_identity=identity["fingerprint"],
            reports=[],
        )
        (args.output / "sources.json").write_text(json.dumps(identity, indent=2) + "\n")
        for case in cases:
            for seed in args.seeds:
                for speed in args.speeds:
                    name = f"{case}-{seed}-{speed:g}"
                    folder = args.output / name
                    folder.mkdir()
                    (args.output / "in_flight.json").write_text(
                        json.dumps(dict(case=case, seed=seed, speed=speed))
                    )
                    spec, layout = urban.prepare(
                        args.map, folder, case, seed, speed, clear_branch=args.clear_branch
                    )
                    if physical is not None:
                        if case in blocked_cases:
                            importlib.import_module(
                                plugin.__name__ + ".scenarios.urban_detour"
                            ).attach_detour(spec, layout, upstream=args.upstream)
                        if args.walkers:
                            urban.add_detour_walkers(spec, layout, args.walkers)
                        layout["free_traffic"] = args.free_traffic
                        layout["control_profile"] = args.control_profile
                        data = spec.model_dump()
                        data.update(
                            backend="carla",
                            carla=dict(port=args.port, timeout=60, no_rendering=not args.record),
                        )
                        spec = type(spec).model_validate(data)
                    (folder / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
                    (folder / "scenario.json").write_text(spec.model_dump_json(indent=2) + "\n")
                    if args.prepare_only:
                        summary["reports"].append(
                            dict(name=name, case=case, seed=seed, speed=speed)
                        )
                        continue
                    result = runner.run_scenario(
                        spec,
                        folder / "run",
                        identity=identity,
                        sampled={"control_profile": args.control_profile} if physical else None,
                        backend_factory=lambda s: (
                            urban.UrbanTownScenario(s, layout)
                            if physical is None
                            else physical.UrbanCarlaScenario(
                                s, layout, folder / "drive.mp4" if args.record else None
                            )
                        ),
                    )
                    summary["reports"].append(
                        dict(name=name, case=case, seed=seed, speed=speed, result=result)
                    )
                    (args.output / "summary.json").write_text(
                        json.dumps(summary, indent=2, default=str) + "\n"
                    )
                    print(name, result["status"], result.get("failures", []), flush=True)
        summary["complete"] = True
        summary["carla_verified"] = (
            physical is not None
            and not args.prepare_only
            and all(
                r["result"].get("carla_version") and r["result"]["status"] != "error"
                for r in summary["reports"]
            )
        )
        summary["sources_unchanged"] = (
            identity["fingerprint"] == runner.source_identity()["fingerprint"]
        )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        (args.output / "in_flight.json").unlink()
        if not summary["sources_unchanged"]:
            return 2
        return (
            int(any(not r["result"]["passed"] for r in summary["reports"]))
            if not args.prepare_only
            else 0
        )

    if __name__ == "__main__":
        raise SystemExit(main())
