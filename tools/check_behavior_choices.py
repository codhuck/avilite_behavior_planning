"""Run the fixed behavior-choice matrix with incremental, non-overwritten results."""

# ruff: noqa: E402 -- explicit checkout before strategy imports
if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import sys
    import tempfile
    import time
    import traceback
    from dataclasses import asdict
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin
    from _sources import source_files
    from check_rule_behavior import run_parking
    from prepare_mission_profiles import prepare

    plugin = load_plugin()
    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--cases", nargs="*", help="Exact case names; omitted means the full matrix"
        )
        parser.add_argument("--backend", choices=["basicsim", "carla"], default="basicsim")
        parser.add_argument("--port", type=int, default=2100)
        args = parser.parse_args()
        cases = {case.name: case for case in scenes.choice_cases()}
        parking = {
            f"parking-{mode}": mode
            for mode in ("perpendicular_forward", "perpendicular_reverse", "parallel")
        }
        requested = args.cases if args.cases is not None else [*cases, *parking]
        if (
            not requested
            or len(requested) != len(set(requested))
            or set(requested) - cases.keys() - parking.keys()
        ):
            parser.error("Select unique names from the declared matrix")
        if args.output.exists():
            parser.error("Choose a new output directory; previous evidence is never overwritten")
        args.output.mkdir(parents=True)
        manifest = dict(
            backend=args.backend,
            cases=[
                asdict(cases[k])
                if k in cases
                else dict(name=k, family="parking", mode=parking[k], occupied_until=25)
                for k in requested
            ],
            source_hashes={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source_files(ROOT)
            },
        )
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        logging.basicConfig(level=logging.ERROR)
        results = []
        for name in requested:
            started = time.monotonic()
            world = None
            try:
                if args.backend == "carla":
                    backend = importlib.import_module(
                        plugin.__name__ + ".scenarios.behavior_choices_carla"
                    )
                    world = backend.ChoiceCarlaSession(args.port)
                    world.start()
                if name in cases:
                    fixture = scenes.BehaviorChoiceFixture(cases[name])
                    if world is not None:
                        fixture.ex.world = world.create_world(fixture.ex)
                    result = fixture.run()
                else:
                    with tempfile.TemporaryDirectory(prefix="avlite-choice-parking-") as temp:
                        profiles = prepare(temp)
                        profile = next(p for p in profiles if p.stem == "mission-" + parking[name])
                        result = run_parking(
                            profile,
                            occupied_until=25,
                            world_factory=world.create_world if world else None,
                        )
            except Exception as error:
                result = dict(
                    passed=False,
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )
            finally:
                if world is not None:
                    try:
                        world.close()
                    except Exception as error:
                        result["passed"] = False
                        result["cleanup_error"] = str(error)
            result.update(name=name, backend=args.backend, wall_seconds=time.monotonic() - started)
            if world is not None and hasattr(world, "bridge"):
                result["carla_version"] = world.session.version
                result["collision_events"] = list(world.bridge.contacts)
                if result["collision_events"]:
                    result["passed"] = False
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
            summary = {
                k: v for k, v in result.items() if k not in {"telemetry", "history", "traceback"}
            }
            results.append(summary)
            (args.output / "summary.json").write_text(
                json.dumps(
                    dict(
                        passed=all(r["passed"] for r in results) and len(results) == len(requested),
                        finished=len(results),
                        total=len(requested),
                        runs=results,
                    ),
                    indent=2,
                )
            )
            print(json.dumps(summary), flush=True)
        return 0 if all(r["passed"] for r in results) else 1

    if __name__ == "__main__":
        raise SystemExit(main())
