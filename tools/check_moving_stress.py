"""Stress moving handover at road speeds with physical CARLA or kinematic BasicSim."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    import zipfile
    from contextlib import contextmanager, nullcontext

    @contextmanager
    def carla_session():
        import carla
        from check_parking_carla import PAD

        client = carla.Client("127.0.0.1", 2000)
        client.set_timeout(40)
        current = client.get_world()
        actors = current.get_actors()
        if any(actors.filter(pattern) for pattern in ("vehicle.*", "walker.*", "sensor.*")):
            raise RuntimeError("Exclusive empty CARLA server required")
        pad = PAD.replace("120", "3000").replace("parking-pad", "moving-stress")
        world = client.generate_opendrive_world(pad)
        previous = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.no_rendering_mode = True
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        world.apply_settings(settings)
        try:
            yield world
        finally:
            world.apply_settings(previous)

    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--backend", choices=["basicsim", "carla"], default="carla")
        parser.add_argument(
            "--cases",
            nargs="+",
            default=[
                "clear",
                "dense_flow",
                "lead_brakes",
                "cut_in",
                "pedestrian_group",
                "stale_sensor",
            ],
        )
        parser.add_argument("--seeds", nargs="+", type=int, default=[201, 202])
        parser.add_argument("--speeds", nargs="+", type=float, default=[14, 22, 28, 33])
        parser.add_argument("--efforts", nargs="+", choices=["coarse", "full"], default=["coarse"])
        parser.add_argument("--lead", type=float, default=2)
        args = parser.parse_args()
        plugin = load_plugin()
        api = importlib.import_module(plugin.__name__ + ".scenarios.moving_maneuver")
        stress_api = importlib.import_module(plugin.__name__ + ".scenarios.moving_stress")
        if any(c not in stress_api.CASES for c in args.cases):
            parser.error("Unknown case")
        if any(not 13 <= v <= 34 for v in args.speeds) or not 0.3 <= args.lead <= 5:
            parser.error("Unsupported speed or lead")
        if any(
            len(items) != len(set(items))
            for items in (args.cases, args.seeds, args.speeds, args.efforts)
        ):
            parser.error("Duplicate trial coordinates would overwrite outcomes")
        with carla_session() if args.backend == "carla" else nullcontext(None) as world:
            run_matrix(args, api, stress_api, plugin, world)

    def run_matrix(args, api, stress_api, plugin, world):
        args.output.mkdir(parents=True, exist_ok=False)
        sources = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("planning", "execution", "scenarios", "tools")
            for p in sorted((ROOT / folder).glob("*.py"))
        }
        core_root = Path(importlib.import_module("avlite").__file__).resolve().parent
        core_sources = {
            str(p.relative_to(core_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(core_root.rglob("*.py"))
        }
        protocol = dict(
            backend=args.backend,
            cases=args.cases,
            seeds=args.seeds,
            speeds=args.speeds,
            efforts=args.efforts,
            lead_seconds=args.lead,
            sources=sources,
            core_sources=core_sources,
            python=sys.version,
            platform=platform.platform(),
            hypothesis="Moving contracts reject unusable results and accept continuous ones",
            limitations=[
                "straight corridor",
                "kinematic physics"
                if world is None
                else "CARLA vehicle physics on generated straight road",
                "geometric actor tracks",
                "no learned racing selector",
                "constant-velocity prediction",
                "one-shot task; no automatic recovery after braking",
            ],
        )
        if world is not None:
            import carla

            client = carla.Client("127.0.0.1", 2000)
            client.set_timeout(10)
            protocol["server_version"] = client.get_server_version()
            protocol["client_version"] = client.get_client_version()
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        with zipfile.ZipFile(args.output / "sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(ROOT / name, "plugin/" + name)
            for name in core_sources:
                archive.write(core_root / name, "avlite/" + name)
        reports = []
        for i, seed in enumerate(args.seeds):
            for case in args.cases:
                for speed in args.speeds:
                    efforts = (
                        args.efforts[i % len(args.efforts) :]
                        + args.efforts[: i % len(args.efforts)]
                    )
                    for effort in efforts:
                        name = f"{case}-{seed}-{speed:g}-{effort}.json"
                        attempt = dict(
                            case=case,
                            seed=seed,
                            speed=speed,
                            effort=effort,
                            lead=args.lead,
                            file=name,
                        )
                        (args.output / "in_flight.json").write_text(
                            json.dumps(attempt, indent=2) + "\n"
                        )
                        try:
                            course = stress_api.StressCourse(speed)
                            factory = None
                            if world is not None:
                                bridge = importlib.import_module(
                                    plugin.__name__ + ".scenarios.moving_carla"
                                )

                                def factory(*a, **kw):
                                    return bridge.MovingCarlaWorld(
                                        *a, **kw, world=world, course=course, case=case, seed=seed
                                    )

                            report = api.run_trial(
                                case,
                                seed=seed,
                                speed=speed,
                                effort=effort,
                                lead=args.lead,
                                stress=course,
                                world_factory=factory,
                            )
                        except BaseException as error:
                            attempt.update(
                                error=type(error).__name__, message=str(error), completed=False
                            )
                            (args.output / "interruption.json").write_text(
                                json.dumps(attempt, indent=2) + "\n"
                            )
                            raise
                        (args.output / name).write_text(
                            json.dumps(report, indent=2, allow_nan=False) + "\n"
                        )
                        report.pop("trace")
                        report["file"] = name
                        reports.append(report)
                        print(
                            case,
                            seed,
                            speed,
                            effort,
                            report["success"],
                            report["reason"],
                            flush=True,
                        )
                        (args.output / "summary.json").write_text(
                            json.dumps(
                                dict(complete=False, protocol=protocol, reports=reports),
                                indent=2,
                                allow_nan=False,
                            )
                            + "\n"
                        )
        unchanged = all(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
            for name, digest in sources.items()
        )
        core_unchanged = all(
            hashlib.sha256((core_root / name).read_bytes()).hexdigest() == digest
            for name, digest in core_sources.items()
        )
        (args.output / "in_flight.json").unlink(missing_ok=True)
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(
                    complete=True,
                    sources_unchanged=unchanged,
                    core_unchanged=core_unchanged,
                    protocol=protocol,
                    reports=reports,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    if __name__ == "__main__":
        main()
