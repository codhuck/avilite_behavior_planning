"""Run native AVLite repair trials; retain failures, traces and source hashes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    import zipfile
    from contextlib import contextmanager, nullcontext
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    @contextmanager
    def carla_session():
        import carla
        from check_parking_carla import PAD

        client = carla.Client("127.0.0.1", 2000)
        client.set_timeout(60)
        original = client.get_world()
        if any(original.get_actors().filter(p) for p in ("vehicle.*", "walker.*", "sensor.*")):
            raise RuntimeError("Exclusive empty CARLA world required; no actors were removed")
        old_map, old_settings = original.get_map(), original.get_settings()
        old_name, old_xodr = old_map.name, old_map.to_opendrive()
        pad = PAD.replace('"120"', '"1200"').replace('a="30"', 'a="100"')
        world = None
        try:
            world = client.generate_opendrive_world(pad)
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            settings.no_rendering_mode = True
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            world.apply_settings(settings)
            yield world
        finally:
            # Restore the prior empty map and settings even after a failed trial.
            maps = client.get_available_maps()
            target = next((m for m in maps if m.endswith(old_name.split("/")[-1])), None)
            restored = (
                client.load_world(target) if target else client.generate_opendrive_world(old_xodr)
            )
            restored.apply_settings(old_settings)

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", required=True, type=Path)
        parser.add_argument("--backend", choices=("basicsim", "carla"), default="basicsim")
        parser.add_argument(
            "--cases",
            nargs="+",
            default=["clear", "bus_return", "closing_gap", "exit_blocked", "pedestrian", "dropout"],
        )
        parser.add_argument("--policies", nargs="+", default=["dependency"])
        parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
        parser.add_argument("--model", type=Path)
        parser.add_argument("--calibration", type=Path)
        parser.add_argument("--budget", type=float, default=0.4)
        parser.add_argument("--lead", type=float, default=1.0)
        parser.add_argument("--horizon", type=float, default=120.0)
        parser.add_argument("--samples", type=int, default=24)
        parser.add_argument("--bus-x", type=float, default=75.0)
        parser.add_argument("--scope", choices=("current", "dependency", "full"))
        parser.add_argument("--feedback-rounds", type=int, choices=range(5), default=2)
        args = parser.parse_args()
        package = load_plugin().__name__
        bench = importlib.import_module(package + ".scenarios.plan_repair")
        search = importlib.import_module(package + ".planning.repair_search")
        model_api = importlib.import_module(package + ".planning.repair_model")
        if any(c not in bench.CASES for c in args.cases) or any(
            p not in search.POLICIES for p in args.policies
        ):
            parser.error("Unknown case or policy")
        if any(len(x) != len(set(x)) for x in (args.cases, args.policies, args.seeds)):
            parser.error("Duplicate trial coordinates")
        if not (
            0.01 <= args.budget <= 5
            and 0.15 <= args.lead <= 3
            and 0 < args.horizon <= 300
            and 65 <= args.bus_x <= 140
            and 1 <= args.samples <= 128
        ):
            parser.error("Unsupported timing, geometry or sample budget")
        model = model_api.RepairModel.load(args.model) if args.model else None
        calibration = json.loads(args.calibration.read_text()) if args.calibration else None
        if any(p in {"diffusion", "ar", "adaptive"} for p in args.policies) and model is None:
            parser.error("Learned policy requires --model")
        if model is not None and any(
            p in {"diffusion", "ar", "adaptive"}
            and model.kind != ("ar" if p == "ar" else "diffusion")
            for p in args.policies
        ):
            parser.error("Checkpoint kind does not match policy")
        if "adaptive" in args.policies and (
            calibration is None or calibration.get("model_digest") != model.digest
        ):
            parser.error("Adaptive policy requires matching --calibration")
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
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            sources=sources,
            core_sources=core_sources,
            python=sys.version,
            platform=platform.platform(),
            model_digest=None if model is None else model.digest,
            limitations=[
                "finite four-slot vocabulary",
                "observed simulator tracks",
                "constant velocity forecast",
                "no real-time guarantee",
                "CARLA uses a physical pad, not Town traffic semantics",
            ],
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        with zipfile.ZipFile(args.output / "sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(ROOT / name, name)
            for name in core_sources:
                archive.write(core_root / name, "avlite-core/" + name)
        summaries = []
        with carla_session() if args.backend == "carla" else nullcontext(None) as world:
            for policy in args.policies:
                for case in args.cases:
                    for seed in args.seeds:
                        factory = None
                        if world is not None:
                            bridge = importlib.import_module(package + ".scenarios.repair_carla")
                            scene = bench.RepairScene(case, seed, args.bus_x)

                            def factory(ego, **kwargs):
                                return bridge.RepairCarlaWorld(
                                    ego, **kwargs, world=world, scene=scene
                                )

                        try:
                            result = bench.run_trial(
                                case,
                                seed=seed,
                                policy=policy,
                                model=model,
                                calibration=calibration,
                                budget=args.budget,
                                lead=args.lead,
                                samples=args.samples,
                                bus_x=args.bus_x,
                                horizon=args.horizon,
                                world_factory=factory,
                                scope_override=args.scope,
                                feedback_rounds=args.feedback_rounds,
                            )
                        except Exception as error:
                            result = dict(
                                case=case,
                                seed=seed,
                                policy=policy,
                                passed=False,
                                error=type(error).__name__,
                                message=str(error),
                            )
                        (args.output / f"{policy}-{case}-{seed}.json").write_text(
                            json.dumps(result) + "\n"
                        )
                        summary = {k: v for k, v in result.items() if k not in ("trace", "events")}
                        summaries.append(summary)
                        print(json.dumps(summary), flush=True)
                        (args.output / "summary.json").write_text(
                            json.dumps(summaries, indent=2) + "\n"
                        )

    if __name__ == "__main__":
        main()
