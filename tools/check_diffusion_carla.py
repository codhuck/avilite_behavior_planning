"""Compare frozen behavior selectors with AVLite tasks and CARLA vehicle physics."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT), str(ROOT.parent)]
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--host", default="localhost")
        parser.add_argument("--port", type=int, default=2000)
        parser.add_argument(
            "--methods",
            nargs="+",
            default=[
                "legacy_diffusion",
                "refined_diffusion",
                "refined_classifier",
            ],
        )
        parser.add_argument("--cases", nargs="+", default=["open", "occupied_near", "delayed"])
        parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42])
        parser.add_argument("--deadline", type=float, default=120)
        parser.add_argument(
            "--no-goal-prefilter",
            action="store_true",
            help="Ablate early goal rejection; path/handover safety checks remain",
        )
        args = parser.parse_args()
        paths = {
            "legacy_diffusion": ROOT / "models/behavior_diffusion/d3pm.npz",
            "refined_diffusion": ROOT / "models/behavior_diffusion_refined/d3pm.npz",
            "refined_classifier": ROOT / "models/behavior_diffusion_refined/classifier.npz",
        }
        if (
            not args.methods
            or any(m not in paths for m in args.methods)
            or any(c not in {"open", "occupied_near", "delayed"} for c in args.cases)
        ):
            parser.error("Unknown method or case")
        import carla
        from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
        from avlite.c40_execution.c49_settings import ExecutionSettingsSchema
        from check_parking_carla import PAD

        p = load_plugin()
        scene = importlib.import_module(p.__name__ + ".scenarios.compute_motion")
        bridge = importlib.import_module(p.__name__ + ".scenarios.compute_carla")
        sched = importlib.import_module(p.__name__ + ".planning.diffusion_scheduler")
        client = carla.Client(args.host, args.port)
        client.set_timeout(40)
        previous_world = client.get_world()
        if len(previous_world.get_actors().filter("vehicle.*")):
            raise RuntimeError("Exclusive CARLA server required; vehicles already present")
        args.output.mkdir(parents=True, exist_ok=False)
        protocol = dict(
            simulator="CARLA",
            server_version=client.get_server_version(),
            client_version=client.get_client_version(),
            original_map=previous_world.get_map().name,
            map="generated flat OpenDRIVE pad",
            dt=0.05,
            deadline=args.deadline,
            observations="ground-truth localization and parked vehicle footprints; no sensor detector",
            planning_envelope=[4.5, 1.8],
            require_model_dispatch=True,
            goal_prefilter=not args.no_goal_prefilter,
            initial_speed=0,
            methods=args.methods,
            cases=args.cases,
            seeds=args.seeds,
            injected_worker_delay_seconds={"delayed": 4.0},
            inference_cap_seconds=0.05,
            draws=24,
            model_sha256={
                m: hashlib.sha256(paths[m].read_bytes()).hexdigest() for m in args.methods
            },
            source_sha256={
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for folder in ("planning", "execution", "parking", "scenarios", "tools")
                for f in (ROOT / folder).glob("*.py")
            },
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        world = client.generate_opendrive_world(PAD)
        old_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
        settings.no_rendering_mode = True
        world.apply_settings(settings)
        summary = dict(protocol=protocol, complete=False, reports=[])
        try:
            ego = EgoState()
            probe = bridge.ComputeCarlaWorld(
                ego,
                PerceptionModel(ego_vehicle=ego),
                scene.ParkingController(),
                ExecutionSettingsSchema(),
                world=world,
            )
            try:
                geometry = dict(probe.vehicle_geometry)
            finally:
                probe.close()
            summary["vehicle_geometry"] = geometry

            def calibration_snapshot(effort):
                return dict(
                    scene.worker_snapshot(bridge.make_carla_options()[0], effort),
                    length=geometry["length"],
                    width=geometry["width"],
                    rear_offset=geometry["rear_offset"],
                )

            runtime, calibration = scene.calibrate(3, snapshot_factory=calibration_snapshot)
            summary["calibration"] = calibration
            runtime.save(args.output / "runtime.json")
            for i, seed in enumerate(args.seeds):
                for j, case in enumerate(args.cases):
                    k = (i + j) % len(args.methods)
                    for method in args.methods[k:] + args.methods[:k]:
                        active = []

                        def factory(*a, **kw):
                            w = bridge.ComputeCarlaWorld(
                                *a, **kw, world=world, occupied=case == "occupied_near"
                            )
                            active.append(w)
                            return w

                        try:
                            report = scene.run_episode(
                                runtime,
                                policy="classifier"
                                if method.endswith("classifier")
                                else "diffusion",
                                case="open",
                                dt=0.05,
                                deadline=args.deadline,
                                initial_velocity=0,
                                prefilter_goals=not args.no_goal_prefilter,
                                options=bridge.make_carla_options(),
                                scheduler_factory=lambda r: sched.DiffusionComputeScheduler(
                                    r, paths[method], seed=seed, overhead_budget=0.05
                                ),
                                injected_delay=4.0 if case == "delayed" else 0.0,
                                world_factory=factory,
                                observation_fn=lambda t: active[0].obstacles(t),
                            )
                        finally:
                            for w in active:
                                w.close()
                        dispatches = [e for e in report["events"] if e["event"] == "dispatch"]
                        expected_source = (
                            "classifier" if method.endswith("classifier") else "diffusion"
                        )
                        report["model_executed"] = bool(dispatches) and all(
                            e["selector"].get("source") == expected_source for e in dispatches
                        )
                        report.update(method=method, scenario=case, seed=seed)
                        filename = f"{case}-{method}-{seed}.json"
                        (args.output / filename).write_text(
                            json.dumps(report, allow_nan=False) + "\n"
                        )
                        report.pop("trace")
                        summary["reports"].append(dict(report, file=filename))
                        (args.output / "summary.json").write_text(
                            json.dumps(summary, indent=2) + "\n"
                        )
                        if not report["model_executed"]:
                            raise RuntimeError(
                                "Model did not execute throughout episode; see saved trace"
                            )
                        print(
                            case,
                            method,
                            seed,
                            report["state"],
                            report["reason"],
                            round(report["simulated_seconds"], 2),
                            flush=True,
                        )
            summary["complete"] = True
        finally:
            world.apply_settings(old_settings)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if __name__ == "__main__":
        main()
