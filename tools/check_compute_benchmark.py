"""Run paired, frozen computation/motion comparisons through AVLite executors."""

# Optional simulator imports and command execution must not run during discovery.
if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import platform
    import sys
    import zipfile
    from dataclasses import replace
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    from _bootstrap import load_plugin

    def save(path, data):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--simulator", choices=["basicsim", "carla"], default="basicsim")
        parser.add_argument("--layouts", nargs="+", type=int, default=[101, 102, 103, 104, 105])
        parser.add_argument("--policy-seeds", nargs="+", type=int, default=[41])
        parser.add_argument(
            "--methods",
            nargs="+",
            default=["early", "stop", "compute_only", "joint", "diffusion", "classifier"],
        )
        parser.add_argument(
            "--cases",
            nargs="+",
            default=["open", "occupied_near", "changed_obstacle", "delayed", "tight_deadline"],
        )
        parser.add_argument("--inference-cap", type=float, default=0.05)
        parser.add_argument("--calibration-repeats", type=int, default=3)
        parser.add_argument("--host", default="localhost")
        parser.add_argument("--port", type=int, default=2000)
        parser.add_argument("--plan-only", action="store_true")
        parser.add_argument(
            "--survival-study",
            action="store_true",
            help="Frozen duration guidance and an unannounced actuation change in CARLA",
        )
        args = parser.parse_args()
        plugin = load_plugin()
        bench = importlib.import_module(plugin.__name__ + ".scenarios.compute_benchmark")
        scene = importlib.import_module(plugin.__name__ + ".scenarios.compute_motion")
        learned = importlib.import_module(plugin.__name__ + ".planning.diffusion_scheduler")
        forecast = None
        methods, cases = bench.METHODS, bench.CASES
        if args.survival_study:
            if args.simulator != "carla":
                parser.error("The survival checkpoint is specific to CARLA")
            methods = (
                "diffusion",
                "classifier",
                "survival_diffusion",
                "survival_classifier",
                "survival_rule",
            )
            cases = ("open", "tight_deadline", "slowdown")
            if "--methods" not in sys.argv:
                args.methods = list(methods)
            if "--cases" not in sys.argv:
                args.cases = list(cases)
            if "--layouts" not in sys.argv:
                args.layouts = [301, 302, 303, 304, 305]
            if set(args.layouts) & {101, 102, 103, 104, 105}:
                parser.error("Development layouts are not a fresh evaluation")
            survival = importlib.import_module(plugin.__name__ + ".planning.execution_survival")
            guidance = importlib.import_module(plugin.__name__ + ".planning.survival_guidance")
            forecast = survival.ExecutionSurvivalModel.load(
                ROOT / "models/execution_survival/progress.json"
            )
        if any(m not in methods for m in args.methods) or any(c not in cases for c in args.cases):
            parser.error("Unknown method or scenario")
        for values in (args.layouts, args.policy_seeds, args.methods, args.cases):
            if not values or len(values) != len(set(values)):
                parser.error("Empty or repeated evaluation identifiers")
        if min(args.layouts + args.policy_seeds) < 0 or not 0 < args.inference_cap <= 1:
            parser.error("Invalid seed or inference cap")
        if 0 in args.layouts:
            parser.error("Layout 0 is reserved for runtime calibration")
        if not 1 <= args.calibration_repeats <= 50:
            parser.error("Invalid calibration repetitions")
        paths = {
            "diffusion": ROOT / "models/behavior_diffusion_refined/d3pm.npz",
            "classifier": ROOT / "models/behavior_diffusion_refined/classifier.npz",
        }
        if args.survival_study:
            paths.update(
                {k: ROOT / f"models/execution_survival/{k}.json" for k in ("progress", "age_only")}
            )
        trials = [
            replace(
                bench.ParkingTrial.generate(seed, "open" if case == "slowdown" else case), case=case
            )
            for seed in args.layouts
            for case in args.cases
        ]
        order = []
        for i, trial in enumerate(trials):
            for seed in args.policy_seeds:
                k = (i + seed) % len(args.methods)
                order.extend(
                    dict(layout_seed=trial.layout_seed, case=trial.case, policy_seed=seed, method=m)
                    for m in args.methods[k:] + args.methods[:k]
                )
        sources = {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for folder in ("planning", "execution", "parking", "scenarios", "tools")
            for f in sorted((ROOT / folder).glob("*.py"))
        }
        protocol = dict(
            schema=1,
            survival_study=args.survival_study,
            slowdown=dict(time=30.0, throttle_scale=0.55, revealed_to_selector=False)
            if args.survival_study
            else None,
            forecast_period=5.0 if args.survival_study else None,
            continuation_reserve_seconds=0.0,
            simulator=args.simulator,
            python=sys.version,
            platform=platform.platform(),
            sources=sources,
            model_sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
            trials=[t.specification() for t in trials],
            execution_order=order,
            calibration_repeats=args.calibration_repeats,
            inference_cap_seconds=args.inference_cap,
            goal_prefilter=True,
            draws={
                m: 8 if m == "diffusion_8" else 48 if m == "diffusion_48" else 24
                for m in args.methods
                if m.startswith("diffusion")
            },
            dt=0.05,
            observations="simulator geometry; no sensor detector",
            primary_metric="collision-free completion within the predeclared simulation deadline",
            limitations=[
                "One straight approach family; randomized bay geometry, not independent city maps",
                "Frozen checkpoints; no fitting or model selection using these outcomes",
                "Injected delays are after search, not measured increased solver complexity",
                "Changed obstacle is a scheduled insertion, not pedestrian motion",
                "One parking task, not a learned sequence of heterogeneous skills",
                "Wall-paced while worker is outstanding; not a hard real-time executor",
                "Repeated conditions share layouts; small-cluster confidence intervals suppressed",
            ],
        )
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", protocol)
        with zipfile.ZipFile(args.output / "sources.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(ROOT / name, name)
        if args.plan_only:
            print(f"Prepared {len(order)} episodes; no simulator started")
            return
        world = old_settings = bridge = None
        summary = dict(complete=False, reports=[], protocol_file="protocol.json")
        try:
            geometry = dict(length=4.5, width=1.8, rear_offset=0.0)
            if args.simulator == "carla":
                import carla
                from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
                from avlite.c40_execution.c49_settings import ExecutionSettingsSchema
                from check_parking_carla import PAD

                bridge = importlib.import_module(plugin.__name__ + ".scenarios.compute_carla")
                client = carla.Client(args.host, args.port)
                client.set_timeout(40)
                previous = client.get_world()
                if any(
                    a.type_id.startswith(("vehicle.", "walker.", "sensor."))
                    for a in previous.get_actors()
                ):
                    raise RuntimeError("Exclusive simulator required: actors already present")
                save(
                    args.output / "server.json",
                    dict(
                        original_map=previous.get_map().name,
                        server=client.get_server_version(),
                        client=client.get_client_version(),
                    ),
                )
                world = client.generate_opendrive_world(PAD)
                old_settings = world.get_settings()
                settings = world.get_settings()
                settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
                settings.no_rendering_mode = True
                world.apply_settings(settings)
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

            # Fixed calibration layout is separate from the evaluation layouts.
            calibration_option = bench.ParkingTrial.generate(0, "open").options()[0]

            def snapshot(effort):
                return dict(
                    scene.worker_snapshot(calibration_option, effort),
                    length=geometry["length"],
                    width=geometry["width"],
                    rear_offset=geometry["rear_offset"],
                )

            runtime, calibration = scene.calibrate(
                args.calibration_repeats, snapshot_factory=snapshot
            )
            runtime.save(args.output / "runtime.json")
            save(args.output / "calibration.json", dict(geometry=geometry, samples=calibration))
            trial_lookup = {(t.layout_seed, t.case): t for t in trials}
            for item in order:
                trial = trial_lookup[item["layout_seed"], item["case"]]
                method = item["method"]
                policy = (
                    "diffusion"
                    if "diffusion" in method
                    else "classifier"
                    if method.startswith("survival_")
                    else method
                )
                draws = protocol["draws"].get(method, 24)

                def scheduler(r):
                    if method.startswith("survival_"):
                        return guidance.SurvivalGuidedScheduler(
                            r,
                            paths[policy],
                            paths["progress"],
                            rule=method == "survival_rule",
                            seed=item["policy_seed"],
                            overhead_budget=args.inference_cap,
                        )
                    if policy in paths:
                        return learned.DiffusionComputeScheduler(
                            r,
                            paths[policy],
                            seed=item["policy_seed"],
                            draws=draws,
                            overhead_budget=args.inference_cap,
                        )
                    return scene.JointComputeScheduler(r, overhead_budget=args.inference_cap)

                active = []

                def factory(*a, **kw):
                    adapter = bridge.ComputeCarlaWorld(
                        *a,
                        **kw,
                        world=world,
                        obstacle_events=trial.obstacle_schedule(),
                        actuation_events=((30.0, 0.55),) if trial.case == "slowdown" else (),
                    )
                    active.append(adapter)
                    return adapter

                try:
                    report = scene.run_episode(
                        runtime,
                        policy=policy,
                        case="open",
                        initial_velocity=0,
                        options=trial.options(),
                        deadline=trial.deadline,
                        injected_delay=trial.injected_delay,
                        scheduler_factory=scheduler,
                        forecast_model=forecast,
                        world_factory=factory if world is not None else None,
                        observation_fn=(lambda t: active[0].obstacles(t))
                        if world is not None
                        else trial.observations,
                    )
                finally:
                    for adapter in active:
                        adapter.close()
                report.update(item)
                report["metrics"] = bench.episode_metrics(
                    report, trial.deadline, method if args.survival_study else policy
                )
                if args.survival_study:
                    dispatches = [e for e in report["events"] if e["event"] == "dispatch"]
                    report["metrics"]["neural_dispatch_verified"] = bool(dispatches) and all(
                        e.get("selector", {}).get("source") == method for e in dispatches
                    )
                    changes = [
                        e
                        for e in report["environment_events"]
                        if e.get("kind") == "actuation_scale"
                    ]
                    report["metrics"]["actuation_change_applied"] = len(changes) == int(
                        trial.case == "slowdown" and report["simulated_seconds"] > 30.05
                    )
                    if not report["metrics"]["actuation_change_applied"]:
                        raise RuntimeError("Actuation schedule was not executed as declared")
                filename = (
                    f"layout-{trial.layout_seed}-{trial.case}-{method}-{item['policy_seed']}.json"
                )
                save(args.output / filename, report)
                report.pop("trace")
                report.pop("events")
                summary["reports"].append(dict(report, file=filename))
                summary["statistics"] = bench.summarize(summary["reports"])
                summary["by_case"] = {
                    case: bench.summarize([r for r in summary["reports"] if r["case"] == case])
                    for case in args.cases
                }
                save(args.output / "summary.json", summary)
                print(
                    len(summary["reports"]),
                    "/",
                    len(order),
                    trial.layout_seed,
                    trial.case,
                    method,
                    report["state"],
                    report["reason"],
                    round(report["simulated_seconds"], 2),
                    flush=True,
                )
            summary["sources_unchanged"] = all(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                for name, digest in sources.items()
            )
            summary["models_unchanged"] = all(
                hashlib.sha256(paths[name].read_bytes()).hexdigest() == digest
                for name, digest in protocol["model_sha256"].items()
            )
            summary["complete"] = summary["sources_unchanged"] and summary["models_unchanged"]
            if not summary["complete"]:
                raise RuntimeError("Source or model changed during evaluation")
        except BaseException as error:
            summary["infrastructure_error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            try:
                if world is not None and old_settings is not None:
                    world.apply_settings(old_settings)
            finally:
                save(args.output / "summary.json", summary)

    if __name__ == "__main__":
        main()
