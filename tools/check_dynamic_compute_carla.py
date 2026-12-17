"""Run physical crossing actors with AVLite tasks; optionally record live RGB."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import queue
    import signal
    import sys
    import time
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT), str(ROOT.parent)]
    from _bootstrap import load_plugin

    class LiveVideo:
        """Pair delayed RGB frames with their own physics-frame telemetry."""

        def __init__(self, world, path, case):
            import subprocess

            import carla
            import numpy as np

            self.path, self.case = path, case
            self.frames, self.samples, self.queue = [], {}, queue.Queue()
            self.last_image = None
            self.repeated_frames = 0
            bp = world.get_blueprint_library().find("sensor.camera.rgb")
            for key, value in dict(
                image_size_x="960",
                image_size_y="540",
                fov="75",
                sensor_tick="0.05",
                motion_blur_intensity="0",
            ).items():
                bp.set_attribute(key, value)
            camera_pose = carla.Transform(
                carla.Location(x=55, y=15, z=29), carla.Rotation(pitch=-57, yaw=-90)
            )
            self.sensor = world.spawn_actor(bp, camera_pose)
            self.sensor.listen(self.queue.put)
            # Newly spawned actors have no synchronized snapshot until a tick.
            self.camera_inverse = np.array(camera_pose.get_inverse_matrix())
            self.encoder = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1280x720",
                    "-r",
                    "20",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(path),
                ],
                stdin=subprocess.PIPE,
            )

        def tick(self, frame, telemetry):
            self.samples[frame] = telemetry
            self.drain()

        def drain(self):
            import numpy as np
            from PIL import Image, ImageDraw, ImageFont

            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
            title_font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 27
            )
            while True:
                try:
                    raw = self.queue.get_nowait()
                except queue.Empty:
                    break
                sample = self.samples.get(raw.frame)
                if sample is None:
                    continue
                rgb = np.frombuffer(raw.raw_data, np.uint8).reshape(raw.height, raw.width, 4)[
                    :, :, 2::-1
                ]
                image = Image.new("RGB", (1280, 720), "#101923")
                image.paste(Image.fromarray(rgb), (12, 110))
                draw = ImageDraw.Draw(image)

                def pixel(x, y):
                    camera = self.camera_inverse @ np.array([x + 40, -y, 0.1, 1])
                    focal = 480 / np.tan(np.radians(75 / 2))
                    return (
                        int(12 + 480 + focal * camera[1] / camera[0]),
                        int(110 + 270 - focal * camera[2] / camera[0]),
                    )

                for j, x in enumerate((17, 24)):
                    color = "#ff8c83" if self.case == "mixed_occupied" and j == 0 else "#6be0a7"
                    corners = [
                        pixel(x - 1.8, 8),
                        pixel(x + 1.8, 8),
                        pixel(x + 1.8, 14),
                        pixel(x - 1.8, 14),
                    ]
                    draw.line(corners + corners[:1], fill=color, width=2)
                    draw.text(pixel(x, 14), chr(65 + j), font=font, fill=color)
                names = dict(
                    clear="Свободная площадка",
                    pedestrian="Пешеход пересекает путь",
                    crossing_vehicle="Поперечный автомобиль",
                    mixed_occupied="Пешеходы, автомобиль и занятое место",
                )
                draw.text((20, 18), names[self.case], font=title_font, fill="white")
                draw.text(
                    (20, 60),
                    "AVLite + CARLA • живой запуск • 1× • выбор парковки и уступание участникам движения",
                    font=font,
                    fill="#b7c7d7",
                )
                lines = [
                    f"Время: {sample['time']:.1f} с",
                    f"Скорость: {sample['speed'] * 3.6:.1f} км/ч",
                    "Цель: " + {"bay_0": "A", "bay_1": "B"}.get(sample["option"], "—"),
                    {
                        "APPROACH": "ПОДЪЕЗД",
                        "PARKING": "ПАРКОВКА",
                        "COMPLETE": "ЗАВЕРШЕНО",
                        "BLOCKED": "ЗАБЛОКИРОВАНО",
                        "CANCELLED": "ОТМЕНЕНО",
                    }.get(sample["state"], sample["state"]),
                    "",
                    "Динамическая защита:",
                    "УСТУПАЕТ" if sample["guard"] != "CLEAR" else "ПУТЬ СВОБОДЕН",
                    f"Конфликтов: {len(sample['conflicts'])}",
                    "",
                    "Движущихся акторов:",
                    str(sample["moving_count"]),
                ]
                for i, line in enumerate(lines):
                    draw.text(
                        (988, 125 + i * 36),
                        line,
                        font=font,
                        fill="#ffd17b" if i == 6 and sample["guard"] != "CLEAR" else "white",
                    )
                draw.text(
                    (20, 678),
                    "Треки объектов — из симулятора. Это проверка поведения, не распознавания камерой.",
                    font=font,
                    fill="#b7c7d7",
                )
                if self.frames and self.last_image is not None:
                    gap = max(0, raw.frame - self.frames[-1]["frame"] - 1)
                    for _ in range(gap):
                        self.encoder.stdin.write(self.last_image)
                    self.repeated_frames += gap
                encoded = image.tobytes()
                self.encoder.stdin.write(encoded)
                self.last_image = encoded
                self.frames.append(dict(frame=raw.frame, time=sample["time"]))
                if len(self.frames) == 100:
                    image.save(self.path.with_suffix(".jpg"), quality=92)
                # Frames arrive in order; retain only recent telemetry.
                for key in list(self.samples):
                    if key < raw.frame:
                        del self.samples[key]

        def close(self):
            time.sleep(0.3)
            self.drain()
            self.sensor.stop()
            self.sensor.destroy()
            self.encoder.stdin.close()
            if self.encoder.wait() != 0:
                raise RuntimeError("Live RGB encoder failed")
            gaps = sum(
                max(0, b["frame"] - a["frame"] - 1) for a, b in zip(self.frames, self.frames[1:])
            )
            self.path.with_suffix(".frames.json").write_text(
                json.dumps(
                    dict(
                        live=True,
                        replay=False,
                        fps=20,
                        frame_gaps=gaps,
                        repeated_frames=self.repeated_frames,
                        frames=self.frames,
                    ),
                    indent=2,
                )
                + "\n"
            )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--port", type=int, default=2010)
        parser.add_argument(
            "--cases",
            nargs="+",
            default=["clear", "pedestrian", "crossing_vehicle", "mixed_occupied"],
        )
        parser.add_argument("--seeds", nargs="+", type=int, default=[51, 52])
        parser.add_argument("--parking-speed", type=float, default=1.2)
        parser.add_argument("--deadline", type=float, default=180)
        parser.add_argument("--video", action="store_true")
        parser.add_argument("--runtime", type=Path, help="Reuse a recorded runtime calibration")
        args = parser.parse_args()

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        if not 0 < args.parking_speed <= 1.5:
            parser.error("Parking speed must be in (0, 1.5]")
        import carla
        from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
        from avlite.c40_execution.c49_settings import ExecutionSettingsSchema
        from check_parking_carla import PAD

        p = load_plugin()

        def module(name):
            return importlib.import_module(p.__name__ + "." + name)

        scene, dynamic = (
            module("scenarios.compute_motion"),
            module("scenarios.dynamic_compute_carla"),
        )
        bridge, guard_module = (
            module("scenarios.compute_carla"),
            module("execution.dynamic_clearance"),
        )
        sched = module("planning.diffusion_scheduler")
        if any(case not in dynamic.CASES for case in args.cases):
            parser.error("Unknown case")
        checkpoint = ROOT / "models/behavior_diffusion_refined/d3pm.npz"
        client = carla.Client("localhost", args.port)
        client.set_timeout(60)
        previous = client.get_world()
        if any(
            previous.get_actors().filter(pattern)
            for pattern in ("vehicle.*", "walker.*", "sensor.*")
        ):
            raise RuntimeError("Exclusive empty CARLA server required")
        args.output.mkdir(parents=True, exist_ok=False)
        protocol = dict(
            server=client.get_server_version(),
            client=client.get_client_version(),
            dt=0.05,
            cases=args.cases,
            seeds=args.seeds,
            parking_speed=args.parking_speed,
            deadline=args.deadline,
            observations="current ground-truth footprints/velocities",
            policy="frozen diffusion selector + independent constant-velocity yield guard",
            duration_model=None,
            duration_model_reason="speed and traffic outside previous forecast validation",
            scenario_specs={
                f"{c}-{s}": dynamic.traffic_specs(c, s) for c in args.cases for s in args.seeds
            },
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            runtime_sha256=hashlib.sha256(args.runtime.read_bytes()).hexdigest()
            if args.runtime
            else None,
            source_sha256={
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for folder in ("planning", "execution", "parking", "scenarios", "tools")
                for f in (ROOT / folder).glob("*.py")
            },
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        world = client.generate_opendrive_world(PAD)
        previous_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.05
        settings.no_rendering_mode = not args.video
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        summary = dict(complete=False, reports=[])
        try:
            ego = EgoState()
            probe = bridge.ComputeCarlaWorld(
                ego,
                PerceptionModel(ego_vehicle=ego),
                scene.ParkingController(),
                ExecutionSettingsSchema(),
                world=world,
            )
            geometry = dict(probe.vehicle_geometry)
            probe.close()

            def snapshot(effort):
                return dict(
                    scene.worker_snapshot(bridge.make_carla_options()[0], effort),
                    length=geometry["length"],
                    width=geometry["width"],
                    rear_offset=geometry["rear_offset"],
                )

            if args.runtime:
                runtime, calibration = scene.RuntimeModel.load(args.runtime), []
            else:
                runtime, calibration = scene.calibrate(3, snapshot_factory=snapshot)
            runtime.save(args.output / "runtime.json")
            summary["calibration"] = calibration
            for case in args.cases:
                for seed in args.seeds:
                    active, recorders = [], []
                    guard = guard_module.DynamicClearanceTask(
                        cruise_speed=max(1.2, args.parking_speed)
                    )
                    prefix = f"{case}-{seed}"
                    minimum_clearance = [float("inf")]

                    def factory(*a, **kw):
                        w = dynamic.DynamicComputeCarlaWorld(
                            *a, **kw, world=world, case=case, seed=seed
                        )
                        active.append(w)
                        if args.video and seed == args.seeds[0]:
                            recorders.append(
                                LiveVideo(world, args.output / (prefix + ".mp4"), case)
                            )
                        return w

                    def observe(t):
                        guard.observe(active[0].tracks(), t)
                        return active[0].obstacles(t)

                    def tick(ex, task, w):
                        actors = w.traffic_snapshot()
                        ego = ex.pm.ego_vehicle
                        body = module("parking.planner").footprint(
                            (ego.x, ego.y, ego.theta), ego.length, ego.width
                        )
                        distances = [body.distance(t.polygon) for t in w.tracks()]
                        if distances:
                            minimum_clearance[0] = min(minimum_clearance[0], min(distances))
                        sample = dict(
                            time=ex.elapsed_sim_time,
                            speed=ego.velocity,
                            state=task.state,
                            option=task.decision.option if task.decision else "—",
                            guard=guard.state,
                            conflicts=list(guard.conflicts),
                            moving_count=sum(abs(a["vx"]) + abs(a["vy"]) > 0.1 for a in actors),
                        )
                        for recorder in recorders:
                            recorder.tick(world.get_snapshot().frame, sample)
                        return dict(
                            actors=actors, guard=guard.state, conflicts=list(guard.conflicts)
                        )

                    try:
                        report = scene.run_episode(
                            runtime,
                            policy="diffusion",
                            case="open",
                            dt=0.05,
                            deadline=args.deadline,
                            initial_velocity=0,
                            options=bridge.make_carla_options(),
                            scheduler_factory=lambda r: sched.DiffusionComputeScheduler(
                                r, checkpoint, seed=seed, overhead_budget=0.1
                            ),
                            world_factory=factory,
                            observation_fn=observe,
                            parking_speed=args.parking_speed,
                            extra_tasks=[guard],
                            tick_callback=tick,
                        )
                    except BaseException as error:
                        summary["error"] = dict(case=case, seed=seed, message=repr(error))
                        raise
                    finally:
                        for recorder in recorders:
                            recorder.close()
                        for w in active:
                            w.close()
                    report.update(
                        scenario=case,
                        seed=seed,
                        guard_events=guard.events,
                        minimum_dynamic_clearance=None
                        if minimum_clearance[0] == float("inf")
                        else minimum_clearance[0],
                        peak_speed=max(t["speed"] for t in report["trace"]),
                        yield_seconds=sum(t["guard"] != "CLEAR" for t in report["trace"]) * 0.05,
                    )
                    dispatches = [e for e in report["events"] if e["event"] == "dispatch"]
                    report["model_executed"] = bool(dispatches) and all(
                        e["selector"].get("source") == "diffusion" for e in dispatches
                    )
                    actor_paths = {}
                    for sample in report["trace"]:
                        for actor in sample["actors"]:
                            actor_paths.setdefault(actor["id"], []).append((actor["x"], actor["y"]))
                    import math

                    report["actor_travel_metres"] = {
                        key: sum(math.dist(a, b) for a, b in zip(path, path[1:]))
                        for key, path in actor_paths.items()
                    }
                    (args.output / (prefix + ".json")).write_text(
                        json.dumps(report, allow_nan=False) + "\n"
                    )
                    report.pop("trace")
                    summary["reports"].append(dict(report, file=prefix + ".json"))
                    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    print(
                        prefix,
                        report["state"],
                        report["reason"],
                        round(report["simulated_seconds"], 2),
                        "s; yield",
                        report["yield_seconds"],
                        "s; clearance",
                        report["minimum_dynamic_clearance"],
                        flush=True,
                    )
                    if not report["model_executed"]:
                        raise RuntimeError("Diffusion did not execute; preserved the failed result")
            summary["complete"] = True
        finally:
            world.apply_settings(previous_settings)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if __name__ == "__main__":
        main()
