"""Run the city stress matrix on an isolated CARLA server."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import gzip
    import hashlib
    import importlib
    import itertools
    import json
    import math
    import queue
    import sys
    from pathlib import Path

    import numpy as np
    from shapely.geometry import Polygon

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from _bootstrap import load_plugin

    suite = importlib.import_module(load_plugin().__name__ + ".scenarios.city_stress")

    def receive(stream, frame):
        while True:
            msg = stream.get(timeout=5)
            if msg.frame == frame:
                return msg
            if msg.frame > frame:
                raise RuntimeError(f"missing scan {frame}")

    def reservation_distance(case, s, d):
        """Distance from an NPC to the protected crossing or second spawn."""
        if case.event == "crossing":
            return math.hypot(s - case.station, d - min(5.8, max(-1.9, d)))
        return math.hypot(s - case.second_station, d - suite.WIDTH)

    class Drive:
        def __init__(self, carla, client, world, road, case):
            self.c = carla
            self.client, self.world, self.road, self.case = client, world, road, case
            x, y, self.heading, self.opposite = suite.ROADS[case.town]
            self.origin = np.array([x, y])
            co, si = math.cos(math.radians(self.heading)), math.sin(math.radians(self.heading))
            self.axes = np.array([[co, -si], [si, co]])
            self.predictive = False
            self.actors = {}
            self.sensors = []
            self.hits = []
            self.lib = world.get_blueprint_library()

        def transform(self, s, d, heading=0, height=0.12):
            x, y = self.origin + self.axes @ [s, d]
            p = self.c.Location(x=float(x), y=float(y), z=0.0)
            p.z = self.road.get_waypoint(p).transform.location.z + height
            return self.c.Transform(p, self.c.Rotation(yaw=self.heading + heading))

        def spawn(self, name, s, d, angle=0, walker=False):
            b = self.lib.find("walker.pedestrian.0001" if walker else "vehicle.audi.a2")
            if walker:
                b.set_attribute("is_invincible", "false")
            a = self.world.spawn_actor(b, self.transform(s, d, angle, 0.98 if walker else 0.17))
            self.actors[name] = a
            if name != "ego":
                a.set_simulate_physics(False)
            return a

        def inject(self, name, *args):
            try:
                self.spawn(name, *args)
            except RuntimeError as error:
                if self.stack is None or "collision at spawn position" not in str(error):
                    raise
                self.unavailable = name
                return False
            return True

        def sensor(self, kind, callback, **attributes):
            b = self.lib.find("sensor." + kind)
            for key, value in attributes.items():
                b.set_attribute(key, str(value))
            sensor = self.world.spawn_actor(
                b, self.c.Transform(self.c.Location(z=2.1)), attach_to=self.actors["ego"]
            )
            self.sensors.append(sensor)
            sensor.listen(callback)

        def close(self):
            for sensor in self.sensors:
                sensor.stop()
            self.client.apply_batch_sync(
                [
                    self.c.command.DestroyActor(a.id)
                    for a in self.sensors + list(self.actors.values())
                ],
                True,
            )

        def position(self, a):
            tf = a.get_transform()
            p = tf.location
            s, d = (np.array([p.x, p.y]) - self.origin) @ self.axes
            return (
                float(s),
                float(d),
                math.remainder(math.radians(tf.rotation.yaw - self.heading), math.tau),
                a.get_velocity().length(),
            )

        def cloud(self, msg):
            raw = np.frombuffer(msg.raw_data, np.float32).reshape(-1, 4)[:, :3]
            return self.project(raw, msg.transform)

        def project(self, raw, transform):
            m = np.array(transform.get_matrix())
            xyz = raw @ m[:3, :3].T + m[:3, 3]
            mask = (
                (xyz[:, 2] > 0.35)
                & (xyz[:, 2] < 1.75)
                & ((raw[:, 0] ** 2 + raw[:, 1] ** 2) > 2.45**2)
            )
            return (xyz[mask, :2] - self.origin) @ self.axes

        def traffic(self):
            shift = self.case.seed
            for lane in range(2):
                for i in range(15):
                    name = f"car{lane}-{i}"
                    s, d = 31 + 12 * i + lane * 5 + shift * 2, self.opposite - 3.5 * lane
                    self.spawn(name, s, d, 180)
                    yield name, s, d, 5.0 + lane + shift * 0.65

        def measure(self):
            positions = {}
            for name, a in self.actors.items():
                tf = a.get_transform()
                p = tf.location
                s, d = (np.array([p.x, p.y]) - self.origin) @ self.axes
                positions[name] = [round(float(s), 4), round(float(d), 4)]

            def footprint(a):
                verts = a.bounding_box.get_world_vertices(a.get_transform())
                return Polygon(
                    (np.array([[v.x, v.y] for v in verts]) - self.origin) @ self.axes
                ).convex_hull

            ego = footprint(self.actors["ego"])
            s = positions["ego"][0]
            gaps = {
                k: float(ego.distance(footprint(self.actors[k])))
                for k, pos in positions.items()
                if k != "ego" and (abs(pos[0] - s) < 6 or not k.startswith("car"))
            }
            return dict(
                positions=positions,
                margin=min(1.75 + ego.bounds[1], 5.25 - ego.bounds[3]),
                gaps=gaps,
            )

        stack = None
        reserve_events = False

        def prepare(self, trial, channel, ego):
            cars = list(self.traffic())
            case = self.case
            if case.event == "closure":
                self.spawn("passing", case.passing_start, suite.WIDTH)
                cars.append(("passing", case.passing_start, suite.WIDTH, -17.5 - case.seed))
            return cars

        def walker_conflict(self):
            """Check the pedestrian against other vehicles, independent of the ego."""
            walker = self.actors["walker"]
            if not walker.is_alive:
                return "missing_walker"
            loc = walker.get_location()

            def body(actor):
                return Polygon(
                    [
                        (p.x, p.y)
                        for p in actor.bounding_box.get_world_vertices(actor.get_transform())
                    ]
                ).convex_hull

            area = body(walker)
            for name, car in self.actors.items():
                if (
                    name.startswith("car")
                    and car.get_location().distance(loc) < 5
                    and area.intersects(body(car))
                ):
                    return "walker_overlap_" + name
            return None

        def run(self, folder):
            case = self.case
            trial = suite.CityTrial(
                case.cruise,
                predictive=self.predictive,
                cruise_bypass=case.cruise_bypass,
                short_lookahead=case.short_lookahead,
            )
            channel = suite.Channel(case.mode)
            ego = self.spawn("ego", 9.0 + case.seed, 0.08 * case.seed)
            cars = self.prepare(trial, channel, ego)
            stream = queue.Queue()
            self.sensor(
                "lidar.ray_cast",
                stream.put,
                channels=64,
                range=90,
                rotation_frequency=20,
                points_per_second=640000,
                upper_fov=3,
                lower_fov=-26,
                dropoff_general_rate=0,
                dropoff_zero_intensity=0,
            )
            self.sensor(
                "other.collision", lambda e: self.hits.append([e.frame, e.other_actor.type_id])
            )
            ego.apply_control(self.c.VehicleControl(brake=1.0))
            for _ in range(12):
                frame = self.world.tick()
                channel.deliver(frame, self.cloud(receive(stream, frame)), None)
            ego.apply_control(self.c.VehicleControl(throttle=0.26))
            ego.enable_constant_velocity(self.c.Vector3D(x=case.cruise))
            self.unavailable = None
            start = block = None
            history = []
            for i in range(1200):
                s, d, _, _ = self.position(ego)
                if start is None and s >= case.cue:
                    start = i
                    if case.event == "crossing":
                        if not self.inject("walker", case.station, -1.9, 90, True):
                            start = None
                            break
                    else:
                        if not self.inject("first", case.station, 0.0):
                            start = None
                            break
                if case.event == "closure" and block is None and s > case.station and d > 2.9:
                    if not self.inject("second", case.second_station, 3.5):
                        break
                    block = i
                updates = []
                for name, x, y, speed in cars:
                    if name not in self.actors:
                        continue
                    station = x - i * suite.DT * speed
                    if station < 2 or station > 208:
                        updates.append(self.c.command.DestroyActor(self.actors.pop(name).id))
                    else:
                        updates.append(
                            self.c.command.ApplyTransform(
                                self.actors[name].id,
                                self.transform(station, y, 180 if speed > 0 else 0),
                            )
                        )
                if "walker" in self.actors:
                    offset = min(5.8, -1.9 + (i - start) * suite.DT * (1.35 + 0.3 * case.seed))
                    updates.append(
                        self.c.command.ApplyTransform(
                            self.actors["walker"].id, self.transform(case.station, offset, 90, 0.98)
                        )
                    )
                if updates:
                    replies = self.client.apply_batch_sync(updates, False)
                    if (
                        self.stack is not None
                        and "walker" in self.actors
                        and any(r.error and "Actor could not be found" in r.error for r in replies)
                    ):
                        self.unavailable = "missing_walker"
                        break
                    if any(r.error for r in replies):
                        raise RuntimeError(str([r.error for r in replies if r.error]))
                frame = self.world.tick()
                pose = self.position(ego)
                if i == start:
                    ego.disable_constant_velocity()
                msg = receive(stream, frame)
                cue = block if case.event == "closure" else start
                age = None if cue is None else i - cue
                if self.stack is not None:
                    output, count = self.stack.step(pose, msg, age)
                else:
                    scan = self.cloud(msg)
                    count = len(scan)
                    packet = channel.deliver(frame, scan, age)
                    output = trial.step(frame, pose, packet)
                    ego.apply_control(
                        self.c.VehicleControl(
                            **{key: output[key] for key in ("throttle", "brake", "steer")}
                        )
                    )
                row = dict(i=i, frame=frame, pose=pose, points=count, **output, **self.measure())
                if self.reserve_events:
                    self.protect_event(row, history)
                history.append(row)
                if cue is not None and i - cue in (0, 5, 20):
                    np.savez_compressed(
                        folder / f"scan-{i}.npz",
                        points=self.cloud(msg).astype(np.float32),
                        frame=frame,
                    )
                if self.stack is not None and "walker" in self.actors:
                    self.unavailable = self.walker_conflict()
                    if self.unavailable:
                        break
                if (
                    pose[0] >= suite.GOAL
                    or self.hits
                    or row["margin"] < 0
                    or min(row["gaps"].values(), default=100) <= 0
                ):
                    break
            for _ in range(2):
                self.world.tick()
            with gzip.open(folder / "trace.jsonl.gz", "wt") as out:
                for row in history:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
            result = summarize(case, history, start, block, self.hits)
            if self.stack is not None:
                result.update(self.metrics(history), unavailable=self.unavailable)
                if self.unavailable:
                    result["valid"] = result["passed"] = False
            return result

    class TrafficDrive(Drive):
        """Keep the two critical events scripted. Let TM route all background cars."""

        traffic_seed_base = 417

        def protect_event(self, row, history):
            """Ask approaching TM vehicles to yield. No actor is moved or removed."""
            positions = row["positions"]
            cleared = "second" in positions or positions.get("walker", (0, -2))[1] >= 5.75
            if cleared:
                for name in self.waiting:
                    self.tm.vehicle_percentage_speed_difference(self.actors[name], 0.0)
                self.waiting.clear()
            elif history:
                for name, pos in positions.items():
                    if not name.startswith("car") or name in self.waiting:
                        continue
                    distance = reservation_distance(self.case, *pos)
                    before = reservation_distance(self.case, *history[-1]["positions"][name])
                    closing = (before - distance) / suite.DT
                    if closing > 0.1 and distance <= 7 + 0.6 * closing + closing**2 / 6:
                        self.tm.vehicle_percentage_speed_difference(self.actors[name], 100.0)
                        self.waiting.add(name)
            row["yielding_npcs"] = sorted(self.waiting)

        def prepare(self, trial, channel, ego):
            from avlite.c40_execution.c49_settings import ExecutionSettings

            stack = importlib.import_module(suite.__package__ + ".city_stack")
            self.previous = (
                ExecutionSettings.c41_world_stack_capabilities,
                ExecutionSettings.c41_world_capabilities,
            )
            ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
            ExecutionSettings.c41_world_capabilities = None
            self.stack = stack.StreetStack(
                trial,
                channel,
                self.project,
                lambda **kw: ego.apply_control(self.c.VehicleControl(**kw)),
            )
            self.tm = self.client.get_trafficmanager(self.tm_port)
            self.tm.set_synchronous_mode(True)
            self.tm.set_hybrid_physics_mode(False)
            self.seed = self.traffic_seed_base + self.case.seed
            self.tm.set_random_device_seed(self.seed)
            self.waiting = set()
            rng = np.random.default_rng(self.seed)
            candidates = []
            for s, d in [(1, 0), (4, 3.5)] + [
                (s, self.opposite - 3.5 * lane) for s in range(35, 200, 24) for lane in (0, 1)
            ]:
                wp = self.road.get_waypoint(self.transform(s, d).location)
                if not wp.is_junction:
                    tf = wp.transform
                    tf.location.z += 0.25
                    candidates.append(tf)
            distant = list(self.road.get_spawn_points())
            rng.shuffle(distant)
            for tf in distant:
                s, d = (np.array([tf.location.x, tf.location.y]) - self.origin) @ self.axes
                if not (0 <= s <= 190 and -3 < d < 7):
                    candidates.append(tf)
            for tf in candidates:
                if self.reserve_events:
                    pos = (np.array([tf.location.x, tf.location.y]) - self.origin) @ self.axes
                    if reservation_distance(self.case, *pos) < 7:
                        continue
                bp = self.lib.find(
                    str(
                        rng.choice(
                            ["vehicle.audi.a2", "vehicle.tesla.model3", "vehicle.lincoln.mkz_2020"]
                        )
                    )
                )
                npc = self.world.try_spawn_actor(bp, tf)
                if npc is None:
                    continue
                self.actors[f"car{len(self.actors)}"] = npc
                npc.set_autopilot(True, self.tm_port)
                if len(self.actors) == 31:
                    break
            if len(self.actors) != 31:
                raise RuntimeError("Incomplete background traffic")
            return []

        def metrics(self, history):
            moving = nearby = 0
            for name in self.actors:
                if not name.startswith("car"):
                    continue
                track = np.array([r["positions"][name] for r in history])
                moved = np.max(np.linalg.norm(track - track[0], axis=1)) > 2
                moving += int(moved)
                nearby += int(
                    moved
                    and np.min(
                        np.linalg.norm(track - np.array([r["pose"][:2] for r in history]), axis=1)
                    )
                    < 20
                )
            return dict(
                executor=type(self.stack.ex).__name__,
                ticks=self.stack.ticks,
                tm_seed=self.seed,
                moving=moving,
                nearby=nearby,
            )

        def close(self):
            from avlite.c40_execution.c49_settings import ExecutionSettings

            try:
                if self.stack is not None:
                    self.stack.ex.stop()
            finally:
                if hasattr(self, "previous"):
                    (
                        ExecutionSettings.c41_world_stack_capabilities,
                        ExecutionSettings.c41_world_capabilities,
                    ) = self.previous
                try:
                    super().close()
                finally:
                    if hasattr(self, "tm"):
                        self.tm.set_synchronous_mode(False)

    def summarize(case, history, start, block, hits):
        last = history[-1]["pose"]

        def speed(index):
            return round(3.6 * history[index]["pose"][3], 2) if index is not None else None

        def closest(name):
            return min((r["gaps"][name] for r in history if name in r["gaps"]), default=None)

        clearance = min((g for r in history for g in r["gaps"].values()), default=None)
        onset = block if case.event == "closure" else start
        responses = history[onset:] if onset is not None else []
        stop = any(r["pose"][3] < 0.1 for r in responses)
        rejoin = any(r["reason"] == "return_to_route" for r in responses)
        yield_seen = any(r["action"] == "yield" for r in responses)
        maneuver = yield_seen if case.event == "crossing" else block is not None and stop and rejoin
        if case.event == "pass":
            # A normal pass must clear the first vehicle in the adjacent lane
            # before a moving return. A stopped recovery is a different test.
            passed_first = False
            rejoin = False
            for row in responses:
                s, d, _, v = row["pose"]
                if row["reason"] == "resume_after_interruption":
                    rejoin = passed_first and s > case.station + 7 and v > 0.1
                    break
                passed_first |= s >= case.station and d > 2.9 and row["phase"] == "bypass"
            maneuver = block is None and rejoin
        margin = min(r["margin"] for r in history)
        finished = last[0] >= suite.GOAL and abs(last[1]) < 0.55
        speed_ok = start is not None and abs(speed(start) - case.speed) <= 2
        if case.cruise_bypass:
            speed_ok = speed_ok and block is not None and abs(speed(block) - case.speed) <= 2
        loss = sum(r["seen"] < 0 for r in history)
        lag = max((r["frame"] - r["seen"] for r in history if r["seen"] >= 0), default=-1)
        valid = (
            speed_ok
            and onset is not None
            and loss == (20 if case.mode == "loss" else 0)
            and lag == (5 if case.mode == "lag" else 0)
        )
        passed = bool(
            valid
            and finished
            and not hits
            and margin >= 0
            and clearance is not None
            and clearance > 0
            and maneuver
        )
        return dict(
            **vars(case),
            passed=passed,
            finished=bool(finished),
            valid=valid,
            start=start,
            block=block,
            kmh=speed(start),
            block_kmh=speed(block),
            lost=loss,
            lag=lag,
            hits=hits,
            minimum=clearance,
            walker=closest("walker"),
            second=closest("second"),
            margin=margin,
            stopped=stop,
            rejoin=rejoin,
            yielded=yield_seen,
            seconds=len(history) * suite.DT,
            final=last,
        )

    def main():
        import carla

        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--port", type=int, default=2290)
        p.add_argument(
            "--reserve-events",
            action="store_true",
            help="Ask approaching TM cars to yield at scripted events in a separate fixture",
        )
        p.add_argument(
            "--traffic-seed-base", type=int, default=417, help="TM seed before adding the case seed"
        )
        p.add_argument(
            "--single-obstacle",
            action="store_true",
            help="Normal moving return after one obstacle at 40 km/h, all sensor modes",
        )
        p.add_argument(
            "--tm-port",
            type=int,
            help="Use AVLite and 30 free-routing CARLA Traffic Manager vehicles on this port",
        )
        for key, options in zip(
            ("town", "speed", "seed", "event", "mode"),
            (tuple(suite.ROADS), suite.SPEEDS, suite.SEEDS, suite.EVENTS, suite.MODES),
        ):
            p.add_argument(
                "--" + key, nargs="+", type=type(options[0]), choices=options, default=options
            )
        p.add_argument(
            "--cruise-bypass",
            action="store_true",
            help="Additional 40/60 km/h closures at cruising speed",
        )
        p.add_argument(
            "--short-lookahead",
            action="store_true",
            help="Repeat the 60 km/h cruise closures with an 8 m steering lookahead cap",
        )
        p.add_argument(
            "--predictive",
            action="store_true",
            help="Review candidate motion over four seconds using tracked LiDAR returns",
        )
        args = p.parse_args()
        if args.reserve_events and (not args.tm_port or args.single_obstacle):
            p.error("reserved events require TM and a crossing or double closure")
        if args.traffic_seed_base != 417 and not args.tm_port:
            p.error("--traffic-seed-base requires --tm-port")
        if not 0 <= args.traffic_seed_base < 2**31 - 1:
            p.error("invalid traffic seed base")
        if args.single_obstacle:
            if not (args.predictive and args.tm_port) or args.short_lookahead or args.cruise_bypass:
                p.error("single obstacle requires predictive TM without cruise overrides")
            args.speed = (40,)
            args.event = ("pass",)
        if args.short_lookahead:
            args.cruise_bypass = True
            args.speed = (60,)
        if args.cruise_bypass:
            args.event = ("closure",)
            args.speed = tuple(v for v in args.speed if v >= 40)
            if not args.speed:
                p.error("cruise bypass requires 40 or 60 km/h")
        args.output.mkdir(exist_ok=True, parents=True)
        manifest = args.output / "sources.json"
        root = Path(__file__).resolve().parents[1]
        sources = {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest()
            for f in (
                "tools/check_city_stress.py",
                "scenarios/city_stress.py",
                "planning/behavior_policy.py",
                "planning/behavior_tree.py",
                "planning/fork_recovery.py",
                "planning/predictive_behavior.py",
                "perception/street_tracks.py",
            )
            + (
                (
                    "scenarios/city_stack.py",
                    "execution/runtime.py",
                    "scenarios/rule_behavior.py",
                    "execution/behavior_skills.py",
                )
                if args.tm_port
                else ()
            )
        }
        if manifest.exists() and json.loads(manifest.read_text()) != sources:
            raise RuntimeError("Code changed. Select a new results directory.")
        protocol = args.output / "protocol.json"
        settings_key = {
            "cruise_bypass": args.cruise_bypass,
            "short_lookahead": args.short_lookahead,
        }
        if args.predictive:
            settings_key["predictive"] = True
        if args.tm_port:
            settings_key["traffic_manager"] = True
            settings_key["traffic_seed_base"] = args.traffic_seed_base
        if args.single_obstacle:
            settings_key["single_obstacle"] = True
        if args.reserve_events:
            settings_key["reserve_events"] = True
        if protocol.exists() and json.loads(protocol.read_text()) != settings_key:
            raise RuntimeError("Select an empty output directory for this protocol.")
        protocol.write_text(json.dumps(settings_key))
        manifest.write_text(json.dumps(sources, indent=2))
        client = carla.Client("127.0.0.1", args.port)
        client.set_timeout(60.0)
        for town in args.town:
            world = client.get_world()
            if any(
                a.type_id.startswith(("vehicle.", "walker.", "sensor.")) for a in world.get_actors()
            ):
                raise RuntimeError("Use an empty dedicated CARLA server")
            if not world.get_map().name.endswith("/" + town):
                world = client.load_world(town)
            road = world.get_map()
            prev = world.get_settings()
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = suite.DT
            settings.no_rendering_mode = True
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            world.apply_settings(settings)
            try:
                for params in itertools.product(args.speed, args.seed, args.event, args.mode):
                    case = suite.Case(
                        town,
                        *params,
                        cruise_bypass=args.cruise_bypass,
                        short_lookahead=args.short_lookahead,
                    )
                    folder = args.output / case.key
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / "result.json"
                    if path.exists():
                        if (
                            json.loads(path.read_text())["trace_sha256"]
                            != hashlib.sha256((folder / "trace.jsonl.gz").read_bytes()).hexdigest()
                        ):
                            raise RuntimeError("trace checksum mismatch " + case.key)
                        continue
                    driver = TrafficDrive if args.tm_port else Drive
                    drive = driver(carla, client, world, road, case)
                    drive.tm_port = args.tm_port
                    drive.traffic_seed_base = args.traffic_seed_base
                    drive.reserve_events = args.reserve_events
                    drive.predictive = args.predictive
                    try:
                        result = drive.run(folder)
                    finally:
                        drive.close()
                    result.update(
                        server=client.get_server_version(),
                        trace_sha256=hashlib.sha256(
                            (folder / "trace.jsonl.gz").read_bytes()
                        ).hexdigest(),
                    )
                    tmp = folder / "result.tmp"
                    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
                    tmp.replace(path)
                    print(
                        case.key,
                        result["passed"],
                        result["kmh"],
                        result["block_kmh"],
                        result["seconds"],
                        result["final"][:2],
                        result["hits"],
                        flush=True,
                    )
            finally:
                world.apply_settings(prev)

    if __name__ == "__main__":
        main()
