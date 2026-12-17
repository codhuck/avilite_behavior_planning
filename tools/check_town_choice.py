"""Run matched, low-speed choices on a dedicated Town10HD_Opt server."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import gzip
    import hashlib
    import importlib
    import json
    import math
    import queue
    from pathlib import Path

    import numpy as np
    from check_city_stress import Drive, receive, suite

    ExecutionSettings = importlib.import_module(
        "avlite.c40_execution.c49_settings"
    ).ExecutionSettings

    scenario = importlib.import_module(suite.__package__ + ".town_choice")
    stack = importlib.import_module(suite.__package__ + ".city_stack")
    api = importlib.import_module(suite.__package__.split(".")[0] + ".planning.fork_selector")
    CASES = dict(
        flow=2.8,
        slow=1.65,
        queue=0.0,
        crossing=0.0,
        closed_entry=1.65,
        late_closure=0.0,
        slow_crossing=1.65,
    )

    # Keep the existing 7-case protocol as the default. This suite varies
    # only the surveyed return location and the scripted leader motion.
    MERGE_CASES = {
        f"gate{gate}_v{speed:03d}": (gate + 26, speed / 100)
        for gate in (40, 52)
        for speed in (40, 135, 185, 255)
    }
    MERGE_CASES["slow"] = (72, CASES["slow"])
    MERGE_POLICIES = ("rules", "model", "merge")

    def actors(case, t):
        """Scripted poses in road coordinates. Never passed to the policy."""
        # Coast in the surveyed section, then clear the course.
        velocity = MERGE_CASES[case][1] if case in MERGE_CASES else CASES[case]
        yield "leader", 18 + min(85, velocity * t), 0.0, 0.0, False
        if case == "closed_entry":
            yield "parallel", 9 + min(91, 2.5 * t), suite.WIDTH, 0.0, False
        if case == "late_closure":
            # A parked car pulls into the bypass after the ego has committed.
            yield (
                "merging",
                40 + min(60, 3 * max(0, t - 21)),
                6.4 - 2.9 * suite.smooth((t - 8) / 3),
                0.0,
                False,
            )
        if case.endswith("crossing"):
            start = 13.8 if case == "slow_crossing" else 12.0
            yield "walker", 43.0, 6.25 - 8.5 * np.clip((t - start) / 6, 0.0, 1.0), -90.0, True

    def evaluate(rows, hits):
        errors = []
        last = rows[-1]
        elapsed = round((len(rows) - scenario.REQUEST) * suite.DT, 2)
        gap = min(min(r["gaps"].values()) for r in rows)
        margin = min(r["margin"] for r in rows)
        peak = max(r["pose"][3] for r in rows)
        if hits or gap <= 0:
            errors.append("contact")
        if gap < 0.5:
            errors.append("clearance")
        if margin < 0:
            errors.append("outside")
        if peak > 3:
            errors.append("speed")
        if last["dwell"] < 10:
            errors.append("unfinished")
        if elapsed > scenario.DEADLINE:
            errors.append("deadline")
        return dict(
            road=last["road"],
            elapsed=elapsed,
            errors=errors,
            gap=gap,
            margin=margin,
            peak=peak,
            yielded=round(sum(r["reason"] == "yield" for r in rows) * suite.DT, 2),
            merge_wait=round(sum(r["reason"] == "merge_wait" for r in rows) * suite.DT, 2),
            frames=len(rows),
            hits=hits,
        )

    class TownDrive(Drive):
        def __init__(self, carla, client, world, road, case):
            self.c, self.client, self.world, self.road, self.case = carla, client, world, road, case
            self.heading = 0.15919755399227145
            a = math.radians(self.heading)
            self.axes = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            self.origin = np.array([-78.06610870361328, 24.467113494873047]) + self.axes[:, 0] * 14
            self.actors, self.sensors, self.hits = {}, [], []
            self.lib = world.get_blueprint_library()

        def verify(self):
            for d in (0, suite.WIDTH):
                for s in range(-5, 85):
                    p = self.transform(s, d).location
                    wp = self.road.get_waypoint(p)
                    centre = wp.transform.location
                    yaw = math.remainder(wp.transform.rotation.yaw - self.heading, 360)
                    if math.hypot(p.x - centre.x, p.y - centre.y) > 0.35 or abs(yaw) > 3:
                        raise RuntimeError(f"Unexpected geometry {s} {d} {wp.lane_id} {centre}")

        def apply(self, **cmd):
            # Same speed servo for both arms. Log the command applied after saturation.
            if cmd["brake"] < 0.5:
                error = self.trial_target - self.velocity
                cmd["throttle"] = float(np.clip(0.45 + 0.44 * error, 0, 0.55))
                cmd["brake"] = float(np.clip(-0.23 * (error + 0.06), 0, 0.5))
                if cmd["brake"] > 0:
                    cmd["throttle"] = 0.0
            self.applied = cmd
            self.actors["ego"].apply_control(self.c.VehicleControl(**cmd))

        @property
        def trial_target(self):
            return self.stack.planner.plan.velocity[-1]

        def run_pair_member(self, trial, horizon=50):
            ego = self.spawn("ego", 0, 0)
            for item in actors(self.case, 0):
                self.spawn(*item)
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
                noise_stddev=0,
            )
            self.sensor(
                "other.collision", lambda e: self.hits.append([e.frame, e.other_actor.type_id])
            )
            ego.apply_control(self.c.VehicleControl(brake=1.0))
            for _ in range(12):
                receive(stream, self.world.tick())
            self.stack = stack.StreetStack(trial, suite.Channel("clean"), self.project, self.apply)
            rows = []
            for i in range(scenario.REQUEST + round(horizon / suite.DT)):
                commands = [
                    self.c.command.ApplyTransform(
                        self.actors[name].id, self.transform(s, d, angle, 0.98 if walker else 0.12)
                    )
                    for name, s, d, angle, walker in actors(self.case, i * suite.DT)
                ]
                results = self.client.apply_batch_sync(commands, False)
                if any(r.error for r in results):
                    raise RuntimeError("Actor update failed")
                frame = self.world.tick()
                msg = receive(stream, frame)
                pose = self.position(ego)
                self.velocity = pose[3]
                output, count = self.stack.step(pose, msg, None)
                rows.append(
                    dict(
                        frame=frame,
                        pose=pose,
                        points=count,
                        dwell=trial.dwell,
                        applied=self.applied,
                        **output,
                        **self.measure(),
                    )
                )
                if trial.dwell >= 10 or self.hits:
                    break
            ego.apply_control(self.c.VehicleControl(brake=1.0))
            for _ in range(3):
                receive(stream, self.world.tick())
            return rows

    def experiment(carla, client, world, args):
        road = world.get_map()
        if road.name.split("/")[-1] != "Town10HD_Opt":
            raise RuntimeError("Load Town10HD_Opt on the dedicated server")
        if any(a.type_id.startswith(("walker.", "vehicle.")) for a in world.get_actors()):
            raise RuntimeError("Use an empty world")
        model = api.ForkSelector(**json.loads(args.model.read_text()))
        digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
        TownDrive(carla, client, world, road, None).verify()
        for case in args.cases:
            for prepare in args.prepare:
                for policy in args.policies:
                    name = f"{case}-{prepare}-{policy}"
                    drive = TownDrive(carla, client, world, road, case)
                    goal = MERGE_CASES[case][0] if args.merge_suite else scenario.GOAL
                    trial = scenario.TownChoice(model, policy, prepare, goal=goal)
                    try:
                        rows = drive.run_pair_member(trial, args.horizon)
                        result = dict(
                            case=case,
                            goal=goal,
                            horizon=args.horizon,
                            prepare=prepare,
                            policy=policy,
                            sha256=digest,
                            version=client.get_server_version(),
                            town=road.name,
                            wait_s=trial.wait * suite.DT,
                            decisions=trial.events,
                            timing=trial.job.timing,
                            **evaluate(rows, drive.hits),
                        )
                        with gzip.open(args.output / (name + ".jsonl.gz"), "wt") as f:
                            for r in rows:
                                print(json.dumps(r, allow_nan=False), file=f)
                        (args.output / (name + ".json")).write_text(
                            json.dumps(result, indent=2, allow_nan=False)
                        )
                        print(
                            name,
                            result["road"],
                            result["elapsed"],
                            result["errors"],
                            round(result["peak"], 2),
                            round(result["gap"], 2),
                            result["wait_s"],
                            flush=True,
                        )
                    finally:
                        trial.job.close()
                        try:
                            if drive.stack is not None:
                                drive.stack.ex.stop()
                        finally:
                            drive.close()

    def main():
        import carla

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--port", type=int, default=2290)
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--merge-suite",
            action="store_true",
            help="Three policies on nine lead/return configurations",
        )
        parser.add_argument(
            "--horizon",
            type=int,
            choices=(50, 65),
            default=50,
            help="Recording duration in seconds. The scoring deadline stays at 32 s.",
        )
        parser.add_argument("--cases", nargs="+")
        parser.add_argument(
            "--prepare", nargs="+", choices=["early", "request"], default=["early", "request"]
        )
        parser.add_argument("--policies", nargs="+", choices=(*MERGE_POLICIES, "probe"))
        args = parser.parse_args()
        cases = MERGE_CASES if args.merge_suite else CASES
        args.cases = args.cases or list(cases)
        if not set(args.cases).issubset(cases):
            parser.error(f"Expected cases from {list(cases)}")
        args.policies = args.policies or (
            MERGE_POLICIES if args.merge_suite else ["rules", "model"]
        )
        if any(
            len(set(items)) != len(items) for items in (args.cases, args.policies, args.prepare)
        ):
            parser.error("Duplicate experiment parameters")
        args.output.mkdir(parents=True, exist_ok=False)
        client = carla.Client("127.0.0.1", args.port)
        client.set_timeout(20.0)
        world = client.get_world()
        prev = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = suite.DT
        settings.no_rendering_mode = True
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        previous = (
            ExecutionSettings.c41_world_stack_capabilities,
            ExecutionSettings.c41_world_capabilities,
        )
        try:
            ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
            ExecutionSettings.c41_world_capabilities = None
            world.apply_settings(settings)
            experiment(carla, client, world, args)
        finally:
            (
                ExecutionSettings.c41_world_stack_capabilities,
                ExecutionSettings.c41_world_capabilities,
            ) = previous
            world.apply_settings(prev)

    if __name__ == "__main__":
        main()
