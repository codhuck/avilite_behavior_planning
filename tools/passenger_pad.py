"""Exclusive local CARLA test pad. All world changes are confined to a dedicated server."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import math
    import queue
    from dataclasses import replace
    from pathlib import Path

    import carla
    import cv2
    import numpy as np
    from check_parking_carla import PAD
    from check_passenger import plugin, sim

    infer = importlib.import_module(plugin.__name__ + ".parking.passenger_sensing").infer_spaces

    def test(world, out, offset=0.0, filled=False, campus=False):
        actors = []
        hits = []
        dt = 0.05
        ride = None

        def spawn(name, x, y, yaw=0, color=None):
            bp = world.get_blueprint_library().find(name)
            if color:
                bp.set_attribute("color", color)
            obj = world.spawn_actor(
                bp, carla.Transform(carla.Location(x=x, y=-y, z=0.3), carla.Rotation(yaw=-yaw))
            )
            actors.append(obj)
            obj.apply_control(carla.VehicleControl(hand_brake=True))
            return obj

        def sensor(name, transform, **attrs):
            bp = world.get_blueprint_library().find("sensor." + name)
            for k, v in attrs.items():
                bp.set_attribute(k, str(v))
            obj = world.spawn_actor(bp, transform, attach_to=ego)
            actors.append(obj)
            q = queue.Queue()
            obj.listen(q.put)
            return q

        try:
            ego = spawn("vehicle.audi.a2", 4.0 if campus else 68.0, 0)
            neighbours = [
                spawn("vehicle.audi.a2", 80 + offset + j, 11.0, 90, c)
                for j, c in [(-3.6, "255,255,255"), (3.6, "20,25,30")]
            ]
            if campus:
                from shapely.geometry import box

                spawn("vehicle.audi.a2", 43, 5)
                crowd = [spawn("vehicle.audi.a2", 90 + 4.5 * j, -13, 180) for j in range(6)]
                walker = world.spawn_actor(
                    world.get_blueprint_library().find("walker.pedestrian.0001"),
                    carla.Transform(carla.Location(x=14, y=-5, z=1)),
                )
                actors.append(walker)
                for a in crowd + [walker]:
                    a.set_simulate_physics(False)
            if filled:
                neighbours.append(spawn("vehicle.audi.a2", 80 + offset, 11.0, 90))
            for _ in range(38):
                world.tick()
            collision = sensor("other.collision", carla.Transform())
            laser = sensor(
                "lidar.ray_cast",
                carla.Transform(carla.Location(z=2.4)),
                range=40,
                channels=96,
                rotation_frequency=20,
                points_per_second=1500000,
                upper_fov=5,
                lower_fov=-35,
                dropoff_general_rate=0,
                dropoff_intensity_limit=0,
            )
            rgb = sensor(
                "camera.rgb",
                carla.Transform(carla.Location(z=2.4), carla.Rotation(yaw=-40)),
                image_size_x=640,
                image_size_y=360,
                fov=100,
            )
            for _ in range(28):
                frame = world.tick()
            image = rgb.get(timeout=6)
            while image.frame < frame - 4:
                image = rgb.get(timeout=6)
            cloud = laser.get(timeout=4)
            while cloud.frame < image.frame:
                cloud = laser.get(timeout=4)
            assert cloud.frame == image.frame
            bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(360, 640, 4)[:, :, :3]
            cv2.imwrite(str(out / "camera.png"), bgr)

            def project(scan):
                points = np.frombuffer(scan.raw_data, dtype=np.float32).reshape(-1, 4)
                points = points[:, :3] @ np.asarray(scan.transform.get_matrix())[:3, :3].T
                points += np.asarray(scan.transform.get_matrix())[:3, 3]
                points[:, 1] *= -1
                return points

            pts = project(cloud)
            height = cloud.transform.location.z
            origin = (cloud.transform.location.x, -cloud.transform.location.y, height)
            np.savez_compressed(out / "lidar.npz", points=pts, origin=origin, frame=image.frame)
            bays, colors, obs = infer(
                pts, bgr, origin=origin, aisle_y=0, side=1, yaw=math.radians(40)
            )
            print("detected", bays, colors, [g.bounds for g in obs], flush=True)
            if campus:
                # Control experiment with a surveyed bay and scripted traffic.
                bays = {"north": sim.campus().bays["north"]}
                obs = [box(41, 4, 45, 6), box(75, 9, 77.5, 13), box(82.5, 9, 85, 13)]
            if not bays:
                return dict(state="NO_SPACE", filled=filled)
            site = replace(sim.campus(), bays=bays)
            ride = sim.Ride(site, parking_only=True)
            p = ride.plan
            car = p.pm.ego_vehicle
            car.length = ego.bounding_box.extent.x * 2
            car.width = ego.bounding_box.extent.y * 2
            ctrl = ride.ex.controller
            physics = ego.get_physics_control()
            wheels = np.asarray([[w.position.x, w.position.y] for w in physics.wheels])
            ctrl.ego_distance_front_axle = float(
                np.linalg.norm(wheels[:2].mean(0) - wheels[2:].mean(0)) / 100
            )
            p.rear_offset = ctrl.rear_offset = ctrl.ego_distance_front_axle / 2
            limit = max(math.radians(w.max_steer_angle) for w in physics.wheels)
            p.scene = sim.Scene(0, tuple(obs), colors=colors)
            p.submit(
                "Высади у главного входа, потом припаркуйся"
                if campus
                else "Припаркуйся возле белого автомобиля",
                message_id="start",
            )
            if p.trip is None:
                return dict(state="UNRESOLVED", colors=colors)
            turn = None
            rows = []
            for i in range(3600 if campus else 2100):
                stamp = i * dt
                if campus:
                    y = max(-8, 5 - 1.8 * stamp)
                    walker.set_location(carla.Location(x=14, y=-y, z=1))
                    traffic = []
                    for j, actor in enumerate(crowd):
                        x = max(3 + 4.5 * j, 90 + 4.5 * j - 2 * stamp)
                        actor.set_location(carla.Location(x=x, y=13, z=0.35))
                        traffic.append(box(x - 2, -14, x + 2, -12))
                frame = world.tick()
                scan = laser.get(timeout=4)
                while scan.frame < frame:
                    scan = laser.get(timeout=4)
                assert scan.frame == frame
                while not rgb.empty():
                    rgb.get_nowait()
                t = ego.get_transform()
                v = ego.get_velocity()
                car.x, car.y, car.theta = t.location.x, -t.location.y, -math.radians(t.rotation.yaw)
                car.velocity = math.hypot(v.x, v.y)
                car.longitudinal_velocity = v.x * math.cos(car.theta) - v.y * math.sin(car.theta)
                p.now = p.pm.simulation_time = stamp
                # Retain initial observed obstacles, add live returns in the swept region.
                points = project(scan)
                dx, dy = points[:, 0] - car.x, points[:, 1] - car.y
                along = dx * math.cos(car.theta) + dy * math.sin(car.theta)
                across = -dx * math.sin(car.theta) + dy * math.cos(car.theta)
                outside = (abs(along) > car.length / 2 + 0.3) | (abs(across) > car.width / 2 + 0.3)
                valid = outside & (points[:, 2] > 0.24) & (points[:, 2] < 2.0) & (points[:, 1] > 6)
                from shapely.geometry import MultiPoint

                fresh = []
                for side in (-1, 1):
                    group = points[
                        valid & (side * (points[:, 0] - next(iter(bays.values())).goal[0]) > 0), :2
                    ]
                    if len(group) > 4:
                        fresh.append(MultiPoint(group).convex_hull.buffer(0.06))
                p.scene = sim.Scene(stamp, tuple(obs + fresh), colors=colors)
                if campus:
                    if turn is None and car.x > 27 and car.x < 30:
                        turn = stamp
                        obstacle = spawn("vehicle.audi.a2", 40, -5)
                    if turn is not None and stamp - turn < 7:
                        traffic.append(box(38, -6, 42, -4))
                    elif turn is not None and obstacle is not None:
                        obstacle.destroy()
                        actors.remove(obstacle)
                        obstacle = None
                    p.scene = sim.Scene(
                        stamp,
                        tuple(obs + traffic),
                        pedestrian_m=14 - car.x if y > -4 and car.x < 14 else None,
                        following=True,
                    )
                    if p.offer and stamp >= p.offer["expires"] - 5:
                        p.submit(
                            "второй вход",
                            message_id="reply",
                            version=p.trip.version,
                            offer_id=p.offer["id"],
                        )
                p.replan()
                if i % 250 == 0:
                    print(i, p.state, car.x, car.y, car.velocity, flush=True)
                plan = p.get_local_plan()
                cmd = ctrl.control(car, plan, dt)
                ego.apply_control(
                    carla.VehicleControl(
                        throttle=min(1, max(0, cmd.acceleration / 3)),
                        steer=float(np.clip(-cmd.steer / limit, -1, 1)),
                        brake=min(
                            1, max(0.3 if max(plan.velocity) == 0 else 0, -cmd.acceleration / 6)
                        ),
                        manual_gear_shift=True,
                        gear=1,
                    )
                )
                while not collision.empty():
                    hits.append(collision.get_nowait().frame)
                rows.append([stamp, car.x, car.y, car.theta, car.velocity, p.state, len(hits)])
                if hits or (p.state in ("ASSISTANCE", "COMPLETE") and car.velocity < 0.02):
                    break
            return dict(
                state=p.state,
                contacts=hits,
                trace=rows,
                events=p.log.events,
                detection_error=None
                if campus
                else math.dist(next(iter(bays.values())).goal[:2], (80 + offset, 11)),
                colors=colors,
            )
        finally:
            if ride:
                ride.close()
            for obj in reversed(actors):
                if obj.type_id.startswith("sensor."):
                    obj.stop()
                obj.destroy()
            world.tick()

    if __name__ == "__main__":
        args = argparse.ArgumentParser()
        args.add_argument("--exclusive-port", type=int, required=True)
        args.add_argument("output", type=Path)
        args.add_argument("--suite", action="store_true")
        args.add_argument("--campus", action="store_true")
        opt = args.parse_args()
        opt.output.mkdir(exist_ok=False, parents=True)
        client = carla.Client("127.0.0.1", opt.exclusive_port)
        client.set_timeout(45)
        world = client.generate_opendrive_world(PAD)
        s = world.get_settings()
        s.fixed_delta_seconds = 0.05
        s.synchronous_mode = True
        s.no_rendering_mode = False
        world.apply_settings(s)
        try:
            for key, offset, filled in (
                [("campus", 0.0, False)]
                if opt.campus
                else [("base", 0.0, False), ("shift", 0.6, False), ("occupied", 0.0, True)]
                if opt.suite
                else [("base", 0.0, False)]
            ):
                out = opt.output / key
                out.mkdir()
                result = test(world, out, offset, filled, opt.campus)
                (out / "result.json").write_text(json.dumps(result, ensure_ascii=False))
                print(
                    key,
                    result["state"],
                    result.get("trace", [None])[-1],
                    result.get("colors"),
                    flush=True,
                )
        finally:
            s.synchronous_mode = False
            world.apply_settings(s)
