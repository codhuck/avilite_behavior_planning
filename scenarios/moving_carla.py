"""CARLA physics bridge for moving stress tests; simulator tracks, not perception.

All vehicles use normal physics and controls after initial velocity setup. Only
owned actors are destroyed. This adapter is not registered as a user profile.
"""

import math

import numpy as np
from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability
from shapely.geometry import Polygon

from ..planning.moving_handover import ActorTrack


class MovingCarlaWorld(WorldBridge, abstract=True):
    world_capabilities = frozenset()
    stack_capabilities = frozenset({StackCapability.LOCALIZATION})
    supports_ground_truth_localization = True

    def __init__(self, ego, pm, controller, setting, *, world, course, case, seed):
        import carla

        self.api, self.world, self.ego_state, self.pm = carla, world, ego, pm
        self.course, self.case, self.seed = course, case, seed
        self.actors, self.traffic, self.contacts = [], [], []
        self.simulation_time = 0.0
        self.origin = 100.0
        self.controller = controller
        self.integrals = {}
        self.environment_failures = []
        self.last_tracks = {}
        try:
            bp = world.get_blueprint_library().find("vehicle.audi.a2")

            def spawn(p):
                actor = world.spawn_actor(
                    bp, carla.Transform(carla.Location(x=p[0] + self.origin, y=-p[1], z=0.6))
                )
                self.actors.append(actor)
                actor.apply_control(carla.VehicleControl(brake=1))
                return actor

            self.vehicle = spawn((0, 0))
            for index, spec in enumerate(course.poses(case, 0, seed)):
                spec = dict(spec, x=200 + index * 150)
                if spec["kind"] == "walker":
                    wb = sorted(
                        world.get_blueprint_library().filter("walker.pedestrian.*"),
                        key=lambda b: b.id,
                    )[0]
                    if wb.has_attribute("is_invincible"):
                        wb.set_attribute("is_invincible", "false")
                    actor = world.spawn_actor(
                        wb,
                        carla.Transform(
                            carla.Location(x=spec["x"] + self.origin, y=-spec["y"], z=1)
                        ),
                    )
                    self.actors.append(actor)
                else:
                    actor = spawn((spec["x"], spec["y"]))
                self.traffic.append((spec["id"], spec["kind"], actor))
            for _ in range(30):
                world.tick()
            physics = self.vehicle.get_physics_control()
            positions = np.array([[w.position.x, w.position.y] for w in physics.wheels])
            controller.ego_distance_front_axle = float(
                np.linalg.norm(positions[:2].mean(0) - positions[2:].mean(0)) / 100
            )
            bbox = self.vehicle.bounding_box
            if (
                2 * (bbox.extent.x + abs(bbox.location.x)) > course.limits.length
                or 2 * (bbox.extent.y + abs(bbox.location.y)) > course.limits.width
            ):
                raise ValueError("Physical ego exceeds validation envelope")
            sensor = world.spawn_actor(
                world.get_blueprint_library().find("sensor.other.collision"),
                carla.Transform(),
                attach_to=self.vehicle,
            )
            self.actors.append(sensor)
            sensor.listen(
                lambda event: self.contacts.append(
                    dict(frame=event.frame, other=event.other_actor.type_id)
                )
            )
            # Set velocity once at episode initialization, never during rollout.
            self.vehicle.apply_control(carla.VehicleControl())
            self.vehicle.set_target_velocity(carla.Vector3D(course.speed, 0, 0))
            initial = {p["id"]: p for p in course.poses(case, 0, seed)}
            for identity, kind, actor in self.traffic:
                if kind == "vehicle":
                    actor.apply_control(carla.VehicleControl())
                    actor.set_target_velocity(carla.Vector3D(initial[identity]["vx"], 0, 0))
            # Let wheel rotation, transmission and the speed controller settle.
            # Warm-up is outside the episode, but its contacts invalidate setup.
            for _ in range(240):
                self._drive(self.vehicle, course.speed, 0)
                for identity, kind, actor in self.traffic:
                    if kind == "vehicle":
                        self._drive(actor, initial[identity]["vx"], 0)
                world.tick()
            self.origin = self.vehicle.get_location().x
            # Initial scenario placement after drivetrain warm-up, before recording.
            # No teleport or velocity override is used once the episode starts.
            for identity, kind, actor in self.traffic:
                spec = initial[identity]
                actor.set_transform(
                    carla.Transform(
                        carla.Location(
                            x=self.origin + spec["x"], y=-spec["y"], z=actor.get_location().z
                        ),
                        carla.Rotation(),
                    )
                )
            world.tick()
            self.target_speed = course.speed
            self.x_offsets = {
                identity: actor.get_location().x - self.origin - initial[identity]["x"]
                for identity, kind, actor in self.traffic
            }
            self.steer_limit = max(math.radians(w.max_steer_angle) for w in physics.wheels)
            self._update()
            if self.contacts or abs(ego.velocity - course.speed) > max(1, course.speed * 0.05):
                raise RuntimeError(
                    f"Invalid warm-up: speed={ego.velocity}, contacts={self.contacts}"
                )
        except BaseException:
            self.close()
            raise

    def _drive(self, actor, target, steer):
        velocity = actor.get_velocity()
        error = target - math.hypot(velocity.x, velocity.y)
        integral = float(np.clip(self.integrals.get(actor.id, 0) + error * 0.05, -3, 5))
        self.integrals[actor.id] = integral
        effort = 0.4 * error + 0.12 * integral
        # Traffic and ego share longitudinal control; CARLA retains vehicle physics.
        actor.apply_control(
            self.api.VehicleControl(
                throttle=float(np.clip(effort, 0, 1)),
                brake=float(np.clip(-effort, 0, 1)),
                steer=float(np.clip(steer / math.radians(70), -1, 1)),
                manual_gear_shift=False,
            )
        )

    def _update(self):
        pose, velocity = self.vehicle.get_transform(), self.vehicle.get_velocity()
        e = self.ego_state
        e.x, e.y, e.theta = (
            pose.location.x - self.origin,
            -pose.location.y,
            -math.radians(pose.rotation.yaw),
        )
        e.velocity, e.z = math.hypot(velocity.x, velocity.y), pose.location.z
        e.longitudinal_velocity = velocity.x * math.cos(e.theta) - velocity.y * math.sin(e.theta)

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, self.world.get_settings().fixed_delta_seconds, abs_tol=1e-8):
            raise ValueError("CARLA/executor step mismatch")
        targets = {
            p["id"]: p for p in self.course.poses(self.case, self.simulation_time, self.seed)
        }
        for identity, kind, actor in self.traffic:
            target = targets[identity]
            if kind == "walker":
                actor.apply_control(
                    self.api.WalkerControl(
                        direction=self.api.Vector3D(0, 1, 0), speed=abs(target["vy"])
                    )
                )
            else:
                pose = actor.get_transform()
                x, y, yaw = (
                    pose.location.x - self.origin,
                    -pose.location.y,
                    -math.radians(pose.rotation.yaw),
                )
                wanted_yaw = math.atan2(target["vy"], max(target["vx"], 0.5))
                steer = np.clip(
                    1.2 * (wanted_yaw - yaw)
                    - math.atan2(0.8 * (y - target["y"]), max(target["vx"], 1)),
                    -0.35,
                    0.35,
                )
                wanted_speed = max(
                    0, target["vx"] + 0.3 * (target["x"] + self.x_offsets[identity] - x)
                )
                self._drive(actor, wanted_speed, -steer)
        self.target_speed = float(np.clip(self.target_speed + cmd.acceleration * dt, 0, 36))
        if self.controller.braking:
            self.vehicle.apply_control(
                self.api.VehicleControl(
                    brake=0.14, steer=float(np.clip(-cmd.steer / self.steer_limit, -1, 1))
                )
            )
        else:
            self._drive(self.vehicle, self.target_speed, -cmd.steer)
        self.world.tick()
        self.simulation_time += dt
        self._update()

    def get_ground_truth_perception_model(self):
        return self.pm

    def tracks(self):
        result = []
        for identity, kind, actor in self.traffic:
            if actor.is_alive:
                vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
                poly = Polygon([(v.x - self.origin, -v.y) for v in vertices]).convex_hull
                v = actor.get_velocity()
                try:
                    track = ActorTrack(identity, poly, v.x, -v.y)
                except ValueError:
                    track = None
            else:
                track = None
            if track is None:
                if identity not in self.environment_failures:
                    self.environment_failures.append(identity)
                # Preserve the last footprint only for termination bookkeeping;
                # the runner aborts this episode as invalid on the same tick.
                track = self.last_tracks.get(identity)
                if track is None:
                    continue
            else:
                self.last_tracks[identity] = track
            result.append(track)
        return tuple(result)

    def close(self):
        had = bool(self.actors)
        for actor in reversed(self.actors):
            # Newly spawned actors may be absent from the last world snapshot.
            if hasattr(actor, "stop") and getattr(actor, "is_listening", False):
                actor.stop()
            if actor.is_alive or self.world.get_actor(actor.id) is not None:
                actor.destroy()
        self.actors.clear()
        if had:
            self.world.tick()
