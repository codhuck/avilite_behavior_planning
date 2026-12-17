"""Dedicated CARLA closed courses with kinematic traffic and no sensor rendering."""

import hashlib
import math

import numpy as np

from .recovery_study import DT, GOAL, Scene

# Town, road, driving lane, end of the usable OpenDRIVE reference.
COURSES = {
    "legacy": ("Town05", 37, -2, 800),
    "town03-67": ("Town03", 67, -2, 308),
    "town04-45": ("Town04", 45, -4, 575),
    "town05-38": ("Town05", 38, -3, 298),
    "town05-37": ("Town05", 37, -2, 800),
}


def lane_reference(road_map, course):
    """Sample lanes by distance along the driving lane on the new courses."""
    _, road, lane, end = COURSES[course]
    stations = np.arange(2.0, end, 0.5)
    points = [road_map.get_waypoint_xodr(road, lane, float(s)) for s in stations]
    if any(w is None for w in points):
        raise ValueError("Missing road reference")
    if course != "legacy":
        for w in points:
            left = w.get_left_lane()
            if (
                not left
                or left.lane_id != lane + 1
                or left.road_id != road
                or str(w.left_lane_marking.type) != "Broken"
                or any(
                    str(a.lane_type) != "Driving" or a.is_junction or abs(a.lane_width - 3.5) > 0.05
                    for a in (w, left)
                )
            ):
                raise ValueError(f"Invalid two-lane corridor at {w.s}")
    ref = [w.transform for w in points]
    xyz = np.array([[p.location.x, p.location.y, p.location.z] for p in ref])
    yaw = np.unwrap(np.radians([p.rotation.yaw for p in ref]))
    pitch = np.array([p.rotation.pitch for p in ref])
    if course == "legacy":
        return stations, xyz, yaw, pitch
    # OpenDRIVE s follows the road centre, which can lie several lanes away.
    step = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    if np.any((step < 0.2) | (step > 0.8)):
        raise ValueError("Discontinuous road reference")
    distance = stations[0] + np.r_[0.0, np.cumsum(step)]
    grid = np.arange(2.0, distance[-1], 0.5)
    if grid[-1] < 60 + GOAL + 50:
        raise ValueError("Insufficient runout")
    xyz = np.column_stack([np.interp(grid, distance, axis) for axis in xyz.T])
    return grid, xyz, np.interp(grid, distance, yaw), np.interp(grid, distance, pitch)


class SpeedTracker:
    """Track requested acceleration using a short, bounded speed-error integral.

    Calibration is local to the simulated Audi A2. Reset at each new drive.
    """

    def __init__(self):
        self.target = None

    def effort(self, speed, acceleration, grade):
        if not all(map(math.isfinite, (speed, acceleration, grade))) or speed < 0:
            raise ValueError("Invalid simulated speed or demand")
        # Forget accumulated error when switching between braking and propulsion.
        residual = 0.0 if self.target is None else self.target - speed
        if acceleration * residual < 0:
            residual = 0.0
        residual = max(-0.5, min(0.5, residual))
        self.target = max(0.0, speed + residual + DT * acceleration)
        demand = acceleration + 3.0 * residual + 9.81 * grade + 0.42
        # A braking request must never cause positive throttle.
        if acceleration < 0:
            demand = min(0.0, demand)
        return min(0.95, max(0.0, demand * 0.28)), min(0.8, max(0.0, -demand * 0.19))


def check_participants(world, expected=(), *, refresh=False):
    """Check the dedicated scene, including clients joining a paused server."""
    expected = set(expected)

    def inventory():
        return {
            a.id: a.type_id
            for a in world.get_actors()
            if a.type_id.startswith(("vehicle.", "walker.", "sensor.other.collision"))
        }

    actors = inventory()
    if refresh and not actors:
        # A newly connected client may report frame zero and no actors until
        # the next tick. Only advance a dedicated synchronous experiment.
        if world.get_settings().synchronous_mode:
            frame = world.tick(10.0)
        else:
            frame = world.wait_for_tick(10.0).frame
        if frame <= 0 or world.get_snapshot().frame < frame:
            raise RuntimeError("CARLA did not deliver a fresh participant snapshot")
        actors = inventory()
    if set(actors) != expected:
        unexpected = {k: v for k, v in actors.items() if k not in expected}
        raise RuntimeError(
            f"CARLA participant mismatch at frame {world.get_snapshot().frame}: "
            f"unexpected={unexpected}, missing={sorted(expected - actors.keys())}. "
            "Reload the dedicated world before resuming."
        )
    return actors


class Course:
    def __init__(self, port, course="legacy", *, feedback=False):
        self.feedback = feedback
        import carla

        self.api = carla
        self.client = carla.Client("127.0.0.1", port)
        self.client.set_timeout(25.0)
        self.world = self.client.get_world()
        m = self.world.get_map()
        town, road, lane, _ = COURSES[course]
        if m.name.split("/")[-1] not in (town, town + "_Opt"):
            raise ValueError(f"Expected an empty dedicated {town} instance")
        check_participants(self.world, refresh=True)
        self.library = self.world.get_blueprint_library()
        self.grid, self.xyz, self.yaw, self.pitch = lane_reference(m, course)
        self.exit_at = math.inf if course == "legacy" else GOAL + 45
        self.metadata = dict(
            course=course,
            map=m.name,
            road=road,
            lane=lane,
            server=self.client.get_server_version(),
            map_sha=hashlib.sha256(m.to_opendrive().encode()).hexdigest(),
            reference_sha=hashlib.sha256(self.xyz.tobytes()).hexdigest(),
            length_m=float(self.grid[-1] - self.grid[0]),
            heading_change_deg=float(np.degrees(self.yaw[450] - self.yaw[100])),
        )
        self.normal = np.stack((-np.sin(self.yaw), np.cos(self.yaw)), axis=1)
        self.old = self.world.get_settings()
        cfg = self.world.get_settings()
        cfg.synchronous_mode = True
        cfg.fixed_delta_seconds = DT
        cfg.no_rendering_mode = True
        self.world.apply_settings(cfg)

    def close(self):
        self.world.apply_settings(self.old)

    def pose(self, s, d, ped=False, z=0.15):
        carla = self.api
        j = math.floor(2 * (s - 2))
        if not 0 <= j < len(self.grid) - 1:
            raise ValueError("Outside reference line")
        pt = self.xyz[j] + (self.xyz[j + 1] - self.xyz[j]) * (s - self.grid[j]) * 2
        pt[:2] += self.normal[j] * d
        return carla.Transform(
            carla.Location(float(pt[0]), float(pt[1]), float(pt[2] + z)),
            carla.Rotation(
                yaw=float(np.degrees(self.yaw[j])) + (90 if ped else 0),
                pitch=0 if ped else self.pitch[j],
            ),
        )

    def __call__(self, trial):
        check_participants(self.world)
        return Road(self, trial)


class Road:
    def __init__(self, course, trial):
        self.c = course
        self.tracker = SpeedTracker() if course.feedback else None
        self.demands = []
        self.actors = []
        self.sensor = None
        self.contact = False
        self.collisions = []
        self.participants = {}
        self.offset = 52.0
        try:
            self.spawn(trial)
        except Exception:
            self.close()
            raise

    def add(self, model, pose, parent=None):
        bp = self.c.library.find(model)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        actor = self.c.world.spawn_actor(bp, pose, attach_to=parent)
        self.actors.append(actor)
        return actor

    def spawn(self, trial):
        carla = self.c.api
        w = self.c.world
        self.ego = self.add("vehicle.audi.a2", self.c.pose(52.0, 0.0, z=0.36))
        self.ego.apply_control(carla.VehicleControl(brake=1.0))
        for _ in range(12):
            w.tick()
        self.others = []
        for o in trial.traffic(0.0):
            model = "walker.pedestrian.0001" if o.pedestrian else "vehicle.audi.a2"
            a = self.add(
                model, self.c.pose(52.0 + o.x, o.y, o.pedestrian, 0.98 if o.pedestrian else 0.16)
            )
            a.set_simulate_physics(False)
            self.others.append(a)
        self.sensor = self.add("sensor.other.collision", carla.Transform(), self.ego)
        self.sensor.listen(self.hit)
        # Apply target velocities through synchronous batches. Independent async
        # RPCs can otherwise land on opposite sides of the simulator tick.
        for _ in range(5):
            cmds = [
                carla.command.ApplyVehicleControl(self.ego.id, carla.VehicleControl(throttle=0.35)),
                carla.command.ApplyTargetVelocity(
                    self.ego.id, self.ego.get_transform().get_forward_vector() * trial.speed
                ),
            ]
            self.offset = self.locate()[0] + DT * trial.speed
            for o, a in zip(trial.traffic(0.0), self.others, strict=True):
                cmds.append(
                    carla.command.ApplyTransform(
                        a.id,
                        self.c.pose(
                            self.offset + o.x, o.y, o.pedestrian, 0.98 if o.pedestrian else 0.1
                        ),
                    )
                )
            self.advance(cmds)
        self.offset = self.locate()[0]
        if abs(self.ego.get_velocity().length() - trial.speed) > 0.8:
            raise RuntimeError("Initial speed not settled")
        check_participants(w, (a.id for a in self.actors))
        self.participants = {
            "frame": w.get_snapshot().frame,
            "ego": self.ego.id,
            "sensor": self.sensor.id,
            "tracks": {o.key: a.id for o, a in zip(trial.traffic(0.0), self.others, strict=True)},
        }

    def advance(self, cmds):
        errors = [r.error for r in self.c.client.apply_batch_sync(cmds, False) if r.error]
        if errors:
            raise RuntimeError(errors)
        self.c.world.tick()

    def hit(self, event):
        self.contact = True
        self.collisions.append(
            dict(
                frame=event.frame,
                ego=event.actor.id,
                other=event.other_actor.id,
                type=event.other_actor.type_id,
            )
        )

    def locate(self):
        p = self.ego.get_location()
        delta = np.array([p.x, p.y]) - self.c.xyz[:, :2]
        j = int(np.argmin((delta * delta).sum(axis=1)))
        n = self.c.normal[j]
        self.index = j
        return float(self.c.grid[j] + delta[j, 0] * n[1] - delta[j, 1] * n[0]), float(delta[j] @ n)

    def observe(self, t, trial):
        s, d = self.locate()
        vel = self.ego.get_velocity()
        vy = float(self.c.normal[self.index] @ [vel.x, vel.y])
        # The script supplies exact current states of kinematic road users.
        return Scene(
            t, s - self.offset, d, math.hypot(vel.x, vel.y), vy, trial.speed, trial.traffic(t)
        )

    def step(self, steer, acc, t, trial):
        carla = self.c.api
        i = self.index
        grade = math.sin(math.radians(self.c.pitch[i]))
        demand = acc + 9.81 * grade + 0.42
        bend = (self.c.yaw[i + 8] - self.c.yaw[i - 8]) / 8
        if self.tracker is None:
            throttle = min(0.95, max(0.0, demand * 0.28))
            brake = min(0.8, max(0.0, -demand * 0.11))
        else:
            velocity = self.ego.get_velocity()
            speed = math.hypot(velocity.x, velocity.y)
            throttle, brake = self.tracker.effort(speed, acc, grade)
            self.demands.append((acc, grade, throttle, brake))
        ctrl = carla.VehicleControl(
            throttle=throttle,
            brake=brake,
            steer=float(np.clip((steer + 2.5 * bend) * 1.22, -0.45, 0.45)),
        )
        cmds = [carla.command.ApplyVehicleControl(self.ego.id, ctrl)]
        for index, (o, a) in enumerate(zip(trial.traffic(t), self.others, strict=True)):
            # Far traffic continues in the analytical replay beyond the physical
            # course. Never freeze a vehicle at the end or wrap it to the start.
            if o.x >= self.c.exit_at:
                if a is not None:
                    cmds.append(carla.command.DestroyActor(a.id))
                    self.actors.remove(a)
                    self.others[index] = None
                continue
            pose = self.c.pose(self.offset + o.x, o.y, o.pedestrian, 0.98 if o.pedestrian else 0.10)
            cmds.append(carla.command.ApplyTransform(a.id, pose))
        self.advance(cmds)

    def close(self):
        carla = self.c.api
        if self.sensor and self.sensor.is_listening:
            self.sensor.stop()
        if self.actors:
            replies = self.c.client.apply_batch_sync(
                [carla.command.DestroyActor(a.id) for a in reversed(self.actors)], False
            )
            errors = [r.error for r in replies if r.error]
            if errors or len(replies) != len(self.actors):
                raise RuntimeError(f"CARLA did not remove all trial actors: {errors}")
            self.actors.clear()
            self.c.world.tick()
            check_participants(self.c.world)


def build(port, course="legacy", *, feedback=False):
    return Course(port, course, feedback=feedback)
