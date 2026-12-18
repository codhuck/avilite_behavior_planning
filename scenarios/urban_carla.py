"""Town10 CARLA physics, Traffic Manager vehicles and controlled crossing walkers.

AVLite drives ego. Perception reads current simulator state, not RGB detections.
Only this session's actors are destroyed; an occupied server is rejected.
"""

import bisect
import fcntl
import hashlib
import math
import queue
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability

from ..execution.runtime import BehaviorStanleyController
from ..execution.vehicle_actuation import AccelerationTracker, TownAudiTracker
from ..perception.environment import CrossingOccupancy, TrafficSignal
from ..planning.route_blockage import RouteBlockageMonitor
from ..settings import PluginSettings
from .basicsim import UrbanSimController
from .carla import CarlaSession, actor_record, probe_server
from .evaluation import footprint
from .timeline import signal_states
from .traffic_safety import (
    approaching_crosswalk,
    crossing_exit,
    merge_speed_limit,
    pedestrian_conflicts,
    walking_path_blocked,
)
from .urban_detour import DetourTask
from .urban_town import UrbanPerception, UrbanTownScenario


class TownSession(CarlaSession):
    def start(self):
        options = self.spec.carla
        if options.generate_opendrive:
            raise ValueError("Town scenes load the packaged map, not generated OpenDRIVE")
        key = hashlib.sha256(f"{options.host}:{options.port}".encode()).hexdigest()[:16]
        self.lease = Path(f"/tmp/avlite-scenario-{key}.lock").open("a")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.version = probe_server(options)
        import carla

        self.api = carla
        self.client = carla.Client(options.host, options.port)
        self.client.set_timeout(options.timeout)
        original = self.client.get_world()
        occupied = [
            a.id
            for a in original.get_actors()
            if a.type_id.startswith(("vehicle.", "walker.", "sensor.", "controller."))
        ]
        if occupied:
            raise RuntimeError(f"Exclusive idle server required; existing actors: {occupied}")
        self.original_map = original.get_map()
        self.original_settings = original.get_settings()
        self.original_weather = original.get_weather()
        target = next(
            (m for m in self.client.get_available_maps() if m.rsplit("/", 1)[-1] == "Town10HD_Opt"),
            None,
        )
        if target is None:
            raise RuntimeError("Packaged Town10HD_Opt map is unavailable")
        self.map_changed = self.original_map.name.rsplit("/", 1)[-1] != "Town10HD_Opt"
        self.generated = True
        self.world = self.client.load_world(target) if self.map_changed else original
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.spec.dt
        settings.no_rendering_mode = options.no_rendering
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        self.world.apply_settings(settings)
        self.world.set_weather(carla.WeatherParameters.ClearNoon)
        self.frame = self.world.get_snapshot().frame
        self.map_sha256 = hashlib.sha256(self.world.get_map().to_opendrive().encode()).hexdigest()

    def close(self):
        errors = []
        try:
            for actor in reversed(self.actors):
                try:
                    if actor.is_alive and not actor.destroy():
                        errors.append(f"Could not destroy owned actor {actor.id}")
                except Exception as error:
                    errors.append(str(error))
            if self.generated:
                try:
                    restored = self.world
                    if self.map_changed:
                        restored = self.client.load_world(self.original_map.name.rsplit("/", 1)[-1])
                    restored.apply_settings(self.original_settings)
                    restored.set_weather(self.original_weather)
                except Exception as error:
                    errors.append(f"Could not restore world settings: {error}")
        finally:
            if self.lease is not None:
                self.lease.close()
            self.lease = None
        if errors:
            raise RuntimeError("; ".join(errors))


class TownCarlaWorld(WorldBridge, abstract=True):
    world_capabilities = frozenset()
    stack_capabilities = frozenset({StackCapability.LOCALIZATION})

    def physical_actors(self):
        return self.spec.actors

    def __init__(self, ego, session, scene, recording=None):
        super().__init__(ego)
        self.session, self.scene, self.spec, self.api = session, scene, scene.spec, session.api
        self.tick_index, self.npcs, self.history = 0, {}, []
        self.contacts, self.environment_failures = [], []
        self.traffic_contacts = []
        self.actuation = (
            TownAudiTracker()
            if self.spec.carla.ego_blueprint == "vehicle.audi.a2"
            else AccelerationTracker()
        )
        self.last_control = {}
        self.walker_holds, self.walker_events = set(), []
        self.walker_exits = {}
        self.walker_via = {}
        self.crossing_trigger = None
        self.traffic_holds, self.traffic_clear_since, self.traffic_guard_events = set(), {}, []
        self.idle_since = {}
        self.traffic_progress = {
            key: initial
            for key, (_, initial, _) in scene.paths.items()
            if key.startswith("traffic_")
        }
        self.start_frame = session.frame
        self.camera = self.encoder = None
        self.images, self.frames_written = queue.Queue(maxsize=32), 0
        self.camera_frames = []
        self.tm = None
        self.lights, self.light_originals = {}, []
        blueprints = session.world.get_blueprint_library()
        road_map = session.world.get_map()
        # Reject mismatched Town geometry before spawning any actor.
        for x, y in scene.route.path[::20]:
            wp = road_map.get_waypoint(self.api.Location(x=x, y=-y))
            if math.hypot(wp.transform.location.x - x, wp.transform.location.y + y) > 2:
                raise ValueError("Recorded route does not align with the loaded CARLA map")
        bp = blueprints.find(self.spec.carla.ego_blueprint)
        bp.set_attribute("role_name", "avlite-urban-ego")
        self.vehicle = session.spawn(bp, self.transform(ego.x, ego.y, ego.theta))
        # Select first gear while held still: neutral engine rev-up followed
        # by clutch engagement otherwise creates an artificial launch impulse.
        self.vehicle.apply_control(self.api.VehicleControl(brake=1, manual_gear_shift=True, gear=1))
        for spec in self.physical_actors():
            if spec.kind == "pedestrian":
                bp = sorted(blueprints.filter("walker.pedestrian.*"), key=lambda b: b.id)[
                    self.spec.seed % len(blueprints.filter("walker.pedestrian.*"))
                ]
                bp.set_attribute("is_invincible", "false")
            else:
                name = (
                    "vehicle.mitsubishi.fusorosa"
                    if scene.layout_case == "stopped_bus" and spec.id.startswith("blocker_")
                    else "vehicle.mercedes.sprinter"
                    if spec.id == "occluding_van"
                    else "vehicle.audi.a2"
                )
                bp = blueprints.find(name)
                bp.set_attribute("role_name", "avlite-urban-" + spec.id)
            actor = session.spawn(bp, self.transform(spec.x, spec.y, spec.heading))
            self.npcs[spec.id] = actor
            if spec.kind == "vehicle":
                actor.apply_control(self.api.VehicleControl(brake=1, hand_brake=True))
        for actor in session.world.get_actors().filter("traffic.traffic_light*"):
            self.light_originals.append((actor, actor.get_state(), actor.is_frozen()))
            actor.freeze(True)
            actor.set_state(self.api.TrafficLightState.Green)
            key = actor.get_opendrive_id()
            if key in {s.id for s in scene.spec.signals}:
                self.lights[key] = actor
        expected_lights = {s.id for s in scene.spec.signals}
        if set(self.lights) != expected_lights:
            raise ValueError(
                f"Unmatched CARLA traffic light IDs: {expected_lights - set(self.lights)}"
            )
        # Settle suspension and walker ground contact before episode time starts.
        for _ in range(round(1.5 / self.spec.dt)):
            session.tick()
        wheels = self.vehicle.get_physics_control().wheels
        self.max_steer = max(math.radians(w.max_steer_angle) for w in wheels)
        if self.max_steer <= 0:
            raise RuntimeError("No steerable wheels")
        states = [actor_record(self.vehicle, "ego", "vehicle"), *self.actor_states()]
        bodies = [footprint(s) for s in states]
        if any(a.intersects(b) for i, a in enumerate(bodies) for b in bodies[i + 1 :]):
            raise ValueError("Physical actor bounding boxes overlap at initialization")
        self.actor_names = {a.id: key for key, a in self.npcs.items()}
        self.actor_names[self.vehicle.id] = "ego"
        for name, actor in [("ego", self.vehicle), *self.npcs.items()]:
            sensor = session.world.spawn_actor(
                blueprints.find("sensor.other.collision"), self.api.Transform(), attach_to=actor
            )
            session.actors.append(sensor)
            sensor.listen(lambda event, name=name: self.record_contact(name, event))
        self.start_background(session)
        if recording is not None:
            Path(recording).parent.mkdir(parents=True, exist_ok=True)
            bp = blueprints.find("sensor.camera.rgb")
            for key, value in {
                "image_size_x": "960",
                "image_size_y": "540",
                "fov": "90",
                "sensor_tick": "0.0",
            }.items():
                bp.set_attribute(key, value)
            self.camera = session.world.spawn_actor(
                bp,
                self.api.Transform(self.api.Location(x=-7, z=3.5), self.api.Rotation(pitch=-15)),
                attach_to=self.vehicle,
            )
            session.actors.append(self.camera)
            self.camera.listen(self._image)
            self.encoder = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgra",
                    "-video_size",
                    "960x540",
                    "-framerate",
                    str(1 / self.spec.dt),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    str(recording),
                ],
                stdin=subprocess.PIPE,
            )
        self.start_frame = session.frame
        self.set_signals(0)
        self.history.append((0.0, self.actor_states()))
        self.get_ego_state()

    def start_background(self, session):
        self.tm = session.client.get_trafficmanager(self.spec.carla.port + 6000)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(self.spec.seed)
        self.tm.set_hybrid_physics_mode(False)
        for spec in self.spec.actors:
            if spec.id.startswith("traffic_"):
                actor = self.npcs[spec.id]
                actor.apply_control(self.api.VehicleControl())
                actor.set_autopilot(True, self.spec.carla.port + 6000)
                self.configure_traffic(actor, spec)

    def _image(self, image):
        try:
            self.images.put_nowait(image)
        except queue.Full:
            self.environment_failures.append("camera_queue_overflow")

    def record_contact(self, name, event):
        record = dict(
            frame=event.frame,
            time=max(0, (event.frame - self.start_frame) * self.spec.dt),
            participant=name,
            other=self.actor_names.get(event.other_actor.id, event.other_actor.type_id),
            other_type=event.other_actor.type_id,
            other_id=event.other_actor.id,
            impulse=float(event.normal_impulse.length()),
        )
        (self.contacts if name == "ego" else self.traffic_contacts).append(record)

    def transform(self, x, y, heading):
        location = self.api.Location(x=float(x), y=float(-y))
        wp = self.session.world.get_map().get_waypoint(location, lane_type=self.api.LaneType.Any)
        location.z = wp.transform.location.z + 0.5
        return self.api.Transform(location, self.api.Rotation(yaw=-math.degrees(heading)))

    def set_signals(self, now):
        for key, state in signal_states(self.spec, now).items():
            self.lights[key].set_state(getattr(self.api.TrafficLightState, state))

    def signal_states(self):
        return {key: str(light.get_state()).split(".")[-1] for key, light in self.lights.items()}

    def actor_states(self):
        records = []
        for spec in self.spec.actors:
            actor = self.npcs[spec.id]
            if not actor.is_alive:
                self.environment_failures.append(f"lost_actor:{spec.id}")
                raise RuntimeError(f"Lost physical actor {spec.id}")
            record = actor_record(actor, spec.id, spec.kind)
            if min(record["length"], record["width"]) <= 0.05 or abs(actor.get_location().z) > 10:
                raise RuntimeError(f"Invalid physical actor {spec.id}")
            records.append(record)
        return records

    def observation(self, stamp):
        index = bisect.bisect_right([t for t, _ in self.history], stamp) - 1
        return self.history[max(0, index)]

    def get_ego_state(self):
        state = actor_record(self.vehicle, "ego", "vehicle")
        ego = self.ego_state
        ego.x, ego.y, ego.theta = state["x"], state["y"], state["heading"]
        ego.velocity, ego.length, ego.width = state["speed"], state["length"], state["width"]
        return ego

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, self.spec.dt, abs_tol=1e-9):
            raise ValueError("CARLA/executor timestep mismatch")
        if not all(math.isfinite(v) for v in (cmd.acceleration, cmd.steer)):
            raise ValueError("Non-finite command")
        speed = self.get_ego_state().velocity
        controller = getattr(self.scene, "controller", None)
        trajectory = getattr(controller, "tj", None)
        target_speed = (
            None if trajectory is None else float(trajectory.velocity[trajectory.current_wp])
        )
        requested = float(cmd.acceleration)
        merge_limit = getattr(self.scene, "merge_limit", None)
        if merge_limit is not None:
            requested = min(requested, max(-3.0, 1.5 * (merge_limit - speed)))
        if isinstance(self.actuation, TownAudiTracker):
            # Track the exact endpoint even between reference samples.
            ego = self.ego_state
            remaining = math.dist((ego.x, ego.y), self.scene.route.path[-1])
            gate = getattr(self.scene, "gate_distance", None)
            if getattr(self.scene, "junction_hold", None):
                gate = 0.0
            if gate is not None:
                remaining = min(remaining, gate)
            if remaining < 9 or gate is not None:
                cap = min(0.78 * remaining, math.sqrt(2.5 * remaining))
                requested = min(requested, max(-4.0, 2.0 * (cap - speed)))
        pedals = self.actuation.update(requested, speed, dt)
        self.last_control = dict(
            acceleration_command=float(cmd.acceleration),
            acceleration_target=pedals.requested_acceleration,
            acceleration_measured=pedals.measured_acceleration,
            throttle=pedals.throttle,
            brake=pedals.brake,
            steer=float(cmd.steer),
            target_speed=target_speed,
            merge_limit=merge_limit,
        )
        control = self.api.VehicleControl(
            throttle=pedals.throttle,
            brake=pedals.brake,
            steer=float(np.clip(-cmd.steer / self.max_steer, -1, 1)),
            manual_gear_shift=hasattr(self.actuation, "gear") or speed < 2.0,
            gear=getattr(self.actuation, "gear", 1),
        )
        # Await command acknowledgement before advancing physics. Async
        # apply_control can otherwise arrive a frame after world.tick.
        responses = self.session.client.apply_batch_sync(
            [self.api.command.ApplyVehicleControl(self.vehicle.id, control)], False
        )
        if len(responses) != 1 or responses[0].error:
            raise RuntimeError("CARLA ego control was not acknowledged")
        now = self.tick_index * self.spec.dt
        self.set_signals(now + dt)
        self.advance_background(now)
        self.session.tick()
        applied = self.vehicle.get_control()
        self.last_control.update(
            applied_throttle=float(applied.throttle),
            applied_brake=float(applied.brake),
            applied_gear=int(applied.gear),
            applied_manual_gear=bool(applied.manual_gear_shift),
        )
        self.tick_index += 1
        self.history.append((self.tick_index * self.spec.dt, self.actor_states()))
        self.drain_images()

    def advance_background(self, now):
        self.guard_background_traffic(now)
        states = self.history[-1][1]
        bodies = [s for s in states if s["kind"] == "vehicle"]
        pedestrian_states = {s["id"]: s for s in states if s["kind"] == "pedestrian"}
        if pedestrian_states:
            bodies.append(actor_record(self.vehicle, "ego", "vehicle"))
            self.trigger_walkers(now, bodies[-1])
        for spec in self.spec.actors:
            if spec.kind != "pedestrian":
                continue
            actor = self.npcs[spec.id]
            line, _, end = self.scene.paths[spec.id]
            position = actor.get_location()
            target = line.interpolate(end)
            ready = self.walker_ready(spec, now)
            if ready and spec.id not in self.walker_exits and self.scene.target_crossing:
                alternative = crossing_exit(
                    pedestrian_states[spec.id],
                    target,
                    self.scene.crossings[self.scene.target_crossing],
                    bodies,
                    self.walker_exits.values(),
                )
                if alternative is not None:
                    via, alternative = alternative
                    self.walker_via[spec.id] = via
                    self.walker_exits[spec.id] = alternative
                    self.walker_events.append(
                        dict(
                            time=now,
                            actor=spec.id,
                            action="alternate_exit",
                            via=list(via.coords[0]),
                            xy=list(alternative.coords[0]),
                        )
                    )
            target = self.walker_exits.get(spec.id, target)
            if spec.id in self.walker_via:
                via = self.walker_via[spec.id]
                if math.hypot(via.x - position.x, via.y + position.y) < 0.55:
                    del self.walker_via[spec.id]
                else:
                    target = via
            dx, dy = target.x - position.x, -target.y - position.y
            distance = math.hypot(dx, dy)
            walking = ready and distance > 0.4
            blocked = walking and walking_path_blocked(
                pedestrian_states[spec.id], math.atan2(dy, dx), spec.speed, bodies
            )
            if blocked != (spec.id in self.walker_holds):
                self.walker_events.append(
                    dict(time=now, actor=spec.id, action="wait" if blocked else "resume")
                )
            if blocked:
                self.walker_holds.add(spec.id)
            else:
                self.walker_holds.discard(spec.id)
            actor.apply_control(
                self.api.WalkerControl(
                    direction=self.api.Vector3D(
                        dx / max(distance, 1e-6), dy / max(distance, 1e-6), 0
                    ),
                    speed=spec.speed if walking and not blocked else 0,
                )
            )

    def trigger_walkers(self, now, ego):
        """Start the trial clock when ego reaches the crosswalk approach."""
        from shapely.geometry import Point

        trial = self.scene.walker_trial
        if trial is None or self.crossing_trigger is not None:
            return
        crossing = self.scene.crossings[self.scene.target_crossing]
        if crossing.distance(Point(ego["x"], ego["y"])) <= trial["trigger_distance_m"]:
            self.crossing_trigger = now

    def walker_ready(self, spec, now):
        trial = self.scene.walker_trial
        if trial is None:
            return now >= spec.start_time
        return (
            trial["mode"] != "curb"
            and self.crossing_trigger is not None
            and now >= self.crossing_trigger + spec.start_time
        )

    def configure_traffic(self, actor, spec):
        """Apply the same routing policy on startup and after pedestrian holds."""
        self.tm.auto_lane_change(actor, self.scene.free_traffic)
        self.tm.set_desired_speed(actor, spec.speed * 3.6)
        self.tm.distance_to_leading_vehicle(actor, 3)
        self.tm.ignore_walkers_percentage(actor, 0)
        self.tm.ignore_vehicles_percentage(actor, 0)
        if self.scene.free_traffic:
            return
        line, _, end = self.scene.paths[spec.id]
        # Reinstall only the untraversed suffix on resumption.
        path = [
            self.api.Location(x=p.x, y=-p.y, z=0.3)
            for p in (
                line.interpolate(s) for s in np.arange(self.traffic_progress[spec.id] + 3, end, 4)
            )
        ]
        self.tm.set_path(actor, path)

    def guard_background_traffic(self, now):
        states = self.history[-1][1]
        pedestrians = [s for s in states if s["kind"] == "pedestrian"]
        long_run = self.spec.duration > 90
        if not pedestrians and not long_run:
            return
        crossing = None
        busy = []
        if pedestrians and getattr(self.scene, "walker_trial", None):
            crossing = self.scene.crossings[self.scene.target_crossing]
            busy = [p["id"] for p in pedestrians if crossing.intersects(footprint(p))]
        for state in states:
            key = state["id"]
            if not key.startswith("traffic_"):
                continue
            actor = self.npcs[key]
            # On long missions Traffic Manager may despawn queued vehicles.
            # Keep the physical actor and collision sensor throughout. Briefly
            # take over the brake, then re-enrol using the usual resume path.
            if long_run and key not in self.traffic_holds:
                if state["speed"] > 0.1:
                    self.idle_since.pop(key, None)
                elif now - self.idle_since.setdefault(key, now) >= 60:
                    actor.set_autopilot(False, self.spec.carla.port + 6000)
                    self.traffic_holds.add(key)
                    self.idle_since.pop(key)
                    self.traffic_guard_events.append(dict(time=now, actor=key, action="idle_hold"))
            if not pedestrians and key not in self.traffic_holds:
                continue
            if not self.scene.free_traffic:
                line, _, end = self.scene.paths[key]
                previous = self.traffic_progress[key]
                samples = np.arange(max(0, previous - 1), min(end, previous + 5) + 0.1, 0.25)
                self.traffic_progress[key] = max(
                    previous,
                    min(
                        samples,
                        key=lambda s: math.hypot(
                            line.interpolate(s).x - state["x"], line.interpolate(s).y - state["y"]
                        ),
                    ),
                )
            # Use a short forward corridor while stopped, so a car does not
            # resume into a pedestrian just because its current speed is zero.
            vehicle = dict(state, speed=max(state["speed"], 2.0))
            conflicts = pedestrian_conflicts(vehicle, pedestrians)
            # A stationary car has no predicted conflict once it has braked.
            # Keep yielding while anyone remains on the crosswalk ahead.
            if busy and not conflicts and approaching_crosswalk(state, crossing):
                conflicts = busy
            if conflicts:
                self.traffic_clear_since.pop(key, None)
                if key not in self.traffic_holds:
                    actor.set_autopilot(False, self.spec.carla.port + 6000)
                    self.traffic_holds.add(key)
                    self.traffic_guard_events.append(
                        dict(time=now, actor=key, action="yield", pedestrians=conflicts)
                    )
            elif key in self.traffic_holds:
                clear = self.traffic_clear_since.setdefault(key, now)
                if now - clear < 0.8:
                    continue
                actor.set_autopilot(True, self.spec.carla.port + 6000)
                spec = next(a for a in self.spec.actors if a.id == key)
                self.configure_traffic(actor, spec)
                self.traffic_holds.remove(key)
                self.traffic_clear_since.pop(key, None)
                self.traffic_guard_events.append(dict(time=now, actor=key, action="resume"))

        if self.traffic_holds:
            self.brake_held_vehicles()

    def brake_held_vehicles(self):
        # Re-send through the synchronous API every tick. A cached client
        # command may have been superseded by Traffic Manager on handover.
        brakes = [
            self.api.command.ApplyVehicleControl(
                self.npcs[key].id, self.api.VehicleControl(throttle=0.0, brake=0.6)
            )
            for key in sorted(self.traffic_holds)
        ]
        replies = self.session.client.apply_batch_sync(brakes, False)
        if len(replies) != len(brakes) or any(reply.error for reply in replies):
            raise RuntimeError("CARLA background brake command was not acknowledged")

    def drain_images(self, timeout=0.02):
        if self.encoder is None:
            return
        # GPU cameras can lag physics by several frames. They are recording only,
        # never used as a fabricated current-frame perception input.
        while True:
            try:
                image = self.images.get(timeout=timeout)
            except queue.Empty:
                return
            if self.camera_frames and image.frame <= self.camera_frames[-1]:
                raise RuntimeError("Camera frame order regressed")
            self.encoder.stdin.write(image.raw_data)
            self.camera_frames.append(image.frame)
            self.frames_written += 1
            timeout = 0

    def close(self):
        errors = []

        def attempt(action):
            try:
                action()
            except Exception as error:
                errors.append(str(error))

        attempt(lambda: self.drain_images(timeout=0.3))
        if self.camera is not None:
            attempt(self.camera.stop)
        if self.encoder is not None:
            attempt(self.encoder.stdin.close)

            def finish_encoding():
                if self.encoder.wait(timeout=30):
                    raise RuntimeError("Video encoding failed")

            attempt(finish_encoding)
        if self.tm is not None:
            for key, actor in self.npcs.items():
                if key.startswith("traffic_") and actor.is_alive:
                    attempt(
                        lambda actor=actor: actor.set_autopilot(False, self.spec.carla.port + 6000)
                    )
            attempt(lambda: self.tm.set_synchronous_mode(False))
        for actor, state, frozen in self.light_originals:
            if actor.is_alive:
                attempt(lambda actor=actor, state=state: actor.set_state(state))
                attempt(lambda actor=actor, frozen=frozen: actor.freeze(frozen))
        if errors:
            raise RuntimeError("; ".join(errors))


def junction_hold(scene, pm, previous=None):
    """Keep a stopped ego upstream when a busy crossing leaves no room to turn."""
    from shapely.geometry import Point

    obs = pm.environment_observation
    if obs.status != "ok" or not 0 <= pm.simulation_time - obs.time <= 0.3:
        return previous
    crossings = {
        marker.map_ref: marker.occupied
        for marker in obs.markers
        if isinstance(marker, CrossingOccupancy)
    }
    if previous and crossings.get(previous) is not False:
        return previous
    ego = pm.ego_vehicle
    if abs(ego.velocity) > 0.1:
        return None
    front = scene.line.project(Point(ego.x, ego.y)) + ego.length / 2
    for stop in scene.stops.values():
        if not 0 <= stop - front <= 4:
            continue
        for key, busy in crossings.items():
            area = scene.crossings.get(key)
            if busy is not True or area is None or not scene.line.intersects(area):
                continue
            exit_s = scene.line.project(area.centroid)
            if not 0 < exit_s - stop <= 4 * ego.length:
                continue
            # Another approach can start moving as the pedestrians leave.
            # Wait before entering the junction rather than in the turn.
            if any(
                a.length > 1
                and abs(a.velocity) < 0.15
                and area.distance(Point(a.x, a.y)) < a.length
                for a in pm.agent_vehicles
            ):
                return key
    return None


class TownCarlaPerception(UrbanPerception, abstract=True):
    def __init__(self, pm, scene, world):
        super().__init__(pm, scene)
        self.world = world

    def sample(self, stamp):
        return self.world.observation(stamp)

    def perceive(self, perception_model=None, sensors=None):
        from dataclasses import replace

        pm = super().perceive(perception_model, sensors)
        observation = pm.environment_observation
        if hasattr(self.scene, "junction_hold"):
            self.scene.junction_hold = junction_hold(self.scene, pm, self.scene.junction_hold)
        diversion = getattr(self.scene, "diversion", None)
        if diversion and diversion.installed and observation.status == "ok":
            self.scene.merge_limit = merge_speed_limit(
                pm.ego_vehicle, pm.agent_vehicles, pm.simulation_time - observation.time
            )
        states = self.world.signal_states()
        if observation.status == "ok":
            pm.environment_observation = replace(
                observation,
                markers=tuple(
                    replace(m, state=states[m.map_ref]) if isinstance(m, TrafficSignal) else m
                    for m in observation.markers
                ),
            )
        return pm


class UrbanCarlaScenario(UrbanTownScenario):
    world_class = TownCarlaWorld

    def __init__(self, spec, layout, recording=None):
        super().__init__(spec, layout)
        self.layout_case = layout["case"]
        self.control_profile = layout.get("control_profile", "baseline")
        if self.control_profile not in ("baseline", "urban"):
            raise ValueError("Unknown Town10 control profile")
        self.walker_trial = layout.get("walker_trial")
        self.free_traffic = layout.get("free_traffic", False)
        self.recording = recording
        self._failure_info = {}
        self.blockage = RouteBlockageMonitor(self.route.path)
        self.blockage_events = []
        self._blockage_state = None
        self.blockage_status = {}
        self.detour = layout.get("detour")
        self.early_detour = layout.get("early_detour")
        self.diversion = None
        self.merge_limit = None
        self.junction_hold = None
        self.gate_distance = None
        if spec.backend != "carla" or spec.carla is None:
            raise ValueError("Explicit CARLA options required")

    @contextmanager
    def create_world(self, pm):
        session = TownSession(self.spec)
        previous_profile = PluginSettings.profile_clear_crossings
        previous_deceleration = PluginSettings.max_deceleration
        PluginSettings.profile_clear_crossings = True
        if self.control_profile == "urban":
            PluginSettings.max_deceleration = 1.0
        world = None
        try:
            session.start()
            # Retain the object during partial initialization so TM/camera cleanup runs.
            world = self.world_class.__new__(self.world_class)
            world.__init__(pm.ego_vehicle, session, self, self.recording)
            yield world
        finally:
            try:
                if world is not None:
                    try:
                        world.close()
                    finally:
                        self._failure_info = dict(
                            carla_version=getattr(session, "version", None),
                            collision_sensor_events=list(getattr(world, "contacts", [])),
                            traffic_collision_events=list(getattr(world, "traffic_contacts", [])),
                            traffic_guard_events=list(getattr(world, "traffic_guard_events", [])),
                            walker_events=list(getattr(world, "walker_events", [])),
                            environment_failures=list(getattr(world, "environment_failures", [])),
                            last_control=getattr(world, "last_control", {}),
                            frames_written=getattr(world, "frames_written", 0),
                        )
            finally:
                PluginSettings.profile_clear_crossings = previous_profile
                PluginSettings.max_deceleration = previous_deceleration
                session.close()

    def failure_diagnostics(self):
        return self._failure_info

    def create_controller(self):
        if self.control_profile == "urban":
            controller = UrbanSimController()
        else:
            controller = BehaviorStanleyController()
            controller.valpha = 2.0
            controller.vbeta = controller.vgamma = 0.0
            controller.ego_max_acceleration = 1.4
        # Keep the same CARLA braking authority and pedal mapping in both arms.
        controller.ego_min_acceleration = -4.0
        self.controller = controller
        return controller

    def create_tasks(self, pm, coordinator):
        if not self.detour:
            return []
        self.diversion = DetourTask(self, coordinator)
        return [self.diversion]

    def update_audit(self, audit, executer):
        if self.diversion:
            self.diversion.update_audit(audit)

    def frame_info(self, world, pm):
        observation = getattr(pm, "environment_observation", None)
        now = world.tick_index * self.spec.dt
        fresh = (
            observation is not None
            and observation.status == "ok"
            and 0 <= now - observation.time <= 0.3
        )
        status = self.blockage.update(now, pm.ego_vehicle, pm.agent_vehicles, fresh=fresh)
        if status["state"] != self._blockage_state:
            self.blockage_events.append(dict(time=now, **status))
            self._blockage_state = status["state"]
        self.blockage_status = status
        return dict(
            control=dict(world.last_control),
            route_blockage=status,
            junction_hold=self.junction_hold,
            active_route=self.active_route(),
            mission_blocked=bool(self.diversion and self.diversion.mission_blocked),
        )

    def create_perception(self, pm, world):
        return TownCarlaPerception(pm, self, world)

    def truth(self, world, now):
        if not math.isclose(world.tick_index * self.spec.dt, now, abs_tol=1e-8):
            raise RuntimeError("AVLite and CARLA clocks diverged")
        return world.history[-1][1]

    def active_route(self):
        if not self.diversion or not self.diversion.installed:
            return "primary"
        return "upstream" if self.diversion.selected is self.early_detour else "detour"

    def runtime_info(self, world):
        return dict(
            scope="Town10 CARLA physics; Traffic Manager vehicles; simulator-state observations, not camera perception",
            replay_mode="criteria",
            carla_version=world.session.version,
            control_profile=self.control_profile,
            controller_class=type(self.controller).__name__,
            stop_deceleration_mps2=PluginSettings.max_deceleration,
            physical_map_sha256=world.session.map_sha256,
            collision_sensor_events=list(world.contacts),
            traffic_collision_events=list(world.traffic_contacts),
            traffic_guard_events=list(world.traffic_guard_events),
            walker_events=list(world.walker_events),
            crossing_trigger_s=world.crossing_trigger,
            walker_trial=self.walker_trial,
            free_traffic=self.free_traffic,
            background_policy="Traffic Manager with pedestrian-conflict guard; walkers wait before occupied paths",
            blockage_events=list(self.blockage_events),
            active_route=self.active_route(),
            detour_events=self.diversion.events if self.diversion else [],
            route_length_m=self.line.length,
            environment_failures=list(world.environment_failures),
            frames_written=world.frames_written,
            npc_blueprints={key: a.type_id for key, a in world.npcs.items()},
        )

    def run(self, emit):
        result = super().run(emit)
        # Cleanup drains pending sensor callbacks. Include their final events
        # rather than keeping the snapshot taken before camera shutdown.
        for key in (
            "collision_sensor_events",
            "traffic_collision_events",
            "environment_failures",
            "frames_written",
        ):
            if key in self._failure_info:
                result[key] = self._failure_info[key]
        if result.get("collision_sensor_events"):
            result["failures"].append("CARLA collision sensor reported contact")
        if result.get("environment_failures"):
            result["failures"].append("Invalid environment or incomplete camera stream")
        if any(
            e["other_type"].startswith(("vehicle.", "walker.")) and e["impulse"] > 0.1
            for e in result.get("traffic_collision_events", [])
        ):
            result["failures"].append("Background traffic collision reported")
        if getattr(self, "diversion", None) and self.diversion.mission_blocked:
            result["mission_status"] = "blocked_common_access"
            result["failures"] = [
                f for f in result["failures"] if f != "Route not completed within the time budget"
            ]
            result["failures"].append("Mission blocked: stationary obstacle on both outgoing paths")
        result["passed"] = not result["failures"]
        return result
