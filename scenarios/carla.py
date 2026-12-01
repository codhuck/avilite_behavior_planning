"""CARLA physics adapter for the controlled straight-road scenario format.

Ego is driven by AVLite. NPC trajectories and signal observations are scripted;
this adapter is a behavior/dynamics test, not a camera or LiDAR benchmark.
"""

import bisect
import fcntl
import hashlib
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability

from .basicsim import BasicSimScenario, ScriptedScenarioPerception
from .timeline import actor_states


def probe_server(options):
    # A mismatched native extension must not abort the runner before cleanup.
    code = """import carla, json, sys
c = carla.Client(sys.argv[1], int(sys.argv[2]))
c.set_timeout(float(sys.argv[3]))
print(json.dumps([c.get_client_version(), c.get_server_version()]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, options.host, str(options.port), str(options.timeout)],
        capture_output=True,
        text=True,
        timeout=options.timeout + 5,
    )
    if result.returncode:
        raise RuntimeError(f"CARLA connection/version probe failed: {result.stderr[-1500:]}")
    versions = json.loads(result.stdout.strip().splitlines()[-1])
    if versions[0] != versions[1]:
        raise RuntimeError(f"CARLA client/server version mismatch: {versions}")
    return versions[0]


class CarlaSession:
    """Exclusive generated-map episode; destroy owned actors and restore the world."""

    def __init__(self, spec):
        self.spec = spec
        self.client = self.world = self.original_map = self.original_settings = None
        self.original_weather = self.lease = None
        self.actors = []
        self.generated = False

    def start(self):
        options = self.spec.carla
        if not options.generate_opendrive:
            raise ValueError("Set carla.generate_opendrive: true on a dedicated idle server")
        key = hashlib.sha256(f"{options.host}:{options.port}".encode()).hexdigest()[:16]
        self.lease = Path(f"/tmp/avlite-scenario-{key}.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another scenario owns this CARLA server") from error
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
            raise RuntimeError(f"Exclusive idle CARLA server required; existing actors: {occupied}")
        self.original_map = original.get_map()
        self.original_settings = original.get_settings()
        self.original_weather = original.get_weather()
        self.generated = True
        self.world = self.client.generate_opendrive_world(
            Path(self.spec.map).read_text(),
            carla.OpendriveGenerationParameters(
                vertex_distance=2.0,
                max_road_length=50.0,
                wall_height=0.0,
                additional_width=3.0,
                smooth_junctions=True,
                enable_mesh_visibility=True,
            ),
        )
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.spec.dt
        settings.no_rendering_mode = options.no_rendering
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        self.world.apply_settings(settings)
        self.frame = self.world.get_snapshot().frame

    def tick(self):
        before = self.world.get_snapshot().frame
        if before != self.frame:
            raise RuntimeError("CARLA was advanced by another client")
        after = self.world.tick(self.spec.carla.timeout)
        if after != before + 1:
            raise RuntimeError("CARLA frame sequence is not exclusive")
        self.frame = after

    def spawn(self, blueprint, transform):
        actor = self.world.try_spawn_actor(blueprint, transform)
        if actor is None:
            raise RuntimeError(f"CARLA spawn failed for {blueprint.id}")
        self.actors.append(actor)
        return actor

    def close(self):
        errors = []
        try:
            for actor in reversed(self.actors):
                try:
                    if actor.is_alive and not actor.destroy():
                        errors.append(f"Could not destroy actor {actor.id}")
                except Exception as error:
                    errors.append(str(error))
            if self.generated:
                try:
                    name = self.original_map.name
                    if name in self.client.get_available_maps():
                        restored = self.client.load_world(name)
                    else:
                        restored = self.client.generate_opendrive_world(
                            self.original_map.to_opendrive()
                        )
                    restored.apply_settings(self.original_settings)
                    restored.set_weather(self.original_weather)
                except Exception as error:
                    errors.append(f"Could not restore CARLA world: {error}")
        finally:
            if self.lease is not None:
                self.lease.close()
            self.lease = None
        if errors:
            raise RuntimeError("; ".join(errors))


def actor_record(actor, identifier, kind):
    transform = actor.get_transform()
    velocity = actor.get_velocity()
    box = actor.bounding_box
    # Bounding boxes can be offset from actor origin; audit the actual body center.
    center = transform.transform(box.location)
    return dict(
        id=identifier,
        kind=kind,
        x=center.x,
        y=-center.y,
        heading=-math.radians(transform.rotation.yaw),
        speed=math.hypot(velocity.x, velocity.y),
        length=2 * box.extent.x,
        width=2 * box.extent.y,
    )


class CarlaScenarioWorld(WorldBridge, abstract=True):
    world_capabilities = frozenset()
    stack_capabilities = frozenset({StackCapability.LOCALIZATION})

    def __init__(self, ego_state, session):
        super().__init__(ego_state)
        self.session = session
        self.spec = session.spec
        self.api = session.api
        self.tick_index = 0
        self.npcs = {}
        self.history = []
        blueprints = session.world.get_blueprint_library()
        bp = blueprints.find(self.spec.carla.ego_blueprint)
        bp.set_attribute("role_name", "avlite-scenario-ego")
        self.vehicle = session.spawn(
            bp, self.transform(ego_state.x, ego_state.y, ego_state.theta, 0.4)
        )
        self.vehicle.apply_control(self.api.VehicleControl(brake=1.0))
        for _ in range(round(1.0 / self.spec.dt)):
            session.tick()
        wheels = self.vehicle.get_physics_control().wheels
        self.max_steer = max(math.radians(w.max_steer_angle) for w in wheels)
        if self.max_steer <= 0:
            raise RuntimeError("CARLA ego has no steerable wheels")
        for actor in self.spec.actors:
            pattern = (
                "walker.pedestrian.*" if actor.kind == "pedestrian" else "vehicle.mercedes.sprinter"
            )
            choices = sorted(blueprints.filter(pattern), key=lambda b: b.id)
            if not choices:
                raise ValueError(f"CARLA has no blueprints for {pattern}")
            chosen = choices[self.spec.seed % len(choices)]
            if chosen.has_attribute("is_invincible"):
                chosen.set_attribute("is_invincible", "false")
            spawned = session.spawn(chosen, self.transform(actor.x, actor.y, actor.heading, 1.0))
            spawned.set_simulate_physics(False)
            self.npcs[actor.id] = spawned
        self.place_npcs(0.0)
        session.tick()
        self.history.append((0.0, self.actor_states()))
        self.get_ego_state()

    def transform(self, x, y, heading, z):
        return self.api.Transform(
            self.api.Location(x=x, y=-y, z=z),
            self.api.Rotation(yaw=-math.degrees(heading)),
        )

    def place_npcs(self, now):
        for state in actor_states(self.spec, now):
            actor = self.npcs[state["id"]]
            box = actor.bounding_box
            z = box.extent.z - box.location.z + 0.05
            actor.set_transform(self.transform(state["x"], state["y"], state["heading"], z))

    def actor_states(self):
        return [actor_record(self.npcs[a.id], a.id, a.kind) for a in self.spec.actors]

    def observation(self, stamp):
        index = bisect.bisect_right([time for time, _ in self.history], stamp) - 1
        return self.history[max(0, index)]

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, self.spec.dt, abs_tol=1e-9):
            raise ValueError("CARLA scenario control dt differs from the configured fixed step")
        if not all(math.isfinite(v) for v in (cmd.acceleration, cmd.steer)):
            raise ValueError("Non-finite CARLA control")
        self.vehicle.apply_control(
            self.api.VehicleControl(
                throttle=min(1.0, max(0.0, cmd.acceleration) / 10.0),
                brake=min(1.0, max(0.0, -cmd.acceleration) / 20.0),
                steer=max(-1.0, min(1.0, -cmd.steer / self.max_steer)),
                reverse=False,
            )
        )
        self.tick_index += 1
        now = self.tick_index * self.spec.dt
        self.place_npcs(now)
        self.session.tick()
        records = self.actor_states()
        previous = {actor["id"]: actor for actor in self.history[-1][1]}
        for record in records:
            old = previous[record["id"]]
            record["speed"] = math.hypot(record["x"] - old["x"], record["y"] - old["y"]) / dt
        self.history.append((now, records))

    def get_ego_state(self):
        state = actor_record(self.vehicle, "ego", "vehicle")
        ego = self.ego_state
        ego.x, ego.y, ego.theta = state["x"], state["y"], state["heading"]
        ego.velocity, ego.length, ego.width = state["speed"], state["length"], state["width"]
        return ego


class CarlaScenarioPerception(ScriptedScenarioPerception, abstract=True):
    def __init__(self, pm, spec, crossings, world):
        super().__init__(pm, spec, crossings)
        self.world = world

    def sample(self, stamp):
        return self.world.observation(stamp)


class CarlaScenario(BasicSimScenario):
    """Same explicit geometry limits as BasicSim, with CARLA ego dynamics."""

    def __init__(self, spec):
        super().__init__(spec)
        if spec.carla is None or not spec.carla.generate_opendrive:
            raise ValueError("CARLA requires explicit carla.generate_opendrive: true")

    @contextmanager
    def create_world(self, pm):
        session = CarlaSession(self.spec)
        try:
            session.start()
            yield CarlaScenarioWorld(pm.ego_vehicle, session)
        finally:
            session.close()

    def create_perception(self, pm, world):
        return CarlaScenarioPerception(pm, self.spec, self.crossings, world)

    def truth(self, world, now):
        if not math.isclose(world.tick_index * self.spec.dt, now, abs_tol=1e-8):
            raise RuntimeError("AVLite and CARLA clocks diverged; no fabricated trace time allowed")
        return world.history[-1][1]

    def runtime_info(self, world):
        return dict(
            scope="AVLite driving CARLA ego physics; scripted NPCs and signal observations; no sensor accuracy claim",
            replay_mode="criteria",
            carla_version=world.session.version,
            npc_blueprints={key: actor.type_id for key, actor in world.npcs.items()},
        )
