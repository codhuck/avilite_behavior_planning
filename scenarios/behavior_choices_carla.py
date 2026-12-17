"""Dedicated CARLA dynamics check for behavior choices, with scripted actor tracks.

Ego uses CARLA physics. Other actors are kinematic fixtures; observations come
from simulator state, not camera/LiDAR inference. No background server is shared.
"""

import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentType
from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability

from ..execution.commands import DirectionalAckermannCommand
from .carla import CarlaSession, actor_record


class ChoiceCarlaSession:
    """Lease an idle server, create an explicit test surface and restore its map."""

    def __init__(self, port=2100):
        self.temp = tempfile.TemporaryDirectory(prefix="avlite-choice-carla-")
        path = Path(self.temp.name) / "course.xodr"
        path.write_text("""<?xml version="1.0" standalone="yes"?>
<OpenDRIVE><header revMajor="1" revMinor="4" name="behavior_choices" version="1"/>
<road name="fixture" length="240" id="1" junction="-1"><link/>
<planView><geometry s="0" x="-60" y="0" hdg="0" length="240"><line/></geometry></planView>
<elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
<lanes><laneSection s="0">
<left><lane id="1" type="driving" level="false"><link/>
<width sOffset="0" a="30" b="0" c="0" d="0"/></lane></left>
<center><lane id="0" type="none" level="false"><link/></lane></center>
<right><lane id="-1" type="driving" level="false"><link/>
<width sOffset="0" a="30" b="0" c="0" d="0"/></lane></right>
</laneSection></lanes></road></OpenDRIVE>""")
        options = SimpleNamespace(
            host="127.0.0.1", port=port, timeout=30, generate_opendrive=True, no_rendering=True
        )
        self.session = CarlaSession(SimpleNamespace(carla=options, map=path, dt=0.05))

    def start(self):
        self.session.start()

    def create_world(self, ex):
        self.bridge = ChoiceCarlaWorld(ex.ego_state, ex.pm, ex.controller, self.session)
        return self.bridge

    def close(self):
        try:
            self.session.close()
        finally:
            self.temp.cleanup()


class ChoiceCarlaWorld(WorldBridge, abstract=True):
    world_capabilities = frozenset()
    stack_capabilities = frozenset({StackCapability.LOCALIZATION, StackCapability.DETECTION})
    supports_directional_parking = True

    def __init__(self, ego, pm, controller, session):
        super().__init__(ego, perception_model=pm)
        self.pm, self.controller, self.session = pm, controller, session
        self.api = session.api
        self.contacts, self.npcs = [], {}
        bp = session.world.get_blueprint_library().find("vehicle.audi.a2")
        self.vehicle = session.spawn(bp, self.transform(ego.x, ego.y, ego.theta, 0.5))
        self.vehicle.apply_control(self.api.VehicleControl(brake=1))
        for _ in range(30):
            session.tick()
        wheels = self.vehicle.get_physics_control().wheels
        positions = np.array([[w.position.x, w.position.y, w.position.z] for w in wheels])
        self.wheelbase = float(np.linalg.norm(positions[:2].mean(0) - positions[2:].mean(0)) / 100)
        self.max_steer = max(math.radians(w.max_steer_angle) for w in wheels)
        controller.ego_distance_front_axle = self.wheelbase
        sensor = session.world.spawn_actor(
            session.world.get_blueprint_library().find("sensor.other.collision"),
            self.api.Transform(),
            attach_to=self.vehicle,
        )
        session.actors.append(sensor)
        sensor.listen(
            lambda e: self.contacts.append(dict(frame=e.frame, other=e.other_actor.type_id))
        )
        self.get_ego_state()

    def transform(self, x, y, yaw, z):
        return self.api.Transform(
            self.api.Location(x=float(x), y=float(-y), z=float(z)),
            self.api.Rotation(yaw=-math.degrees(yaw)),
        )

    def sync_actors(self, states):
        ids = {a.agent_id for a in states}
        if len(ids) != len(states):
            raise ValueError("Scenario actors require distinct IDs")
        for identity in set(self.npcs) - ids:
            actor = self.npcs.pop(identity)
            actor.destroy()
        for state in states:
            actor = self.npcs.get(state.agent_id)
            if actor is None:
                pattern = (
                    "walker.pedestrian.*"
                    if state.agent_type == AgentType.PEDESTRIAN
                    else ("vehicle.mitsubishi.fusorosa" if state.length >= 7 else "vehicle.audi.a2")
                )
                bp = sorted(
                    self.session.world.get_blueprint_library().filter(pattern), key=lambda b: b.id
                )[0]
                if bp.has_attribute("is_invincible"):
                    bp.set_attribute("is_invincible", "false")
                actor = self.session.spawn(bp, self.transform(state.x, state.y, state.theta, 1))
                actor.set_simulate_physics(False)
                self.npcs[state.agent_id] = actor
            bbox = actor.bounding_box
            # Align body centre with the published actor centre, including mesh offset.
            yaw = state.theta
            offset_x = bbox.location.x * math.cos(yaw) + bbox.location.y * math.sin(yaw)
            offset_y = bbox.location.x * math.sin(yaw) - bbox.location.y * math.cos(yaw)
            actor.set_transform(
                self.transform(
                    state.x - offset_x,
                    state.y - offset_y,
                    yaw,
                    bbox.extent.z - bbox.location.z + 0.02,
                )
            )
            state.length = max(state.length, 2 * bbox.extent.x)
            state.width = max(state.width, 2 * bbox.extent.y)

    def parking_geometry(self):
        return dict(wheelbase=self.wheelbase, rear_offset=self.wheelbase / 2)

    def get_ground_truth_perception_model(self):
        return self.pm

    def get_ego_state(self):
        record = actor_record(self.vehicle, "ego", "vehicle")
        ego = self.ego_state
        ego.x, ego.y, ego.theta = record["x"], record["y"], record["heading"]
        ego.velocity, ego.length, ego.width = record["speed"], record["length"], record["width"]
        velocity = self.vehicle.get_velocity()
        ego.longitudinal_velocity = velocity.x * math.cos(ego.theta) - velocity.y * math.sin(
            ego.theta
        )
        return ego

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, 0.05) or not np.isfinite([cmd.acceleration, cmd.steer]).all():
            raise ValueError("Invalid CARLA timestep or command")
        directional = isinstance(cmd, DirectionalAckermannCommand)
        reverse = directional and cmd.direction < 0
        throttle = float(np.clip(cmd.acceleration / 3, 0, 1))
        brake = float(np.clip(-cmd.acceleration / 5, 0, 1))
        if directional and cmd.hold_brake:
            throttle, brake = 0.0, 1.0
        old_reverse = self.vehicle.get_control().reverse
        if reverse != old_reverse and self.get_ego_state().velocity > 0.02:
            reverse, throttle, brake = old_reverse, 0.0, 1.0
        self.vehicle.apply_control(
            self.api.VehicleControl(
                throttle=throttle,
                brake=brake,
                steer=float(np.clip(-cmd.steer / self.max_steer, -1, 1)),
                reverse=reverse,
                manual_gear_shift=True,
                gear=-1 if reverse else 1,
            )
        )
        self.session.tick()
        self.get_ego_state()
