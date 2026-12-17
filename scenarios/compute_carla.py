"""Exclusive CARLA physics adapter for the compute/motion experiment.

Localization and parked-object polygons are simulator ground truth. No camera
or LiDAR perception is claimed. Importing the plugin never imports CARLA.
"""

import math

import numpy as np
from avlite.c40_execution.c41_world_bridge import WorldBridge
from avlite.c50_common.c51_capabilities import StackCapability
from shapely.geometry import Polygon, box

from ..execution.compute_task import ComputeParkingOption
from ..parking.planner import ParkingRequest
from ..planning.computation import HandoverOption


def make_carla_options():
    """Surveyed bays with enough approach distance for a real rear axle."""
    result = []
    for i, entry in enumerate((5.0, 12.0)):
        goal = (entry + 12.0, 11.0, math.pi / 2)
        request = ParkingRequest(
            goal, box(goal[0] - 1.8, 8, goal[0] + 1.8, 14), box(-5, -4, 45, 18)
        )
        result.append(
            ComputeParkingOption(
                HandoverOption(f"bay_{i}", entry, math.hypot(12, 11) * 1.25 / 0.4 + 6),
                (entry, 0.0, 0.0),
                request,
            )
        )
    return tuple(result)


class ComputeCarlaWorld(WorldBridge, abstract=True):
    """Run AVLite commands through CARLA, with body-centered map coordinates."""

    world_capabilities = frozenset()
    stack_capabilities = frozenset({StackCapability.LOCALIZATION})
    supports_directional_parking = True
    simulator_name = "CARLA"

    def __init__(
        self,
        ego_state,
        pm,
        controller,
        setting,
        *,
        world,
        occupied=False,
        obstacle_events=(),
        actuation_events=(),
    ):
        import carla

        self.api, self.world = carla, world
        self.ego_state, self.pm = ego_state, pm
        self.contacts, self.actors, self.parked = [], [], []
        self.obstacle_events = list(obstacle_events)
        self.environment_events = []
        self.simulation_time, self.actuation_scale = 0.0, 1.0
        self.actuation_events = list(actuation_events)
        if any(
            not math.isfinite(t) or t < 0 or not math.isfinite(scale) or not 0 < scale <= 1
            for t, scale in self.actuation_events
        ) or self.actuation_events != sorted(self.actuation_events):
            raise ValueError("Ordered actuation changes with scales in (0, 1] required")
        if any(not math.isfinite(t) or t < 0 for t, _ in self.obstacle_events):
            raise ValueError("Obstacle events require nonnegative simulation times")
        if self.obstacle_events != sorted(self.obstacle_events, key=lambda e: e[0]):
            raise ValueError("Obstacle events must be ordered")
        self.supports_ground_truth_localization = True
        self.controller = controller
        try:
            bp = world.get_blueprint_library().find("vehicle.audi.a2")
            self.vehicle = world.spawn_actor(bp, carla.Transform(carla.Location(x=40, y=0, z=0.4)))
            self.actors.append(self.vehicle)
            self.vehicle.apply_control(carla.VehicleControl(brake=1))
            if occupied:
                actor = world.spawn_actor(
                    bp,
                    carla.Transform(carla.Location(x=57, y=-11, z=0.4), carla.Rotation(yaw=-90)),
                )
                actor.apply_control(carla.VehicleControl(hand_brake=True))
                self.actors.append(actor)
                self.parked.append(actor)
            for _ in range(25):
                world.tick()
            collision = world.spawn_actor(
                world.get_blueprint_library().find("sensor.other.collision"),
                carla.Transform(),
                attach_to=self.vehicle,
            )
            self.actors.append(collision)
            collision.listen(self._contact)
            # A probe can close immediately after construction. Tick once so
            # the asynchronous sensor has registered before stop/destroy.
            world.tick()
            physics = self.vehicle.get_physics_control()
            positions = np.array([[w.position.x, w.position.y] for w in physics.wheels])
            controller.ego_distance_front_axle = float(
                np.linalg.norm(positions[:2].mean(0) - positions[2:].mean(0)) / 100
            )
            controller.rear_offset = controller.ego_distance_front_axle / 2
            self.steer_limit = max(math.radians(w.max_steer_angle) for w in physics.wheels)
            bbox = self.vehicle.bounding_box
            physical_length = 2 * (bbox.extent.x + abs(bbox.location.x))
            physical_width = 2 * (bbox.extent.y + abs(bbox.location.y))
            if physical_length > 4.5 or physical_width > 1.8:
                raise ValueError("Vehicle exceeds the learned planning envelope")
            # A conservative collision envelope; never shrink the physical car
            # or relax the scheduler's training-domain admission check.
            ego_state.length, ego_state.width = 4.5, 1.8
            self.vehicle_geometry = dict(
                blueprint=bp.id,
                physical_length=physical_length,
                physical_width=physical_width,
                length=ego_state.length,
                width=ego_state.width,
                wheelbase=controller.ego_distance_front_axle,
                steering_limit=self.steer_limit,
                controller_reference="rear_axle",
                rear_offset=controller.rear_offset,
            )
            self._update()
        except BaseException:
            self.close()
            raise

    def _contact(self, event):
        self.contacts.append(dict(frame=event.frame, other=event.other_actor.type_id))

    def _update(self):
        t, v = self.vehicle.get_transform(), self.vehicle.get_velocity()
        ego = self.ego_state
        ego.x, ego.y, ego.theta = t.location.x - 40, -t.location.y, -math.radians(t.rotation.yaw)
        ego.z, ego.velocity = t.location.z, math.hypot(v.x, v.y)
        ego.longitudinal_velocity = v.x * math.cos(ego.theta) - v.y * math.sin(ego.theta)

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, self.world.get_settings().fixed_delta_seconds, abs_tol=1e-8):
            raise ValueError("CARLA and executor timesteps differ")
        while self.actuation_events and self.simulation_time >= self.actuation_events[0][0]:
            scheduled, self.actuation_scale = self.actuation_events.pop(0)
            self.environment_events.append(
                dict(
                    kind="actuation_scale",
                    scheduled=scheduled,
                    observed=self.simulation_time,
                    scale=self.actuation_scale,
                )
            )
        previous = self.vehicle.get_control().reverse
        reverse = getattr(cmd, "direction", 1) < 0
        changing = previous != reverse and self.ego_state.velocity > 0.02
        throttle = float(np.clip(cmd.acceleration / 3, 0, 1)) * self.actuation_scale
        brake = float(np.clip(-cmd.acceleration / 6, 0, 1))
        if getattr(cmd, "hold_brake", False) or changing:
            throttle, brake = 0.0, 1.0
        if changing:
            reverse = previous
        self.vehicle.apply_control(
            self.api.VehicleControl(
                throttle=throttle,
                brake=brake,
                steer=float(np.clip(-cmd.steer / self.steer_limit, -1, 1)),
                reverse=reverse,
                manual_gear_shift=True,
                gear=-1 if reverse else 1,
            )
        )
        self.world.tick()
        self.simulation_time += dt
        self._update()

    def get_ground_truth_perception_model(self):
        return self.pm

    def obstacles(self, simulation_time):
        # Controlled actor insertion, not a pedestrian or sensor experiment.
        # The scheduler receives only the actors already present, never the schedule.
        while self.obstacle_events and simulation_time >= self.obstacle_events[0][0]:
            scheduled, poses = self.obstacle_events.pop(0)
            for x, y, yaw in poses:
                actor = self.world.spawn_actor(
                    self.world.get_blueprint_library().find("vehicle.audi.a2"),
                    self.api.Transform(
                        self.api.Location(x=x + 40, y=-y, z=0.4),
                        self.api.Rotation(yaw=-math.degrees(yaw)),
                    ),
                )
                self.actors.append(actor)
                self.parked.append(actor)
                actor.apply_control(self.api.VehicleControl(hand_brake=True))
            self.environment_events.append(
                dict(scheduled=scheduled, observed=simulation_time, inserted=len(poses))
            )
        polygons = []
        for actor in self.parked:
            vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
            polygons.append(Polygon([(v.x - 40, -v.y) for v in vertices]).convex_hull)
        return polygons

    def close(self):
        had_actors = bool(self.actors)
        for actor in reversed(self.actors):
            if actor.is_alive:
                if hasattr(actor, "stop"):
                    actor.stop()
                actor.destroy()
        self.actors.clear()
        if had_actors:
            # get_actors() is snapshot-backed. Flush removals before a later
            # runner checks that the exclusively owned world is empty.
            self.world.tick()
