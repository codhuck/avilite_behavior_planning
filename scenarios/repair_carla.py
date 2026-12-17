"""Physical CARLA fixture for the finite surveyed plan-repair road.

The generated surface has no lane semantics: drivable polygons are supplied by
the benchmark. Tracks are simulator measurements, not camera/LiDAR detections.
"""

import math

import numpy as np
from shapely.affinity import translate

from ..planning.moving_handover import ActorTrack, HandoverLimits
from .moving_carla import MovingCarlaWorld


class RepairCourse:
    speed = 8.0
    limits = HandoverLimits()

    def __init__(self, scene):
        self.scene = scene

    def poses(self, case, stamp, seed):
        return self.scene.poses(stamp)


class RepairCarlaWorld(MovingCarlaWorld, abstract=True):
    def _drive(self, actor, target, steer):
        velocity = actor.get_velocity()
        speed = math.hypot(velocity.x, velocity.y)
        error = target - speed
        integral = float(np.clip(self.integrals.get(actor.id, 0) + error * 0.05, -3, 5))
        if speed < 0.08 and target < 0.08:
            integral = 0.0
        self.integrals[actor.id] = integral
        effort = 0.4 * error + 0.12 * integral
        brake = float(np.clip(-effort, 0, 0.08))
        # Avoid low-speed wheel-lock impulses; the motion compiler supplies a
        # gentle final approach so coasting does not require a late hard stop.
        if 0.08 < speed < 1.4:
            brake = 0.0
        actor.apply_control(
            self.api.VehicleControl(
                throttle=float(np.clip(effort, 0, 0.65)),
                brake=brake,
                steer=float(np.clip(steer / math.radians(70), -1, 1)),
                manual_gear_shift=True,
                gear=2,
            )
        )

    def physical_state(self):
        command = self.vehicle.get_control()
        acceleration = self.vehicle.get_acceleration()
        return dict(
            gear=command.gear,
            throttle=command.throttle,
            brake=command.brake,
            z=self.vehicle.get_location().z,
            acceleration=[acceleration.x, acceleration.y, acceleration.z],
        )

    def __init__(self, ego, pm, controller, setting, *, world, scene):
        super().__init__(
            ego,
            pm,
            controller,
            setting,
            world=world,
            course=RepairCourse(scene),
            case=scene.case,
            seed=scene.seed,
        )
        # Orient the curb vehicle BEFORE the episode. During the episode it
        # moves under vehicle controls; the script never overwrites a transform.
        for identity, kind, actor in self.traffic:
            if identity == "return_blocker":
                pose = actor.get_transform()
                pose.rotation.yaw = -90.0
                actor.set_transform(pose)
        world.tick()
        self.origin = self.vehicle.get_location().x
        self.origin_y = self.vehicle.get_location().y
        self._update()

    def _update(self):
        super()._update()
        self.ego_state.y += getattr(self, "origin_y", 0.0)

    def tracks(self):
        return tuple(
            ActorTrack(t.identity, translate(t.polygon, yoff=self.origin_y), t.vx, t.vy)
            for t in super().tracks()
        )

    def control_ego_state(self, cmd, dt=0.05):
        if not math.isclose(dt, self.world.get_settings().fixed_delta_seconds, abs_tol=1e-8):
            raise ValueError("CARLA/executor step mismatch")
        for identity, kind, actor in self.traffic:
            if kind == "walker":
                y = -actor.get_location().y
                actor.apply_control(
                    self.api.WalkerControl(
                        direction=self.api.Vector3D(0, 1, 0),
                        speed=1.0 if self.simulation_time >= 7 and y > -5 else 0.0,
                    )
                )
            elif identity == "rival":
                self._drive(actor, 4.0, 0.0)
            elif identity == "return_blocker":
                y = -actor.get_location().y
                self._drive(
                    actor, min(1.5, max(0.0, -y)) if self.simulation_time >= 2 else 0.0, 0.0
                )
            else:
                actor.apply_control(self.api.VehicleControl(brake=1.0))
        self.target_speed = max(0.0, min(12.0, self.target_speed + cmd.acceleration * dt))
        self._drive(self.vehicle, self.target_speed, -cmd.steer)
        self.world.tick()
        self.simulation_time += dt
        self._update()
