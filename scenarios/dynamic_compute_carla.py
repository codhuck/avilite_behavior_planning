"""Physical crossing traffic for the parking task experiment.

Schedules belong to the environment only. The controller receives current
simulator tracks; this adapter is not a camera/LiDAR detector.
"""

import math

import numpy as np
from shapely.geometry import Polygon

from ..execution.dynamic_clearance import MovingFootprint
from .compute_carla import ComputeCarlaWorld

CASES = ("clear", "pedestrian", "crossing_vehicle", "mixed_occupied")


def traffic_specs(case, seed=51):
    if case not in CASES:
        raise ValueError("Unknown dynamic scenario")
    jitter = float(np.random.default_rng(seed).uniform(-0.4, 0.4))
    specs = []
    if case == "pedestrian":
        specs = [dict(kind="walker", x=8, y=-5, start=5 + jitter, speed=1.2)]
    elif case == "crossing_vehicle":
        specs = [dict(kind="vehicle", x=12, y=-10, start=3 + jitter, speed=2.8)]
    elif case == "mixed_occupied":
        specs = [
            dict(kind="walker", x=7, y=-5, start=max(0, jitter), speed=1.2),
            dict(kind="walker", x=20, y=-5, start=14 + jitter, speed=1.1),
            dict(kind="walker", x=22, y=-7, start=15 + jitter, speed=1.4),
            dict(kind="vehicle", x=25, y=-12, start=13 + jitter, speed=2.8),
        ]
    return specs


class DynamicComputeCarlaWorld(ComputeCarlaWorld, abstract=True):
    def __init__(self, *args, case="clear", seed=51, **kwargs):
        self.traffic = []
        super().__init__(*args, occupied=case == "mixed_occupied", **kwargs)
        try:
            lib = self.world.get_blueprint_library()
            for i, spec in enumerate(traffic_specs(case, seed)):
                if spec["kind"] == "walker":
                    bp = sorted(lib.filter("walker.pedestrian.*"), key=lambda b: b.id)[i]
                    if bp.has_attribute("is_invincible"):
                        bp.set_attribute("is_invincible", "false")
                    height = 1.0
                else:
                    bp, height = lib.find("vehicle.audi.tt"), 0.4
                    bp.set_attribute("color", "180,40,30")
                actor = self.world.spawn_actor(
                    bp,
                    self.api.Transform(
                        self.api.Location(x=spec["x"] + 40, y=-spec["y"], z=height),
                        self.api.Rotation(yaw=-90),
                    ),
                )
                self.actors.append(actor)
                self.traffic.append(dict(actor=actor, spec=spec, integral=0.0))
                if spec["kind"] == "vehicle":
                    actor.apply_control(self.api.VehicleControl(brake=1))
            for _ in range(20):
                self.world.tick()
            self._update()
        except BaseException:
            self.close()
            raise

    def control_ego_state(self, cmd, dt=0.05):
        for item in self.traffic:
            actor, spec = item["actor"], item["spec"]
            active = self.simulation_time >= spec["start"] and -actor.get_location().y < 22
            if spec["kind"] == "walker":
                actor.apply_control(
                    self.api.WalkerControl(
                        direction=self.api.Vector3D(0, -1, 0), speed=spec["speed"] if active else 0
                    )
                )
            else:
                v = actor.get_velocity()
                speed = math.hypot(v.x, v.y)
                error = (spec["speed"] if active else 0) - speed
                item["integral"] = float(np.clip(item["integral"] + error * dt, -1, 1))
                effort = 0.6 * error + 0.15 * item["integral"]
                actor.apply_control(
                    self.api.VehicleControl(
                        throttle=float(np.clip(effort, 0, 0.7)) if active else 0,
                        brake=float(np.clip(-effort, 0, 1)) if active else 1,
                        steer=0,
                        manual_gear_shift=True,
                        gear=1,
                    )
                )
        super().control_ego_state(cmd, dt)

    def tracks(self):
        tracks = []
        for item in self.traffic:
            actor = item["actor"]
            corners = actor.bounding_box.get_world_vertices(actor.get_transform())
            polygon = Polygon([(p.x - 40, -p.y) for p in corners]).convex_hull
            v = actor.get_velocity()
            if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
                raise ValueError(
                    f"Invalid actor geometry: id={actor.id}, type={actor.type_id}, pose={actor.get_transform()}, bbox={actor.bounding_box}"
                )
            tracks.append(MovingFootprint(str(actor.id), polygon, v.x, -v.y))
        return tracks

    def collision_obstacles(self):
        return self.obstacles(self.simulation_time) + [t.polygon for t in self.tracks()]

    def traffic_snapshot(self):
        return [
            dict(id=t.identity, x=t.polygon.centroid.x, y=t.polygon.centroid.y, vx=t.vx, vy=t.vy)
            for t in self.tracks()
        ]
