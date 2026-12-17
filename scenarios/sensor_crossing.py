"""Opt-in CARLA crossing on the surveyed AVLite bend. No simulator actor feed."""

import math
import queue
from dataclasses import asdict, dataclass, replace

import numpy as np
from avlite.c40_execution.c49_settings import ExecutionSettings

from ..perception.crossing_evidence import Crossing, CrossingGuard
from .departure_monitor import Baseline, DepartureCase
from .rule_behavior import FixtureObservations


@dataclass(frozen=True)
class SensorCase(DepartureCase):
    departure: float | None = 5.0
    lost_at: float | None = 2.6
    outage: str = ""
    restore_at: float | None = None
    recover: bool = True
    empty: bool = False
    crossing_speed: float = 2.0


class Rig:
    """Read paired frames from rigidly mounted CARLA sensors at 20 Hz."""

    def __init__(self, world):
        self.world = world
        self.streams = []
        self.sensors = []
        self.add(
            "camera.rgb",
            -12,
            image_size_x=640,
            image_size_y=360,
            fov=100,
            enable_postprocess_effects="false",
        )
        self.add(
            "lidar.ray_cast",
            0,
            channels=64,
            points_per_second=900000,
            rotation_frequency=20,
            range=40,
            upper_fov=5,
            lower_fov=-43,
            dropoff_general_rate=0,
            dropoff_intensity_limit=0,
            dropoff_zero_intensity=0,
        )
        for _ in range(3):
            self.world.session.tick()
        self.world.get_ego_state()

    def add(self, name, pitch, **attributes):
        api = self.world.api
        session = self.world.session
        bp = session.world.get_blueprint_library().find("sensor." + name)
        for k, v in attributes.items():
            bp.set_attribute(k, str(v))
        sensor = session.world.spawn_actor(
            bp,
            api.Transform(api.Location(z=2.2), api.Rotation(pitch=pitch)),
            attach_to=self.world.vehicle,
        )
        session.actors.append(sensor)
        self.sensors.append(sensor)
        stream = queue.Queue()
        sensor.listen(stream.put)
        self.streams.append(stream)

    def read(self):
        frame = self.world.session.frame
        pair = []
        for stream in self.streams:
            msg = stream.get(timeout=5)
            while msg.frame < frame:
                msg = stream.get(timeout=5)
            if msg.frame != frame:
                raise RuntimeError("Missing sensor frame")
            pair.append(msg)
        rgb, lidar = pair
        if abs(rgb.timestamp - lidar.timestamp) > 1e-5:
            raise RuntimeError("Sensor timestamps disagree")
        return dict(
            frame=frame,
            stamp=rgb.timestamp,
            bgr=np.frombuffer(rgb.raw_data, np.uint8).reshape(360, 640, 4)[:, :, :3],
            inverse=np.array(rgb.transform.get_inverse_matrix()),
            cloud=np.frombuffer(lidar.raw_data, np.float32).reshape(-1, 4),
            mount=np.array(lidar.transform.get_matrix()),
        )


class CrossingObservations(FixtureObservations, abstract=True):
    """Report occupancy from the pair, even when the primary track is unavailable."""

    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        if pm.agent_vehicles or pm.static_obstacles:
            raise RuntimeError("Ground-truth detections reached the sensor trial")
        pm.behavior_observed_at = float(pm.simulation_time)
        frame = self.frame
        self.evidence = self.gate.measure(
            frame["bgr"], frame["inverse"], frame["cloud"], frame["mount"]
        )
        self.track = None if self.drop_track else self.evidence.lidar == "occupied"
        self.hold = self.guard.update(frame["frame"], self.evidence, self.track)


class SensorCrossing(Baseline):
    """Use the same route skills and behavior task, with a local crossing condition."""

    def __init__(self, case):
        super().__init__(case, False)
        ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
        self.sensor = CrossingObservations(self.ex.pm)
        self.ex.perception = self.sensor
        self.committed = False
        self.sensor.hold = True
        self.sensor.guard = CrossingGuard(recover=case.recover)
        self.sensor.gate = Crossing(
            *self.nominal[48], math.atan2(*(self.nominal[49] - self.nominal[47])[::-1])
        )
        self.sensor.frame = None

    def attach(self, session):
        self.ex.world = session.create_world(self.ex)
        self.rig = Rig(self.ex.world)

        def forbidden():
            raise RuntimeError("Simulator detections requested")

        self.ex.world.get_ground_truth_perception_model = forbidden

    def actors_at(self, now):
        if self.spec.empty or now < 1.45 - 1e-8:
            return []
        a = self.car(48, 0, 0, 3)
        yaw = a.theta + self.spec.side * math.pi / 2
        moving = self.spec.departure is not None and now >= self.spec.departure
        d = min(10.0, (now - self.spec.departure) * self.spec.crossing_speed) if moving else 0.0
        return [
            replace(
                a,
                x=a.x + d * math.cos(yaw),
                y=a.y + d * math.sin(yaw),
                theta=yaw,
                velocity=self.spec.crossing_speed if moving and d < 10 else 0.0,
            )
        ]

    def context(self, ex):
        base = super().context(ex)
        sensor = self.sensor
        # One crossing, one direction. Once inside the last visible approach
        # interval the front-facing pair can no longer survey the full gate.
        if not sensor.hold and base.fresh():
            ego = ex.pm.ego_vehicle
            ahead = (sensor.gate.center - [ego.x, ego.y]) @ sensor.gate.axes[:, 0]
            if ahead < 5.8:
                self.committed = True
        # Once committed the ground patch moves below the camera. A new
        # LiDAR obstacle remains a veto even when the RGB view is incomplete.
        hold = sensor.hold if not self.committed else sensor.evidence.lidar == "occupied"
        return replace(base, yield_required=hold)

    def tick(self, **kwargs):
        now = self.ex.elapsed_sim_time
        s = self.sensor
        raw = self.rig.read()
        s.frame = raw.copy()
        c = self.spec
        s.drop_track = c.lost_at is not None and now >= c.lost_at - 1e-8
        fault = (
            c.outage if s.drop_track and (c.restore_at is None or now < c.restore_at - 1e-8) else ""
        )
        if fault:
            s.frame[fault] = None
        row = super().tick(**kwargs)
        g = s.guard
        row.update(
            asdict(s.evidence),
            frame=raw["frame"],
            sensor_stamp=raw["stamp"],
            track=s.track,
            outage=fault,
            guard=g.reason,
            clear_frames=g.clear_frames,
            missing=g.missing,
            release_frame=g.release_frame,
            committed=self.committed,
        )
        self.raw = raw
        return row
