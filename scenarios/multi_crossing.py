"""Opt-in sensor trials with transverse traffic and a longitudinal pull-out."""

import math
from dataclasses import dataclass, replace

from ..perception.crossing_tracks import LaneTracker, conflict, detect
from .sensor_crossing import CrossingObservations, SensorCase, SensorCrossing


@dataclass(frozen=True)
class TrafficCase(SensorCase):
    lost_at: float | None = None
    layout: str = "screen"
    tracking: bool = True


class TrafficObservations(CrossingObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        if pm.agent_vehicles or pm.static_obstacles:
            raise RuntimeError("Simulator labels reached perception")
        pm.behavior_observed_at = float(pm.simulation_time)
        f = self.frame
        self.evidence = self.gate.measure(f["bgr"], f["inverse"], f["cloud"], f["mount"])
        self.detections = detect(f["cloud"], f["mount"], self.gate, self.longitudinal)
        self.tracks = self.tracker.step(f["stamp"], self.detections)
        ego = pm.ego_vehicle
        self.u = float(([ego.x, ego.y] - self.gate.center) @ self.gate.axes[:, 0])
        self.veto = [
            t["id"] for t in self.tracks if conflict(t, self.u, self.side, self.longitudinal)
        ]
        self.track = bool(self.veto) if self.enabled else self.evidence.lidar == "occupied"
        self.hold = self.guard.update(f["frame"], self.evidence, self.track)


class TrafficTrial(SensorCrossing):
    def __init__(self, case):
        super().__init__(case)
        s = TrafficObservations(self.ex.pm)
        s.gate, s.guard = self.sensor.gate, self.sensor.guard
        s.hold = True
        s.tracker = LaneTracker()
        s.longitudinal = case.layout == "pull"
        s.side = case.side
        s.enabled = case.tracking
        self.ex.perception = self.sensor = s

    def context(self, ex):
        base = super().context(ex)
        # A conflict beyond the camera's near limit still vetoes movement.
        if self.sensor.enabled and self.sensor.veto:
            return replace(base, yield_required=True)
        return base

    def actors_at(self, now):
        if now < 1.45 - 1e-8 or self.spec.empty:
            return []
        gate = self.sensor.gate

        def vehicle(key, u, v, direction=1, bus=False):
            a = self.car(48, 0, 0, key)
            x, y = gate.center + gate.axes @ [u, v * self.spec.side]
            return replace(
                a,
                x=x,
                y=y,
                theta=a.theta + self.spec.side * direction * math.pi / 2,
                length=8.0 if bus else 4.0,
                width=2.5 if bus else 1.8,
            )

        t = now - 1.45
        if self.spec.layout == "pull":
            ramp = max(0.0, now - self.spec.departure)
            d = min(ramp, 2.0)
            return [vehicle(3, d * (ramp - d / 2), 3.25, 0), vehicle(4, 3.0 + 1.45 * t, -3.25, 0)]
        if self.spec.layout in ("return", "late"):
            turn = 8.5 if self.spec.layout == "return" else 11.0
            v = min(6.0, max(0.0, 2 * (now - 4))) - min(15.0, max(0.0, 2.5 * (now - turn)))
            return [vehicle(3, 0, v), vehicle(4, 4.5, -min(12.0, 6.5 + t), -1)]
        if self.spec.layout == "blocked":
            return [vehicle(3, 0, min(11.0, -8.0 + 3 * t), bus=True), vehicle(4, 4.5, 0)]
        if self.spec.layout == "convoy":
            return [
                vehicle(3, 0, min(12.0, -5.0 + 2.5 * t)),
                vehicle(4, 0, min(6.0, -14.0 + 2.5 * t)),
                vehicle(5, 4.5, max(-12.0, 7.0 - 2 * t), -1),
            ]
        return [
            vehicle(3, 0, min(12.0, -9.0 + 3 * t), bus=True),
            vehicle(4, 4.5, max(-10.0, 3.0 - 0.9 * t), -1),
        ]

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        s = self.sensor
        row.update(
            ego_u=s.u,
            tracks=s.tracks,
            veto=s.veto,
            hold=s.hold,
            detections=[vars(d) for d in s.detections],
        )
        return row
