"""CARLA comparisons against the previous reserve policy, using sensor tracks."""

from dataclasses import asdict, dataclass, replace

from ..perception.crossing_faces import SideMemory, detect_faces
from ..perception.crossing_tracks import conflict
from ..planning.traffic_divergence import RouteFollowing
from ..planning.traffic_reserve import crossing_ceiling
from .traffic_reserve import ReserveCase, ReserveObservations, ReserveTrial
from .traffic_reserve import cases as previous_cases


@dataclass(frozen=True)
class DivergenceCase(ReserveCase):
    updated: bool = False


def cases():
    template = {c.name[:-4]: DivergenceCase(**asdict(c)) for c in previous_cases() if c.reserve}
    for name in (
        "no-return",
        "early",
        "queue",
        "restart",
        "reserve-lead",
        "waiting",
        "moving",
        "flow",
        "flow-mirror",
        "flow-fast",
        "flow-later",
        "side-mirror",
        "return-1.5-3",
        "return-2.5-3",
        "return-3.5-3",
    ):
        if name.startswith("flow"):
            c = replace(
                template["early"],
                departure=2.8 if name == "flow-later" else 1.5,
                cruise={"flow-fast": 2.6, "flow-later": 2.5}.get(name, 2.45),
                side=-1 if name.endswith("mirror") else 1,
            )
        elif name == "side-mirror":
            c = replace(template["no-return"], side=-1)
        else:
            c = template[name]
        for updated in (False, True):
            yield replace(c, name=name + ("-new" if updated else "-old"), updated=updated)


class DivergenceObservations(ReserveObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        if self.longitudinal:
            car = pm.ego_vehicle
            self.follow.ego_v = float(([car.x, car.y] - self.gate.center) @ self.gate.axes[:, 1])
            return super().perceive(perception_model, sensors)
        if pm.agent_vehicles or pm.static_obstacles:
            raise RuntimeError("Simulator labels reached perception")
        pm.behavior_observed_at = float(pm.simulation_time)
        f = self.frame
        self.evidence = self.gate.measure(f["bgr"], f["inverse"], f["cloud"], f["mount"])
        self.detections = detect_faces(f["cloud"], f["mount"], self.gate)
        car = pm.ego_vehicle
        self.u, self.v = map(float, ([car.x, car.y] - self.gate.center) @ self.gate.axes)
        self.speed = float(car.velocity)
        self.tracks = self.memory.step(f["stamp"], self.detections, self.u, self.v)
        self.veto = sorted(
            self.memory.unresolved
            | {t["id"] for t in self.tracks if conflict(t, self.u, self.side, False)}
        )
        self.track = bool(self.veto)
        self.hold = self.guard.update(f["frame"], self.evidence, self.track)
        self.ceiling = self.limit = crossing_ceiling(self.tracks, self.u)


class DivergenceTrial(ReserveTrial):
    def __init__(self, case):
        super().__init__(case)
        if case.updated:
            s = DivergenceObservations(self.ex.pm)
            s.gate, s.guard, s.tracker = self.sensor.gate, self.sensor.guard, self.sensor.tracker
            s.longitudinal, s.side, s.enabled = self.sensor.longitudinal, case.side, True
            s.stable, s.hold, s.limit = True, True, None
            s.memory = SideMemory()
            s.follow = RouteFollowing(self.nominal, s.gate)
            self.ex.perception = self.sensor = s

    def tick(self, **kwargs):
        row = super().tick(**kwargs)
        row["separated"] = getattr(self.sensor.follow, "separated", False)
        return row
