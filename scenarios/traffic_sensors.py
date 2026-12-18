"""Scripted CARLA encounters on the flat, two-lane behavior course."""

import math
from dataclasses import dataclass

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentState, AgentType
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import Polygon

from ..planning.behavior_policy import BehaviorContext
from .rule_behavior import FixtureObservations, RuleBehaviorFixture
from .sensor_crossing import Rig

EVENTS = (
    "cut_in",
    "hidden_walker",
    "oncoming",
    "lead_brakes",
    "both_blocked",
    "rgb_gap",
    "lidar_gap",
)
BYPASS = {"both_blocked", "oncoming", "rgb_gap", "lidar_gap"}


@dataclass(frozen=True)
class Encounter:
    name: str
    speed: float
    density: int

    def actors(self, now, elapsed):
        """Only the simulator and scorer have access to this script."""

        def car(i, x, y, yaw=0, length=4):
            return AgentState(
                agent_id=i, x=x, y=y, theta=yaw, length=length, width=2.2 if length > 7 else 1.8
            )

        result = [
            car(i + 10, 70 + 10 * i - 4 * now, 9, math.pi)
            for i in range(self.density)
            if 70 + 10 * i - 4 * now > -15
        ]
        if self.name in BYPASS:
            result.append(car(1, 32, 0, length=8))
            if self.name == "oncoming":
                for i in range(self.density):
                    x = 22 + 12 * i - 5 * now
                    if x > -10:
                        result.append(car(2 + i, x, 4.2, math.pi))
            if self.name == "both_blocked":
                result.append(car(2, 24, 4.2))
        elif self.name == "hidden_walker":
            result.append(car(1, 24, -4.4, length=8))
            # The pedestrian starts on the far side of the bus and passes its nose.
            walker = car(2, 30, min(7, -5 + 1.6 * elapsed), math.pi / 2)
            walker.length = walker.width = 0.55
            walker.agent_type = AgentType.PEDESTRIAN
            result.append(walker)
        elif self.name == "cut_in":
            y = -4.2 * max(0, 1 - elapsed / 1.6)
            x = 19 + now + 5 * max(0, elapsed - 5)
            if x < 125:
                result.append(car(1, x, y, math.atan2(4.2, 1.6) if 0 < elapsed < 1.6 else 0))
        elif self.name == "lead_brakes":
            # Match cruise, brake to rest in 0.8 s and pull away after a dwell.
            duration = min(elapsed, 0.8)
            x = (
                19
                + self.speed * (now - elapsed + duration - duration**2 / 1.6)
                + 6 * max(0, elapsed - 6)
            )
            if x < 125:
                result.append(car(1, x, 0))
        else:
            raise ValueError(self.name)
        return result


def sense(frame, ego, diagnostics=None):
    """Return two occupancy flags and a validity bit. Only for this surveyed pad.

    The LiDAR measures occupied space. RGB is a frame health check only.
    A tall obstruction at the surveyed bus bay calls for the bypass skill.
    Other objects in the approach or the bypass lane require yielding.
    """
    image, cloud, mount = frame["bgr"], frame["cloud"], frame["mount"]
    if (
        image is None
        or image.shape != (360, 640, 3)
        or image.dtype != np.uint8
        or np.ptp(image[::8, ::8]) < 20
        or cloud is None
        or cloud.ndim != 2
        or cloud.shape[1] != 4
        or len(cloud) < 100
        or mount is None
        or mount.shape != (4, 4)
        or not np.isfinite(cloud).all()
        or not np.isfinite(mount).all()
    ):
        return False, False, False
    xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
    if np.count_nonzero(abs(xyz[:, 2]) < 0.15) < 100:
        return False, False, False
    x, y, z = xyz[xyz[:, 2] > 0.22].T
    y = -y
    ahead = x - ego.x
    # The roof scanner sees the bonnet and rear panels as the car turns.
    # Filter in the oriented body frame, not a fixed radius around the sensor.
    dy = y - ego.y
    c, s = math.cos(ego.theta), math.sin(ego.theta)
    body = (abs(c * ahead + s * dy) <= ego.length / 2) & (abs(c * dy - s * ahead) <= ego.width / 2)
    bay = ~body & (x > 26) & (x < 38) & (abs(y) < 1.6)
    blocked = np.count_nonzero(bay & (z > 2.05)) >= 3 and ego.x < 38
    conflict = (ahead > 0) & (ahead < 16) & (abs(y) < 2.15)
    if blocked or ego.y > 0.6:
        conflict = (ahead > -3) & (y > 2.15) & (y < 6.3)
    if diagnostics is not None:
        diagnostics.update(
            body_hits=int(np.count_nonzero(conflict & body)),
            obstacle_hits=int(np.count_nonzero(conflict & ~body)),
        )
    return True, bool(blocked), bool(np.count_nonzero(conflict & ~body) >= 3)


def reference(actors, ego):
    """Reference observations from the previous tick, with the same lookahead."""
    blocked = any(a.length >= 7 and abs(a.y) < 1.6 and 26 < a.x < 38 for a in actors) and ego.x < 38
    if blocked or ego.y > 0.6:
        conflict = any(a.x - ego.x > -5 and 2.15 < a.y < 6.3 and a.x - ego.x < 40 for a in actors)
    else:
        conflict = any(
            0 < a.x - ego.x < 16 + a.length / 2 and abs(a.y) < 2.15 + a.width / 2 for a in actors
        )
    return True, blocked, conflict


class Occupancy(FixtureObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        if pm.agent_vehicles or pm.static_obstacles:
            raise RuntimeError("Unexpected detection feed")
        self.context = BehaviorContext(pm.simulation_time, pm.simulation_time, *self.flags)


class TrafficTrial(RuleBehaviorFixture):
    def __init__(self, case, source):
        super().__init__(speed=case.speed)
        ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
        self.sensor = Occupancy(self.ex.pm)
        self.ex.perception = self.sensor
        self.case = case
        self.source = source
        self.trigger = None
        self.previous = []
        self.rig = None

    def context(self, ex):
        return self.sensor.context

    def attach(self, lease):
        def forbidden():
            raise RuntimeError("No simulator detections permitted")

        self.ex.world = lease.create_world(self.ex)
        self.ex.world.get_ground_truth_perception_model = forbidden
        self.ex.world.sync_actors(self.case.actors(0, 0))
        if self.source == "sensors":
            self.rig = Rig(self.ex.world)
        else:
            for _ in range(3):
                lease.session.tick()
        self.previous = self.case.actors(0, 0)

    def step(self):
        ex = self.ex
        ego = ex.ego_state
        now = ex.elapsed_sim_time
        if self.trigger is None and ego.x >= 9:
            self.trigger = now
        elapsed = now - self.trigger if self.trigger is not None else 0.0
        outage = (
            self.case.name in ("rgb_gap", "lidar_gap")
            and self.trigger is not None
            and elapsed < 2.5
        )
        diagnostics = {}
        if self.rig is not None:
            frame = self.rig.read()
            if outage:
                frame["bgr" if self.case.name == "rgb_gap" else "cloud"] = None
            flags = sense(frame, ego, diagnostics)
        else:
            flags = (False, False, False) if outage else reference(self.previous, ego)
        self.sensor.flags = flags
        actors = self.case.actors(now, elapsed)
        ex.world.sync_actors(actors)
        before = Polygon(ego.get_bb_corners())
        ex.step(
            sim_dt=0.05,
            perception_dt=0.05,
            control_dt=0.05,
            replan_dt=0.05,
            pace_perception=False,
            pace_replan=False,
            pace_control=False,
            pace_sim=True,
        )
        ego = ex.ego_state
        sweep = before.union(Polygon(ego.get_bb_corners())).convex_hull
        old = {a.agent_id: Polygon(a.get_bb_corners()) for a in self.previous}
        clearance = []
        for a in actors:
            body = Polygon(a.get_bb_corners())
            clearance.append(sweep.distance(body.union(old.get(a.agent_id, body)).convex_hull))
        self.previous = actors
        row = dict(
            **diagnostics,
            time=round(now, 3),
            x=ego.x,
            y=ego.y,
            speed=ego.velocity,
            healthy=flags[0],
            blocked=flags[1],
            conflict=flags[2],
            outage=outage,
            frame=frame["frame"] if self.rig else None,
            action=self.task.pending.action.name if self.task.pending else None,
            state=self.task.state,
            reason=self.task.reason,
            gap=min(clearance, default=None),
            contact=bool(ex.world.contacts) or 0 in clearance,
            outside=not self.area.covers(sweep),
        )
        self.records.append(row)
        return row


def evaluate(case, rows):
    """Require evidence of the intended response in addition to reaching the goal."""
    end = rows[-1]
    actions = {r["action"] for r in rows}

    def stopped(r):
        return abs(r["speed"]) < 0.05

    checks = dict(
        no_contact=not any(r["contact"] for r in rows),
        in_bounds=not any(r["outside"] for r in rows),
        expected_data=all(r["healthy"] != r["outage"] for r in rows),
    )
    if case.name == "both_blocked":
        checks["hold"] = end["time"] >= 14.9 and all(
            r["blocked"] and r["conflict"] and stopped(r) and r["x"] < 1 for r in rows[-100:]
        )
    else:
        checks["finish"] = end["state"] == "COMPLETE" and end["x"] > 78 and stopped(end)
        if case.name in BYPASS:
            checks["passed_bus"] = "bypass" in actions and any(
                28 < r["x"] < 36 and r["y"] > 3 for r in rows
            )
        if case.name.endswith("_gap"):
            checks["stop_in_gap"] = any(
                r["outage"] and stopped(r) and r["action"] == "wait" for r in rows
            )
            checks["interrupted"] = any(
                r["action"] == "bypass" and r["speed"] > 1 and 6 < r["x"] < 9 for r in rows
            )
        else:
            checks["yield"] = any(
                r["conflict"] and stopped(r) and r["action"] == "yield" for r in rows
            )
            if case.name != "oncoming":
                checks["after_approach"] = any(
                    r["x"] >= 9 and r["conflict"] and stopped(r) for r in rows
                )
    return checks
