"""Controlled two-lane behavior fixture using AVLite planning and vehicle dynamics.

Observations are synthetic and instantaneous. This is an integration check,
not a sensor benchmark or evidence of performance in unrestricted traffic.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
from avlite.c10_perception.c11_perception_model import (
    AgentState,
    AgentType,
    EgoState,
    PerceptionModel,
)
from avlite.c10_perception.c12_perception_strategy import PerceptionStrategy
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c20_planning.c26_local_path_planners import ReferencePathPlanner
from avlite.c40_execution.c49_settings import ExecutionSettings, ExecutionSettingsSchema
from shapely.geometry import Polygon, box

from ..execution.behavior_skills import BehaviorRoutePlanner, RouteBehaviorSkills
from ..execution.behavior_task import RuleBehaviorTask
from ..execution.runtime import BehaviorStanleyController, PlanningBasicSim, PlanningSyncExecuter
from ..planning.behavior_policy import BehaviorAction, BehaviorContext


def route_plan(points, speed=2.0) -> GlobalPlan:
    """Build a non-looping surveyed route with a terminal stopping envelope."""
    points = np.asarray(points, dtype=float)
    remaining = np.r_[np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)[::-1])[::-1], 0]
    velocity = np.minimum(speed, np.sqrt(2 * remaining)).tolist()
    with tempfile.TemporaryDirectory(prefix="avlite-rule-route-") as directory:
        path = Path(directory) / "route.json"
        path.write_text(
            json.dumps(
                dict(
                    ReferenceLine=points.tolist(),
                    ReferenceSpeed=velocity,
                    LeftBound=[2.0] * len(points),
                    RightBound=[-2.0] * len(points),
                )
            )
        )
        route = GlobalPlan.from_file(path)
    route.race_mode = False
    return route


class FixtureObservations(PerceptionStrategy, abstract=True):
    """Publish only this tick's visible actors and behavior conditions."""

    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        pm.behavior_observed_at = float(pm.simulation_time)
        pm.behavior_blocked = any(
            a.x > pm.ego_vehicle.x and abs(a.y) < 1 and abs(a.velocity) < 0.1
            for a in pm.agent_vehicles
        )
        pm.behavior_yield = any(
            a.agent_type == AgentType.PEDESTRIAN and a.x > pm.ego_vehicle.x - 1 and -2 < a.y < 6.4
            for a in pm.agent_vehicles
        )


class RuleBehaviorFixture:
    """Wait for opposing traffic, bypass a bus, yield, resume, finish route."""

    def __init__(self, *, speed=2.0, lane_width=4.2):
        if not 0 < speed <= 5 or not 4 <= lane_width <= 5:
            raise ValueError("Expected speed in (0, 5] m/s and lane width in [4, 5] m")
        ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION", "DETECTION"]
        ExecutionSettings.c41_world_capabilities = None
        self.area = box(-5, -2.2, 86, lane_width + 2.2)
        x = np.linspace(0, 70, 281)
        # Smooth lateral transitions, with enough clearance for the entire car.
        up = np.clip((x - 4) / 16, 0, 1)
        down = np.clip((x - 44) / 18, 0, 1)

        def smooth(t):
            return t * t * (3 - 2 * t)

        y = lane_width * (smooth(up) - smooth(down))
        routes = {
            BehaviorAction.FOLLOW: route_plan(
                np.c_[np.linspace(0, 80, 321), np.zeros(321)], speed=speed
            ),
            BehaviorAction.BYPASS: route_plan(np.c_[x, y], speed=speed),
        }
        self.pedestrian_active = False
        self.crossing_started = None
        self.ex = None
        self.records = []
        ego = EgoState(x=0, y=0, theta=0)
        pm = PerceptionModel(ego_vehicle=ego)
        controller = BehaviorStanleyController()
        world = PlanningBasicSim(
            ego,
            pm=pm,
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        self.bus = AgentState(x=32, y=0, theta=0, length=8, width=2.2)
        self.opposing = AgentState(x=40, y=4.2, theta=math.pi, velocity=4)
        self.pedestrian = AgentState(
            x=32,
            y=6.3,
            theta=-math.pi / 2,
            velocity=0.8,
            length=0.5,
            width=0.5,
            agent_type=AgentType.PEDESTRIAN,
        )
        self.skills = RouteBehaviorSkills(routes, self.area, self.context, road_rules=False)
        self.task = RuleBehaviorTask(self.skills, action_timeout=150)
        self.ex = PlanningSyncExecuter(
            pm,
            perception=FixtureObservations(pm),
            world=world,
            global_planner=BehaviorRoutePlanner(None),
            local_planner=ReferencePathPlanner(routes[BehaviorAction.FOLLOW], pm),
            controller=controller,
            tasks=[self.task],
        )

    @staticmethod
    def context(ex) -> BehaviorContext:
        pm = ex.pm
        return BehaviorContext(
            float(ex.elapsed_sim_time),
            getattr(pm, "behavior_observed_at", -1.0),
            True,
            getattr(pm, "behavior_blocked", False),
            getattr(pm, "behavior_yield", False),
        )

    def tick(self, *, perceive=True) -> dict:
        ex = self.ex
        now = float(ex.elapsed_sim_time)
        actors = [self.bus]
        self.opposing.x = 40 - 4 * now
        if self.opposing.x > -10:
            actors.append(self.opposing)
        # Trigger a crossing from the actual executed pose, not a chosen action.
        if self.crossing_started is None and ex.ego_state.x > 23:
            self.crossing_started = now
        if self.crossing_started is not None:
            self.pedestrian.y = 6.3 - 0.8 * (now - self.crossing_started)
            self.pedestrian_active = self.pedestrian.y > -2
            if self.pedestrian_active:
                actors.append(self.pedestrian)
        ex.world.pm.agent_vehicles = actors
        before = Polygon(ex.ego_state.get_bb_corners())
        ex.step(
            sim_dt=0.05,
            perception_dt=0.05,
            control_dt=0.05,
            replan_dt=0.05,
            pace_perception=False,
            pace_replan=False,
            pace_control=False,
            call_perceive=perceive,
        )
        ego = ex.ego_state
        swept = before.union(Polygon(ego.get_bb_corners())).convex_hull
        row = dict(
            time=ex.elapsed_sim_time,
            x=ego.x,
            y=ego.y,
            speed=ego.velocity,
            state=self.task.state,
            reason=self.task.reason,
            action=self.task.pending.action.name if self.task.pending else None,
            collision=any(swept.intersects(Polygon(a.get_bb_corners())) for a in actors),
            outside=not self.area.covers(swept),
            crossing=self.pedestrian_active,
        )
        self.records.append(row)
        return row

    def run(self, limit=3000) -> dict:
        try:
            for _ in range(limit):
                row = self.tick()
                if self.task.state in {"BLOCKED", "COMPLETE", "CANCELLED"} or row["collision"]:
                    break
            actions = [r["action"] for r in self.task.history if r["state"] == "RUNNING"]
            expected = ["wait", "bypass", "yield", "bypass", "follow"]
            return dict(
                passed=self.task.state == "COMPLETE"
                and actions == expected
                and not any(r["collision"] or r["outside"] for r in self.records),
                state=self.task.state,
                reason=self.task.reason,
                actions=actions,
                collisions=sum(r["collision"] for r in self.records),
                boundary_violations=sum(r["outside"] for r in self.records),
                simulation_seconds=self.ex.elapsed_sim_time,
                history=self.task.history,
                telemetry=self.records,
            )
        finally:
            self.ex.stop()
