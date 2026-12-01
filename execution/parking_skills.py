"""Observed bay inspection and physical parking skills for adaptive missions.

The vehicle must already be stopped in the surveyed parking approach area.
Travel between distant parking areas is deliberately not represented as parking.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from shapely.geometry import Polygon

from ..parking.planner import ParkingPlanner, angle_error
from ..settings import PluginSettings
from .adaptive_mission import MissionSkills, SkillReport, SkillRequest
from .mission_runtime import hold_motion, release_motion
from .parking_task import ParkingTask

if TYPE_CHECKING:
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy
    from avlite.c50_common.c52_world_sensor_datatypes import SensorFrame


class ParkingMissionSkills(MissionSkills):
    def __init__(self) -> None:
        self.parking = ParkingTask()
        self._planner = None
        self._failed = False

    @staticmethod
    def _poses(ex):
        poses = (ex.pm.ego_vehicle, ex.world.get_ego_state())
        if any(not all(math.isfinite(v) for v in (p.x, p.y, p.theta, p.velocity)) for p in poses):
            raise ValueError("Invalid parking localization")
        return poses

    def start(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        action = request.action
        if any(abs(p.velocity) > 0.02 for p in self._poses(ex)):
            raise ValueError("Stop before selecting a parking skill")
        scene = self.parking.parking_spaces()
        if scene.get("demo") or PluginSettings.parking_active_observation:
            raise ValueError("Use surveyed geometry and fully observed parking paths")
        space = scene["spaces"][action.target]
        if action.strategy not in space["types"]:
            raise ValueError("Unsupported parking strategy for this bay")
        expected = (
            {"success", "failure"} if action.kind == "execute" else {"free", "occupied", "unknown"}
        )
        if set(action.outcomes) != expected or (
            action.kind == "execute" and action.success != "success"
        ):
            raise ValueError("Parking adapter outcome vocabulary does not match model")
        if PluginSettings.parking_lidar_occupancy and self.parking.sensor_view is None:
            self.parking.configure_mission_lidar(scene)
        self._failed, self._planner = False, None
        hold_motion(ex, self, "parking_skill_initialization")
        if action.kind == "inspect":
            return
        # Occupancy is supplied by the configured perception source. A missing
        # observation cannot authorize entry into a bay.
        if self.parking.space_statuses(ex, action.strategy).get(action.target) != "free":
            self._failed = True
            return
        try:
            self.parking.start_parking(ex, action.strategy, action.target, require_feasible=True)
        except ValueError:
            self._failed = True
            return
        self._planner = ex.local_planner
        release_motion(ex, self)

    def observe_sensors(self, ex: ExecutionStrategy, sensors: SensorFrame) -> None:
        self.parking.observe_sensors(ex, sensors)

    def before_step(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        if self._planner is None:
            return
        if ex.local_planner is not self._planner:
            raise ValueError("Parking skill lost planner ownership")
        self.parking.execute(ex)
        view = self.parking.sensor_view
        if view is not None and view.reason(float(ex.elapsed_sim_time)) != "observed":
            hold_motion(ex, self, "parking_observation_unavailable")
        elif self._planner.state not in {"PARKING_BLOCKED", "PARKING_CANCELLED", "PARKED"}:
            release_motion(ex, self)

    def poll(self, ex: ExecutionStrategy, request: SkillRequest) -> SkillReport | None:
        action = request.action
        if action.kind == "inspect":
            if ex.elapsed_sim_time + 1e-8 < request.deadline:
                return None
            status = self.parking.space_statuses(ex, action.strategy).get(action.target, "unknown")
            status = status if status in {"free", "occupied"} else "unknown"
            return SkillReport(request.request_id, status)
        if self._failed:
            return SkillReport(request.request_id, "failure")
        planner = ex.local_planner
        if planner is not self._planner or not isinstance(planner, ParkingPlanner):
            raise ValueError("Parking skill lost planner ownership")
        if planner.state not in {"PARKED", "PARKING_BLOCKED", "PARKING_CANCELLED"}:
            return None
        hold_motion(ex, self, "parking_skill_finished")
        poses = self._poses(ex)
        if any(abs(p.velocity) > 0.02 for p in poses):
            return None
        if planner.state != "PARKED":
            return SkillReport(request.request_id, "failure")
        goal = planner.request.goal
        if any(
            math.hypot(p.x - goal[0], p.y - goal[1]) > 0.2
            or abs(angle_error(p.theta - goal[2])) > math.radians(5)
            or not planner.request.bay.covers(Polygon(p.get_bb_corners()))
            for p in poses
        ):
            raise ValueError("Parking completion postcondition failed")
        return SkillReport(request.request_id, "success")

    def cancel(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        if self._planner is not None and self._planner.state != "PARKED":
            self._planner.cancel()
            ex.invalidate_planning()
        release_motion(ex, self)
        self._planner = None
