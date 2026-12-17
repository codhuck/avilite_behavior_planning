"""AVLite route and parking adapters for the stopped-handover rule baseline."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np
from avlite.c20_planning.c22_global_planning_strategy import GlobalPlannerStrategy
from avlite.c20_planning.c29_settings import PlanningSettings
from avlite.c50_common.c55_collision_checking import (
    check_collision_2d,
    precompute_obstacle_polygons_2d,
)
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from ..parking.planner import ParkingPlanner
from ..planning.behavior_policy import ActionAssessment, BehaviorAction, BehaviorContext
from ..planning.hdmap_behavior import HDMapRuleVelocityPlanner
from ..planning.moving_handover import body_polygon
from ..planning.route_admission import check_route_admission
from ..planning.route_clearance import route_conflict
from ..planning.route_deadline import LaunchDecision, schedule_launch
from ..planning.route_gap import SustainedGap
from ..planning.route_rejoin import rejoin_candidates
from ..planning.route_stopping import cancellation_speed_limit, stopping_conflict
from .adaptive_mission import SkillReport, SkillRequest
from .behavior_task import BehaviorSkills, RuleBehaviorTask
from .mission_runtime import hold_motion, release_motion
from .parking_task import ParkingTask
from .runtime import BehaviorStanleyController
from .switch_task import PlannerSwitchTask, SelectPlanningStack, stack_boundary

if TYPE_CHECKING:
    from avlite.c10_perception.c11_perception_model import PerceptionModel
    from avlite.c20_planning.c21_planning_model import GlobalPlan, LocalPlan
    from avlite.c40_execution.c42_execution_strategy import ExecutionStrategy
    from avlite.c50_common.c52_world_sensor_datatypes import SensorFrame


class BehaviorRoutePlanner(GlobalPlannerStrategy):
    """Route supplied by a configured skill; no implicit route-file loading."""

    def plan(
        self, perception_model: PerceptionModel | None = None, sensors: SensorFrame | None = None
    ) -> GlobalPlan:
        if self.global_plan is None:
            raise ValueError("Configure a behavior route first")
        return self.global_plan


class BehaviorRouteVelocityPlanner(HDMapRuleVelocityPlanner):
    """Keep a response-margin stop envelope at an open skill route's endpoint."""

    def __init__(self, global_plan, env, setting=PlanningSettings):
        super().__init__(global_plan, env, setting)
        self._ego_clearance = setting.c20_ego_inflation_margin
        self._actor_clearance = setting.c20_obstacle_inflation_margin

    def profile_trajectory(
        self, trajectory, *, collision_idx=None, agent_vel=None, ref_velocity=None
    ):
        # Use this skill's copied settings. The core velocity stage reads global
        # margins, which can silently disagree with the action feasibility check.
        if collision_idx is None:
            duration = trajectory.path_s[-1] / max(0.5, float(np.mean(trajectory.velocity)))
            obstacles = precompute_obstacle_polygons_2d(
                self.pm,
                total_time=duration,
                min_velocity_threshold=0.5,
                obstacle_inflation_margin=self._actor_clearance,
            )
            hit, collision_idx, agent_vel, _ = check_collision_2d(
                self.pm,
                trajectory,
                obstacle_polygons=obstacles,
                ego_inflation_margin=self._ego_clearance,
            )
            if not hit:
                return
        super().profile_trajectory(
            trajectory, collision_idx=collision_idx, agent_vel=agent_vel, ref_velocity=ref_velocity
        )

    def plan_velocity(self, plan: LocalPlan) -> LocalPlan:
        plan = super().plan_velocity(plan)
        trajectory = plan.as_trajectory()
        if trajectory is not None and len(trajectory.path) > 0:
            remaining = np.maximum(
                0.0, trajectory.path_s[-1] - np.asarray(trajectory.path_s) - 0.15
            )
            cap = np.sqrt(0.8**2 + 2 * remaining) - 0.8
            trajectory.velocity = np.minimum(trajectory.velocity, cap)
            plan.velocity = list(trajectory.velocity)
        return plan


class BehaviorTimedVelocityPlanner(BehaviorRouteVelocityPlanner):
    """Use the route adapter's time-indexed occupancy rather than static tracks."""

    def profile_trajectory(
        self, trajectory, *, collision_idx=None, agent_vel=None, ref_velocity=None
    ):
        if collision_idx is None:
            reason, collision_idx, agent_vel = route_conflict(
                trajectory.path,
                self.pm.ego_vehicle,
                [*self.pm.agent_vehicles, *self.pm.static_obstacles],
                max(0.5, float(np.max(trajectory.velocity))),
                self._ego_clearance + self._actor_clearance,
            )
            if reason == "clear":
                return
        # Bypass the static-box wrapper, retaining the ordinary braking profile.
        HDMapRuleVelocityPlanner.profile_trajectory(
            self,
            trajectory,
            collision_idx=collision_idx,
            agent_vel=agent_vel,
            ref_velocity=ref_velocity,
        )


class RouteBehaviorSkills(BehaviorSkills):
    """Follow/bypass surveyed routes or enter a configured parking bay.

    Routes and the permitted drivable polygon are supplied by the application.
    The context producer must publish current yield/obstacle observations.
    Constant-velocity occupancy checks are conservative proposals, not a proof
    against arbitrary actor motion or permission to enter an opposing lane.
    """

    def __init__(
        self,
        routes: Mapping[BehaviorAction | str, GlobalPlan],
        drivable: Polygon,
        context_source: Callable[[ExecutionStrategy], BehaviorContext],
        *,
        road_rules: bool = True,
        parking_type: str | None = None,
        parking_space: str | None = None,
        clearance: float = 0.5,
        bypass_continuation_s: float | None = None,
        allow_rejoin: bool = False,
        timed_clearance: bool = False,
        cancellation_clearance: bool = False,
        smooth_cancellation: bool = False,
        admission_guard: bool = False,
        sustained_gap: bool = False,
        mission_deadline: float | None = None,
        approach_route: GlobalPlan | None = None,
        refuge: Polygon | None = None,
    ) -> None:
        if not callable(context_source):
            raise TypeError("Expected an observation context producer")
        if allow_rejoin and not timed_clearance:
            raise ValueError("Route recovery requires timed_clearance")
        if cancellation_clearance and not timed_clearance:
            raise ValueError("Cancellation clearance requires timed_clearance")
        if smooth_cancellation and not cancellation_clearance:
            raise ValueError("Smooth cancellation requires cancellation_clearance")
        if sustained_gap and not (admission_guard and smooth_cancellation):
            raise ValueError("Sustained gap requires admission_guard and smooth_cancellation")
        if admission_guard and (not cancellation_clearance or not allow_rejoin):
            raise ValueError("Admission requires cancellation_clearance and allow_rejoin")
        if admission_guard and (
            refuge is None or refuge.is_empty or not refuge.is_valid or not drivable.covers(refuge)
        ):
            raise ValueError("Admission requires a valid refuge inside the permitted area")
        if drivable.is_empty or not drivable.is_valid:
            raise ValueError("A valid permitted driving area is required")
        if not math.isfinite(clearance) or clearance < 0.25:
            raise ValueError("Route clearance must be finite and at least 0.25 m")
        self.clearance = clearance
        self.routes = {BehaviorAction(k): copy.deepcopy(v) for k, v in routes.items()}
        if not self.routes or set(self.routes) - {BehaviorAction.FOLLOW, BehaviorAction.BYPASS}:
            raise ValueError("Expected follow/bypass routes")
        if admission_guard and BehaviorAction.FOLLOW not in self.routes:
            raise ValueError("Admission requires a reference FOLLOW route")
        self.lines = {}
        for action, route in self.routes.items():
            points = np.asarray(route.path, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
                raise ValueError("A route needs Nx2 points")
            velocity = np.asarray(route.velocity, dtype=float)
            if (
                not np.isfinite(points).all()
                or len(velocity) != len(points)
                or not np.isfinite(velocity).all()
                or np.min(velocity) < 0
                or np.max(velocity) <= 0
                or np.max(velocity) > 5
            ):
                raise ValueError("Baseline routes require finite forward speeds in (0, 5] m/s")
            line = LineString(points)
            if not line.is_simple or line.length <= 0:
                raise ValueError("Expected a non-self-intersecting route")
            self.lines[action] = line
        self.bypass_continuation_s = bypass_continuation_s
        if bypass_continuation_s is not None:
            if not {BehaviorAction.FOLLOW, BehaviorAction.BYPASS} <= self.lines.keys():
                raise ValueError("Continuation requires both follow and bypass routes")
            bypass, follow = (self.lines[a] for a in (BehaviorAction.BYPASS, BehaviorAction.FOLLOW))
            s = bypass_continuation_s
            if not math.isfinite(s) or not 0 < s < bypass.length - 2:
                raise ValueError("Continuation must precede the terminal stopping section")
            point = bypass.interpolate(s)
            suffix = substring(bypass, s, bypass.length)
            tail = substring(follow, follow.project(point), follow.length)
            if (
                not isinstance(tail, LineString)
                or suffix.hausdorff_distance(tail) > 0.05
                or Point(bypass.coords[-1]).distance(Point(follow.coords[-1])) > 0.05
            ):
                raise ValueError("Bypass continuation must share the configured follow suffix")
            # Reject a zero-speed maneuver endpoint hidden inside a continuous path.
            path_s = np.r_[
                0,
                np.cumsum(
                    np.linalg.norm(np.diff(self.routes[BehaviorAction.BYPASS].path, axis=0), axis=1)
                ),
            ]
            velocity = np.asarray(self.routes[BehaviorAction.BYPASS].velocity)
            if np.any(velocity[np.abs(path_s - s) < 1.0] <= 0):
                raise ValueError("Continuation contains an internal stop")
        self.drivable, self.context_source = drivable, context_source
        self.road_rules = road_rules
        self.parking_type, self.parking_space = parking_type, parking_space
        self.parking = ParkingTask()
        self.active = self.request_id = self.planner = self.controller = None
        self._world = self._global = None
        self.allow_rejoin = allow_rejoin
        self.timed_clearance = timed_clearance
        self.cancellation_clearance = cancellation_clearance
        self.smooth_cancellation = smooth_cancellation
        self.admission_guard, self.refuge = admission_guard, refuge
        if mission_deadline is not None and (
            not sustained_gap or not math.isfinite(mission_deadline) or mission_deadline <= 0
        ):
            raise ValueError("A positive mission deadline requires sustained_gap")
        if approach_route is not None:
            prefix = LineString(approach_route.path)
            if (
                not sustained_gap
                or bypass_continuation_s is None
                or not (
                    prefix.is_simple
                    and prefix.is_valid
                    and Point(prefix.coords[0]).distance(
                        Point(self.lines[BehaviorAction.FOLLOW].coords[0])
                    )
                    < 0.01
                    and len(approach_route.velocity) == len(approach_route.path)
                    and 0 < prefix.length < bypass_continuation_s
                    and all(
                        prefix.hausdorff_distance(substring(self.lines[a], 0, prefix.length)) < 0.01
                        for a in (BehaviorAction.BYPASS, BehaviorAction.FOLLOW)
                    )
                    and np.all(np.isfinite(approach_route.velocity))
                    and min(approach_route.velocity) >= 0
                    and 0
                    < max(approach_route.velocity)
                    <= min(max(r.velocity) for r in self.routes.values())
                    and approach_route.velocity[-1] == 0
                )
            ):
                raise ValueError(
                    "Approach requires a shared, stopped route prefix and sustained gap"
                )
        self.approach_route = approach_route
        self._approaching = False
        self._staged = False
        self.mission_deadline = mission_deadline
        self.launch_history: list[LaunchDecision] = []
        self.gap = SustainedGap() if sustained_gap else None
        self.last_gap = None
        self.gap_starts = 0
        self._gap_departure = False
        self.last_admission = None
        self.admission_checks = self.admission_denials = 0
        self._prepared_routes = {}
        self._rejoin_plan = None
        self._active_route = self._active_line = None
        self._active_rejoin = False

    def context(self, executer: ExecutionStrategy) -> BehaviorContext:
        return self.context_source(executer)

    def continue_follow(self, ex, request):
        self._check_owner(ex)
        s = self.bypass_continuation_s
        if self.active != BehaviorAction.BYPASS or s is None:
            return False
        if request.request_id != self.request_id:
            raise ValueError("Wrong continuation request")
        context = self.context(ex)
        if not context.fresh() or context.yield_required or context.parking_requested:
            return False
        if getattr(ex, "motion_holds", {}):
            return False
        follow, bypass = self.lines[BehaviorAction.FOLLOW], self.lines[BehaviorAction.BYPASS]
        for pose in (ex.pm.ego_vehicle, ex.world.get_ego_state()):
            if not np.isfinite([pose.x, pose.y, pose.theta, pose.velocity]).all():
                return False
            point = Point(pose.x, pose.y)
            if bypass.project(point) < s or follow.distance(point) > 0.25:
                return False
            progress = follow.project(point)
            a, b = (
                follow.interpolate(max(0, progress - 0.1)),
                follow.interpolate(min(follow.length, progress + 0.1)),
            )
            yaw = math.atan2(b.y - a.y, b.x - a.x)
            if abs(math.atan2(math.sin(pose.theta - yaw), math.cos(pose.theta - yaw))) > 0.1:
                return False
        # No release, invalidate, installation or controller reset: the suffix
        # is already being executed. Normal feasibility/yield checks still run.
        self.active = BehaviorAction.FOLLOW
        return True

    def _prepared_route(self, ex, action):
        route = self.routes[action]
        if not self.smooth_cancellation:
            return route
        ego = ex.pm.ego_vehicle
        key = (id(route), ego.length, ego.width)
        cached = self._prepared_routes.get(action)
        if cached is None or cached[0] != key:
            speed = cancellation_speed_limit(
                route.path, ego, float(np.max(route.velocity)), self.clearance, self.drivable
            )
            prepared = copy.deepcopy(route) if speed is not None else None
            if prepared is not None:
                prepared.velocity = np.minimum(prepared.velocity, speed).tolist()
                prepared.trajectory.velocity = np.asarray(prepared.velocity)
            self._prepared_routes[action] = (key, prepared)
        return self._prepared_routes[action][1]

    def _supports_gap_speed(self, route, speed):
        # A local speed cap on the exposed section invalidates the time budget.
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route.path, axis=0), axis=1))]
        return np.all(np.asarray(route.velocity)[arc <= self.bypass_continuation_s] >= 0.7 * speed)

    def _route_check(self, ex, action, *, proposal=None, rejoin=False, context=None):
        if proposal is not None:
            route, line = proposal, LineString(proposal.path)
        elif self.active == action and self._active_route is not None:
            route, line = self._active_route, self._active_line
            rejoin = self._active_rejoin
        else:
            line, route = self.lines[action], self._prepared_route(ex, action)
            if route is None:
                return "no_cancellable_speed"
        ego = ex.pm.ego_vehicle
        if not np.isfinite([ego.x, ego.y, ego.theta, ego.velocity]).all():
            return "invalid_localization"
        progress = line.project(Point(ego.x, ego.y))
        if line.distance(Point(ego.x, ego.y)) > 0.6:
            return "route_not_connected"
        speed = max(0.5, float(np.max(route.velocity)))
        samples = np.linspace(
            progress, line.length, max(2, math.ceil((line.length - progress) / 0.5) + 1)
        )
        if self.timed_clearance:
            if line.length - progress < 1e-6:
                return "clear"
            points = [line.interpolate(s).coords[0] for s in samples]
            reason = route_conflict(
                points,
                ego,
                [*ex.pm.agent_vehicles, *ex.pm.static_obstacles],
                speed,
                self.clearance,
                self.drivable,
            )[0]
            # Admission needs a tolerable cancellation. A stopped recovery is
            # instead an escape from an already exposed pose: refusing a clear
            # connector solely for a hypothetical second stop can trap the ego.
            # It still passes the full motion, permission and yielding checks.
            if reason == "clear" and self.cancellation_clearance and not rejoin:
                reason = stopping_conflict(
                    points,
                    ego,
                    [*ex.pm.agent_vehicles, *ex.pm.static_obstacles],
                    speed,
                    self.clearance,
                    self.drivable,
                )
            if (
                reason == "clear"
                and self.admission_guard
                and action == BehaviorAction.BYPASS
                and self.active != action
                and not rejoin
            ):
                result = check_route_admission(
                    points,
                    self.routes[BehaviorAction.FOLLOW],
                    ego,
                    [*ex.pm.agent_vehicles, *ex.pm.static_obstacles],
                    speed,
                    self.clearance,
                    self.drivable,
                    self.refuge,
                )
                self.last_admission = result
                self.admission_checks += 1
                self.admission_denials += int(result.reason != "clear")
                reason = result.reason
                if (
                    reason == "entry_without_wait_or_escape"
                    and self.gap is not None
                    and context is not None
                    and self.bypass_continuation_s is not None
                    and not ex.pm.static_obstacles
                    and RuleBehaviorTask.stopped(ex)
                    and self._supports_gap_speed(route, speed)
                ):
                    self.last_gap = self.gap.check(
                        points,
                        ego,
                        ex.pm.agent_vehicles,
                        speed,
                        self.clearance,
                        self.drivable,
                        self.refuge,
                        context,
                        check_passed_sections=self.approach_route is not None,
                    )
                    if self.last_gap.reason == "clear":
                        reason = "forward_gap_clear"
                        if self.mission_deadline is not None:
                            choice = schedule_launch(
                                stamp=context.stamp,
                                deadline=self.mission_deadline,
                                distance=line.length - progress,
                                speed=speed,
                                gap_margin=self.last_gap.margin_seconds,
                                stable_seconds=self.last_gap.observed_seconds,
                                recovering=self.gap_starts > 0,
                            )
                            if (
                                not self.launch_history
                                or self.launch_history[-1].reason != choice.reason
                            ):
                                self.launch_history.append(choice)
                            if not choice.launch:
                                reason = choice.reason
            return reason
        shapes = []
        for s in samples:
            point = line.interpolate(s)
            before = line.interpolate(max(0, s - 0.1))
            after = line.interpolate(min(line.length, s + 0.1))
            yaw = math.atan2(after.y - before.y, after.x - before.x)
            shapes.append(body_polygon(point.x, point.y, yaw, ego.length, ego.width))
        shapes[0] = shapes[0].union(Polygon(ego.get_bb_corners())).convex_hull
        for i, (a, b) in enumerate(zip(shapes, shapes[1:])):
            sweep = a.union(b).convex_hull.buffer(self.clearance)
            if not self.drivable.covers(sweep):
                return "route_outside_permitted_area"
            t0, t1 = (samples[i] - progress) / speed, (samples[i + 1] - progress) / speed
            if rejoin:
                # Sweep observed actors over a traversal-time interval, allowing
                # startup and slower progress. This is a bounded CV prediction,
                # not a guarantee against unobserved acceleration or deadlock.
                t1 = 1.5 + t1 / 0.7
            for actor in (*ex.pm.agent_vehicles, *ex.pm.static_obstacles):
                if not np.isfinite([actor.x, actor.y, actor.theta, actor.velocity]).all():
                    return "invalid_actor"
                body = Polygon(actor.get_bb_corners())
                vx, vy = (
                    actor.velocity * math.cos(actor.theta),
                    actor.velocity * math.sin(actor.theta),
                )
                occupied = translate(body, vx * t0, vy * t0).union(
                    translate(body, vx * t1, vy * t1)
                )
                if sweep.intersects(occupied.convex_hull):
                    return "predicted_route_conflict"
        return "clear"

    def assess(
        self, ex: ExecutionStrategy, action: BehaviorAction, context: BehaviorContext
    ) -> ActionAssessment:
        action = BehaviorAction(action)
        if action == BehaviorAction.BYPASS and self.gap is not None:
            departure = None
            if self._gap_departure and self.active == action and self.approach_route is not None:
                departure = (ex.pm.ego_vehicle, self._active_route.path, self.clearance)
            self.gap.observe(
                context,
                ex.pm.agent_vehicles if not ex.pm.static_obstacles else [],
                departure=departure,
            )
            # A stopped car can still abandon the launch before entering traffic.
            # Once exposed, avoid a blind stop solely because the forecast changed.
            if self._gap_departure and self.active == action:
                if not self.refuge.covers(Polygon(ex.pm.ego_vehicle.get_bb_corners())):
                    self._gap_departure = False
                elif not self.gap.confirmed:
                    return ActionAssessment(True, False, "departure_tracks_changed")
        if action in {BehaviorAction.WAIT, BehaviorAction.YIELD}:
            return ActionAssessment(True, True, "braking_hold")
        if not context.fresh():
            return ActionAssessment(True, False, "observation_unavailable")
        if action == BehaviorAction.PARK:
            if not self.parking_type or not self.parking_space:
                return ActionAssessment(False, False, "parking_not_configured")
            status = self.parking.space_statuses(ex, self.parking_type).get(
                self.parking_space, "unknown"
            )
            # During parking the ego already occupies the bay; physical progress
            # and new obstacles are checked by the parking planner each tick.
            if self.active == action:
                status = (
                    "free"
                    if ex.local_planner.state != "PARKING_BLOCKED"
                    else ex.local_planner.reason
                )
            return ActionAssessment(True, status == "free", status)
        if action not in self.routes:
            return ActionAssessment(False, False, "route_not_configured")
        if (
            action == BehaviorAction.FOLLOW
            and self.approach_route is not None
            and (
                self._approaching
                or (
                    self.active != action
                    and not self._staged
                    and not self.gap_starts
                    and context.blocked
                    and not context.yield_required
                    and not context.parking_requested
                    and RuleBehaviorTask.stopped(ex)
                )
            )
        ):
            route = self.approach_route
            reason = self._route_check(ex, action, proposal=route, context=context)
            if (
                reason == "clear"
                and route_conflict(
                    route.path,
                    ex.pm.ego_vehicle,
                    [],
                    max(route.velocity),
                    self.clearance,
                    self.refuge,
                )[0]
                == "clear"
            ):
                return ActionAssessment(True, True, "approach_clear")
            return ActionAssessment(
                True, False, reason if reason != "clear" else "approach_outside_refuge"
            )
        reason = self._route_check(ex, action, context=context)
        if (
            action == BehaviorAction.FOLLOW
            and self.allow_rejoin
            and self.active != BehaviorAction.FOLLOW
            and reason == "route_not_connected"
            and RuleBehaviorTask.stopped(ex)
            and not context.yield_required
            and not context.parking_requested
        ):
            self._rejoin_plan = None
            perceived, physical = ex.pm.ego_vehicle, ex.world.get_ego_state()
            yaw_error = math.atan2(
                math.sin(perceived.theta - physical.theta),
                math.cos(perceived.theta - physical.theta),
            )
            if (
                math.hypot(perceived.x - physical.x, perceived.y - physical.y) > 0.1
                or abs(yaw_error) > 0.1
            ):
                return ActionAssessment(True, False, "rejoin_localization_disagreement")
            for proposal in rejoin_candidates(self.routes[action], perceived):
                if self._route_check(ex, action, proposal=proposal, rejoin=True) == "clear":
                    self._rejoin_plan = proposal
                    return ActionAssessment(True, True, "rejoin_clear")
            return ActionAssessment(True, False, "no_clear_rejoin")
        if (
            self.mission_deadline is not None
            and self.gap_starts
            and action == BehaviorAction.FOLLOW
            and self.active in {BehaviorAction.WAIT, BehaviorAction.YIELD, None}
            and not context.blocked
            and reason == "clear"
            and RuleBehaviorTask.stopped(ex)
            and self.refuge.covers(Polygon(ex.pm.ego_vehicle.get_bb_corners()))
        ):
            return ActionAssessment(True, True, "resume_follow")
        return ActionAssessment(True, reason in {"clear", "forward_gap_clear"}, reason)

    def _check_owner(self, ex):
        if self.active is not None and (
            ex.world is not self._world
            or ex.global_planner is not self._global
            or ex.local_planner is not self.planner
            or ex.controller is not self.controller
        ):
            raise ValueError("Behavior skill lost stack ownership")

    @staticmethod
    def _controller(ex, controller):
        ex.controller = controller
        if hasattr(ex.world, "ego_controller"):
            ex.world.ego_controller = controller
        elif hasattr(ex.world, "controller"):
            ex.world.controller = controller

    def start(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        if self.active is not None or not RuleBehaviorTask.stopped(ex):
            raise ValueError("Cancel the active skill and stop before starting")
        action = BehaviorAction(request.action.name)
        context = self.context(ex)
        assessment = self.assess(ex, action, context)
        if not assessment.allowed:
            raise ValueError(assessment.reason)
        if (request.action.goal == "approach") != (assessment.reason == "approach_clear"):
            raise ValueError("Approach changed before launch")
        with stack_boundary(ex):
            if action == BehaviorAction.PARK:
                self.parking.start_parking(
                    ex, self.parking_type, self.parking_space, require_feasible=True
                )
            elif action in self.routes:
                self._approaching = assessment.reason == "approach_clear"
                selected_route = (
                    self.approach_route
                    if self._approaching
                    else self._rejoin_plan
                    if assessment.reason == "rejoin_clear"
                    else self._prepared_route(ex, action)
                )
                setting = PlanningSettings.model_copy(deep=True)
                setting.c23_behavioral_strategy = (
                    "HDMapBehaviorTreePlanner" if self.road_rules else "CruiseBehavioralPlanner"
                )
                setting.c23_path_strategy = "ReferencePathPlanner"
                setting.c23_velocity_strategy = (
                    "BehaviorTimedVelocityPlanner"
                    if self.timed_clearance
                    else "BehaviorRouteVelocityPlanner"
                )
                setting.c20_ego_inflation_margin = self.clearance / 2
                setting.c20_obstacle_inflation_margin = self.clearance / 2
                original = ex.controller
                try:
                    self._controller(ex, BehaviorStanleyController())
                    PlannerSwitchTask().execute(
                        ex,
                        SelectPlanningStack(
                            selected_route,
                            ex.pm.map,
                            setting,
                            "BehaviorRoutePlanner",
                            "BehaviorPlanningPipeline",
                        ),
                    )
                except Exception:
                    self._controller(ex, original)
                    raise
                self._active_route = copy.deepcopy(selected_route)
                self._active_line = LineString(selected_route.path)
                self._active_rejoin = assessment.reason == "rejoin_clear"
            self._gap_departure = assessment.reason == "forward_gap_clear"
            self.gap_starts += int(self._gap_departure)
            self.active, self.request_id = action, request.request_id
            self.planner, self.controller, self._world = ex.local_planner, ex.controller, ex.world
            self._global = ex.global_planner

    def before_step(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        self._check_owner(ex)
        if self.active in self.routes:
            line = self._active_line
            ego = ex.pm.ego_vehicle
            end = self._active_route.path[-1]
            if (
                line.project(Point(ego.x, ego.y)) >= line.length - 0.5
                and math.hypot(ego.x - end[0], ego.y - end[1]) <= 0.5
            ):
                hold_motion(ex, self, "route_arrival")
        if self.active == BehaviorAction.PARK:
            self.parking.execute(ex)

    def observe_sensors(self, ex: ExecutionStrategy, sensors: SensorFrame | None) -> None:
        self.parking.observe_sensors(ex, sensors)

    def poll(self, ex: ExecutionStrategy, request: SkillRequest) -> SkillReport | None:
        self._check_owner(ex)
        if request.request_id != self.request_id:
            raise ValueError("Wrong active skill request")
        if self.active in self.routes:
            route, line = self._active_route, self._active_line
            poses = (ex.pm.ego_vehicle, ex.world.get_ego_state())
            complete = RuleBehaviorTask.stopped(ex) and all(
                math.hypot(p.x - route.path[-1][0], p.y - route.path[-1][1]) <= 0.8
                and line.project(Point(p.x, p.y)) >= line.length - 0.8
                for p in poses
            )
            if complete:
                if self._approaching:
                    self._staged = True
                return SkillReport(request.request_id, "success")
        if self.active == BehaviorAction.PARK and ex.local_planner.state == "PARKED":
            planner = ex.local_planner
            goal = planner.request.goal
            complete = RuleBehaviorTask.stopped(ex) and all(
                math.hypot(p.x - goal[0], p.y - goal[1]) <= 0.2
                and abs(math.atan2(math.sin(p.theta - goal[2]), math.cos(p.theta - goal[2])))
                <= math.radians(5)
                and planner.request.bay.covers(Polygon(p.get_bb_corners()))
                for p in (ex.pm.ego_vehicle, ex.world.get_ego_state())
            )
            return SkillReport(request.request_id, "success" if complete else "failure")
        return None

    def cancel(self, ex: ExecutionStrategy, request: SkillRequest) -> None:
        self._check_owner(ex)
        if request.request_id != self.request_id or not RuleBehaviorTask.stopped(ex):
            raise ValueError("Cancellation requires the active request at standstill")
        if isinstance(ex.local_planner, ParkingPlanner):
            self.parking.cancel_parking(ex)
        release_motion(ex, self)
        ex.invalidate_planning()
        self.active = self.request_id = None
        self._approaching = False
        self._gap_departure = False
        self._active_route = self._active_line = None
        self._active_rejoin = False
