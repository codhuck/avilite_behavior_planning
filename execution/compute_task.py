"""Opt-in AVLite task for computing a parking maneuver during its approach."""

import math
import time
from dataclasses import dataclass

import numpy as np
from avlite.c20_planning.c21_planning_model import LocalPlan
from avlite.c20_planning.c23_local_planning_strategy import LocalPlanningStrategy

from ..parking.planner import (
    ParkingController,
    ParkingPlanner,
    ParkingRequest,
    angle_error,
    footprint,
)
from ..parking.precomputed import validate_clear
from ..planning.computation import HandoverOption, RuntimeSample
from .compute_worker import ParkingComputeWorker
from .mission_runtime import MotionHoldTask, hold_motion, release_motion, supports_missions


@dataclass(frozen=True)
class ComputeParkingOption:
    option: HandoverOption
    entry_pose: tuple[float, float, float]
    request: ParkingRequest

    def __post_init__(self):
        if len(self.entry_pose) != 3 or not np.isfinite(self.entry_pose).all():
            raise ValueError("Finite future initiation pose required")


class ComputeApproachPlanner(LocalPlanningStrategy, abstract=True):
    """Straight surveyed approach with a bounded speed and exact terminal stop."""

    def __init__(self, route, pm):
        super().__init__(route, pm)
        self.poses = None
        self.speed = 0.0
        self._plan = LocalPlan()
        self.state = "IDLE"

    def set_entry(self, entry):
        ego = self.pm.ego_vehicle
        length = math.hypot(entry[0] - ego.x, entry[1] - ego.y)
        # configure/dispatch validate the straight corridor and heading.
        count = max(2, int(length / 0.04) + 1)
        self.poses = np.column_stack(
            (
                np.linspace(ego.x, entry[0], count),
                np.linspace(ego.y, entry[1], count),
                np.full(count, entry[2]),
            )
        )
        self.state = "APPROACH"

    def replan(self, perception_model=None, sensors=None):
        if perception_model is not None:
            self.pm = perception_model
        ego = self.pm.ego_vehicle
        poses = self.poses
        if poses is None:
            poses = np.array([[ego.x, ego.y, ego.theta], [ego.x + 0.01, ego.y, ego.theta]])
        distance = np.linalg.norm(poses[:, :2] - [ego.x, ego.y], axis=1)
        idx = int(np.argmin(distance))
        remaining = float(distance[-1])
        # Terminal standstill is reached within the validator's 12 cm tube.
        target = min(self.speed, remaining * 1.2, math.sqrt(2 * 1.5 * remaining))
        if remaining < 0.055:
            target = 0.0
        self.state = "ARRIVED" if remaining < 0.12 and abs(ego.velocity) <= 0.02 else "APPROACH"
        self._plan = LocalPlan(path=[tuple(p[:2]) for p in poses], velocity=[target] * len(poses))
        self._plan.parking_poses = poses
        self._plan.parking_progress = idx
        self._plan.parking_direction = 1
        return self._plan

    def get_local_plan(self):
        return self._plan


class ComputeParkingTask(MotionHoldTask):
    """Future-state search, bounded retry and validated stopped handover.

    Explicitly configure with surveyed candidate poses and fresh geometric
    observations. No CARLA ground-truth reads, sensor inference or worker starts
    occur during discovery. The default task is inactive.
    """

    def __init__(self):
        self.state = "IDLE"
        self.worker = None
        self.events = []
        self.generation = 0
        self._owner = None

    def configure(
        self,
        ex,
        options,
        scheduler,
        *,
        deadline,
        world_token,
        frame="map",
        policy="joint",
        sim_per_wall=1.0,
        worker=None,
        injected_delay=0.0,
        prefilter_goals=True,
        forecast_model=None,
    ):
        if self.state not in {"IDLE", "COMPLETE", "BLOCKED", "CANCELLED"}:
            raise RuntimeError("Cancel the active compute task first")
        if self._owner is not None:
            raise RuntimeError("Prepare/reset the previous task before reconfiguration")
        if not supports_missions(ex) or not isinstance(ex.controller, ParkingController):
            raise ValueError("Requires mission hooks and ParkingController")
        if not options or len({o.option.name for o in options}) != len(options):
            raise ValueError("Distinct future handovers are required")
        ego = ex.pm.ego_vehicle
        if not np.isfinite([ego.x, ego.y, ego.theta, ego.velocity]).all() or ego.velocity < 0:
            raise ValueError("Forward finite localization required")
        if (
            not world_token
            or not frame
            or not math.isfinite(deadline)
            or deadline <= ex.elapsed_sim_time
            or not 0 < sim_per_wall <= 10
            or not math.isfinite(injected_delay)
            or not 0 <= injected_delay <= 30
            or policy
            not in {
                "joint",
                "early",
                "stop",
                "slow",
                "compute_only",
                "diffusion",
                "classifier",
                "guided_diffusion",
                "adaptive_diffusion",
                "guided_classifier",
            }
        ):
            raise ValueError("Invalid compute mission configuration")
        if (
            not math.isfinite(ex.controller.rear_offset)
            or not 0 <= ex.controller.rear_offset < ego.length / 2
        ):
            raise ValueError("Invalid controller rear axle offset")
        self.origin = (ego.x, ego.y)
        self.yaw = ego.theta
        for option in options:
            dx, dy = np.asarray(option.entry_pose[:2]) - self.origin
            along = dx * math.cos(self.yaw) + dy * math.sin(self.yaw)
            lateral = -dx * math.sin(self.yaw) + dy * math.cos(self.yaw)
            if (
                abs(lateral) > 1e-6
                or abs(along - option.option.entry) > 1e-6
                or abs(angle_error(option.entry_pose[2] - self.yaw)) > 1e-6
            ):
                raise ValueError("Candidates must lie on the surveyed straight approach")
        self._owner, self._world = ex, ex.world
        self._prepared_reset = False
        self._original_planner, self._original_controller = ex.local_planner, ex.controller
        self.world_token, self.frame = world_token, frame
        self.options = {o.option.name: o for o in options}
        self.scheduler, self.policy = scheduler, policy
        self.deadline, self.sim_per_wall = deadline, sim_per_wall
        self.injected_delay = injected_delay
        self.prefilter_goals = prefilter_goals
        self.forecast_model = forecast_model
        from ..planning.execution_survival import ExecutionClock

        self._execution_clock = ExecutionClock()
        self._forecast_history = []
        self._next_forecast = 0.0
        self._handover_time = None
        self.worker = worker or ParkingComputeWorker()
        self.approach = ComputeApproachPlanner(ex.global_planner.global_plan, ex.pm)
        self.parking = ParkingPlanner(ex.global_planner.global_plan, ex.pm)
        self.parking.rear_offset = ex.controller.rear_offset
        self.decision = self.result = self.request_id = None
        self.excluded = set()
        self.obstacles, self.stamp = None, None
        self.events = []
        self.generation += 1
        self.state, self.reason = "APPROACH", "selecting"
        self._last_time = ex.elapsed_sim_time
        self._first_wall = time.perf_counter()
        self._first_sim = ex.elapsed_sim_time
        ex.local_planner = self.approach
        hold_motion(ex, self, "awaiting_observation")
        ex.invalidate_planning()

    def observe(self, obstacles, stamp, *, world_token, frame="map"):
        """Current observation, not an omniscient worker snapshot refresh."""
        if (
            world_token != self.world_token
            or frame != self.frame
            or not math.isfinite(stamp)
            or (self.stamp is not None and stamp < self.stamp)
        ):
            raise ValueError("Wrong frame/world or out-of-order observation")
        shapes = None if obstacles is None else tuple(obstacles)
        if shapes is not None and any(p.is_empty or not p.is_valid for p in shapes):
            raise ValueError("Invalid observed geometry")
        self.obstacles, self.stamp = shapes, stamp

    def _event(self, kind, **values):
        self.events.append(dict(event=kind, time=float(self._owner.elapsed_sim_time), **values))

    def _record(self, result):
        if result is not None:
            self.scheduler.runtime.add(
                RuntimeSample(
                    result.effort, result.wall_seconds, result.status in {"ready", "infeasible"}
                )
            )
            self._event(
                "worker_finished",
                status=result.status,
                reason=result.reason,
                wall_seconds=result.wall_seconds,
                option=result.option,
                effort=result.effort,
            )

    def cancel(self, reason="cancelled"):
        if self._owner is None:
            return
        self._record(self.worker.cancel(reason))
        self.result = None
        self.state, self.reason = "CANCELLED", reason
        hold_motion(self._owner, self, reason)
        self._event("cancel", reason=reason)

    def _block(self, reason):
        self.cancel(reason)
        self.state = "BLOCKED"

    def before_step(self, ex, *, tasks_enabled=True):
        if self._owner is None:
            return
        if ex is not self._owner:
            raise RuntimeError("Compute task belongs to another executor")
        if self.state not in {"APPROACH", "PARKING"}:
            hold_motion(ex, self, self.reason)
            return
        now = ex.elapsed_sim_time
        if ex.world is not self._world:
            self._block("world_replaced")
        elif not tasks_enabled:
            self.cancel("tasks_disabled")
        elif not math.isfinite(now) or now < self._last_time:
            self._block("clock_reset")
        elif now >= self.deadline:
            self._block("mission_deadline")
        elif self.obstacles is None or self.stamp is None or not 0 <= now - self.stamp <= 0.3:
            self._block("unknown_or_stale_observation")
        self._last_time = now

    def _position(self, ego):
        dx, dy = ego.x - self.origin[0], ego.y - self.origin[1]
        return dx * math.cos(self.yaw) + dy * math.sin(self.yaw)

    def _goal_exclusions(self, ego):
        """Current geometric vetoes, separate from remembered search failures."""
        rejected = {}
        if self.prefilter_goals:
            for name, option in self.options.items():
                try:
                    validate_clear(
                        [option.request.goal],
                        option.request.drivable,
                        ego.length,
                        ego.width,
                        self.obstacles,
                    )
                    if not option.request.bay.covers(
                        footprint(option.request.goal, ego.length, ego.width, 0.15)
                    ):
                        raise ValueError("Goal footprint does not fit the bay")
                except ValueError as error:
                    rejected[name] = str(error)
        return rejected

    def _dispatch(self, ex):
        ego = ex.pm.ego_vehicle
        excluded = set(self.excluded)
        for name, reason in self._goal_exclusions(ego).items():
            excluded.update((name, effort) for effort in self.options[name].option.efforts)
            self._event("goal_rejected", option=name, reason=reason)
        if hasattr(self.scheduler, "observe_options"):
            self.scheduler.observe_options(
                tuple(self.options.values()), self.obstacles, length=ego.length, width=ego.width
            )
        decision = self.scheduler.choose(
            [o.option for o in self.options.values()],
            self._position(ego),
            abs(ego.velocity),
            self.deadline - ex.elapsed_sim_time,
            self.sim_per_wall,
            policy=self.policy,
            excluded=excluded,
        )
        self._event(
            "selection",
            scheduler_seconds=self.scheduler.last_overhead,
            selected=decision is not None,
            selector=getattr(self.scheduler, "last_selection", {"source": self.policy}),
        )
        if decision is None:
            self._block("no_feasible_compute_motion_pair")
            return
        self.decision = decision
        self._dispatch_time = float(ex.elapsed_sim_time)
        target = self.options[decision.option]
        self.approach.set_entry(target.entry_pose)
        snapshot = dict(
            generation=self.generation,
            world_token=self.world_token,
            option=decision.option,
            effort=decision.effort,
            entry_pose=target.entry_pose,
            goal=target.request.goal,
            bay=target.request.bay.wkt,
            drivable=target.request.drivable.wkt,
            parking_type=target.request.parking_type.value,
            length=ego.length,
            width=ego.width,
            rear_offset=self.parking.rear_offset,
            obstacles=[p.wkt for p in self.obstacles],
            injected_delay_seconds=self.injected_delay,
        )
        try:
            self.request_id = self.worker.start(snapshot)
        except (OSError, ValueError):
            self._block("worker_start_failed")
            return
        self._event(
            "dispatch",
            option=decision.option,
            effort=decision.effort,
            speed=decision.speed,
            expected_ready=decision.ready_seconds,
            estimated_finish=decision.estimated_finish,
            runtime_identified=decision.runtime_identified,
            scheduler_seconds=self.scheduler.last_overhead,
            motion_mode=decision.motion_mode,
            selector=getattr(self.scheduler, "last_selection", {"source": self.policy}),
        )

    def before_replan(self, ex, sensors):
        if self.state == "PARKING":
            self.parking.update_obstacles(self.obstacles, self.stamp)

    def _forecast_execution(self, ex):
        """Observe remaining-time risk without changing any motion guard."""
        if self.forecast_model is None or self._handover_time is None:
            return
        from ..planning.execution_survival import landmark_features

        now, ego = ex.elapsed_sim_time, ex.pm.ego_vehicle
        self._forecast_history.append((now, ego.x, ego.y))
        self._forecast_history = [p for p in self._forecast_history if p[0] >= now - 3.0]
        if now < self._next_forecast:
            return
        self._next_forecast = now + 5.0
        history = self._forecast_history
        traveled = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(history, history[1:]))
        recent = traveled / max(now - history[0][0], 1e-8)
        target = self.options[self.decision.option]
        features = landmark_features(
            target.entry_pose,
            target.request.goal,
            self.decision.effort,
            (ego.x, ego.y, ego.theta),
            now - self._handover_time,
            recent,
            abs(ego.velocity),
        )
        reserve = getattr(self.scheduler, "reserve", 0.0)
        self._event(
            "completion_forecast",
            **self.forecast_model.forecast(features, self.deadline - now - reserve),
            clock_forecast=self._execution_clock.forecast(
                self.forecast_model, features, self.deadline - now - reserve, now
            ),
            features=features.tolist(),
            reserve_seconds=reserve,
            motion_policy_changed=False,
        )

    def execute(self, ex, event=None):
        if self._owner is None or self.state not in {"APPROACH", "PARKING"}:
            return
        self.before_step(ex)
        if self.state not in {"APPROACH", "PARKING"}:
            return
        if self.state == "PARKING":
            self.parking.update_obstacles(self.obstacles, self.stamp)
            self._forecast_execution(ex)
            if self.parking.state == "PARKED":
                self.state, self.reason = "COMPLETE", "parked"
                hold_motion(ex, self, "parked")
                self._event("complete")
            elif self.parking.state == "PARKING_BLOCKED":
                self._block(self.parking.reason)
            return
        if self.decision is None:
            self._dispatch(ex)
        if self.state != "APPROACH":
            return
        result = self.worker.poll()
        if result is not None:
            self._record(result)
            if (
                result.request_id != self.request_id
                or result.generation != self.generation
                or result.world_token != self.world_token
                or result.option != self.decision.option
                or result.effort != self.decision.effort
            ):
                self._block("stale_worker_identity")
                return
            if result.status != "ready":
                self.excluded.add((self.decision.option, self.decision.effort))
                self.decision = None
                hold_motion(ex, self, "retrying_search")
                return
            self.result = result
        ego = ex.pm.ego_vehicle
        target = self.options[self.decision.option]
        remaining = target.option.entry - self._position(ego)
        lateral = -(ego.x - self.origin[0]) * math.sin(self.yaw) + (
            ego.y - self.origin[1]
        ) * math.cos(self.yaw)
        if (
            remaining < -0.12
            or abs(lateral) > 0.12
            or abs(angle_error(ego.theta - self.yaw)) > math.radians(3)
        ):
            self._block("missed_initiation_corridor")
            return
        # Even the compute-only ablation is protected by this feasibility guard.
        if remaining < ego.velocity**2 / (2 * 2.0) - 0.12:
            self._block("insufficient_stopping_distance")
            return
        # Revalidate the whole straight approach with current observations.
        try:
            poses = self.approach.poses
            idx = int(np.argmin(np.linalg.norm(poses[:, :2] - [ego.x, ego.y], axis=1)))
            validate_clear(
                poses[idx:], target.request.drivable, ego.length, ego.width, self.obstacles
            )
        except ValueError:
            self._block("invalid_approach")
            return
        speed = self.decision.speed
        if self.worker.busy and self.policy in {"joint", "slow"}:
            estimate, _ = self.scheduler.runtime.estimate(
                self.decision.effort, elapsed=self.worker.elapsed
            )
            speed = min(speed, max(0.2, max(0, remaining) / (estimate * self.sim_per_wall + 0.5)))
        self.approach.speed = speed
        if (self.policy == "stop" or self.decision.motion_mode == "wait") and self.worker.busy:
            hold_motion(ex, self, "stop_to_compute")
        else:
            release_motion(ex, self)
        if (
            self.result is not None
            and abs(ego.velocity) <= 0.02
            and math.hypot(ego.x - target.entry_pose[0], ego.y - target.entry_pose[1]) <= 0.12
        ):
            started = time.perf_counter()
            try:
                self.result.solution.validate(
                    target.request, ex.world.get_ego_state(), self.obstacles
                )
                self.parking.install_solution(
                    target.request, self.result.solution, self.obstacles, self.stamp
                )
            except ValueError as error:
                self._event(
                    "handover_rejected",
                    reason=str(error),
                    option=self.decision.option,
                    snapshot_age=ex.elapsed_sim_time - self._dispatch_time,
                )
                self.excluded.add((self.decision.option, self.decision.effort))
                self.decision = self.result = None
                hold_motion(ex, self, "handover_rejected")
                return
            ex.local_planner = self.parking
            ex.controller.reset()
            ex.invalidate_planning()
            self.state, self.reason = "PARKING", "validated_handover"
            self._handover_time = ex.elapsed_sim_time
            release_motion(ex, self)
            self._event(
                "handover",
                option=target.option.name,
                validation_seconds=time.perf_counter() - started,
                snapshot_age=ex.elapsed_sim_time - self._dispatch_time,
                position=[ego.x, ego.y, ego.theta],
            )

    def filter_command(self, ex, command, dt):
        self.before_step(ex, tasks_enabled=getattr(ex, "call_tasks", True))
        # This hook runs before physics even when ordinary replanning is paced
        # out. Do not apply yesterday's command after a new obstacle observation.
        if self.state in {"APPROACH", "PARKING"} and self.decision is not None:
            ego = ex.pm.ego_vehicle
            planner = self.approach if self.state == "APPROACH" else self.parking
            poses = planner.poses
            if poses is not None:
                try:
                    idx = int(np.argmin(np.linalg.norm(poses[:, :2] - [ego.x, ego.y], axis=1)))
                    current = np.array([[ego.x, ego.y, ego.theta]])
                    validate_clear(
                        np.concatenate([current, poses[idx:]]),
                        self.options[self.decision.option].request.drivable,
                        ego.length,
                        ego.width,
                        self.obstacles,
                    )
                except ValueError:
                    self._block("current_motion_obstructed")
        return super().filter_command(ex, command, dt)

    def prepare_reset(self, ex):
        if self._owner is not None:
            if ex is not self._owner:
                raise RuntimeError("Cannot reset a task through another executor")
            self.cancel("reset")
            if ex is self._owner:
                ex.local_planner = self._original_planner
                ex.controller = self._original_controller
        self._prepared_reset = True
        super().prepare_reset(ex)

    def reset(self):
        if self._owner is not None and not self._prepared_reset:
            raise RuntimeError("Call prepare_reset before resetting an owned task")
        if self.worker is not None and self.worker.busy:
            raise RuntimeError("Call prepare_reset before resetting an active worker")
        if self._owner is not None:
            release_motion(self._owner, self)
        self._owner = None
        self.state, self.reason = "IDLE", "reset"
        self.generation += 1
