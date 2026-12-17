"""Opt-in moving handover with native AVLite task hooks and a persistent controller.

Limited to one straight-corridor maneuver. Refusing a plan preserves the current
reference and brakes; this is not a general high-speed recovery controller.
"""

import math
from dataclasses import asdict

import numpy as np
from avlite.c30_control.c32_control_strategy import ControlStrategy
from avlite.c40_execution.c43_task_strategy import TaskStrategy

from ..planning.moving_handover import (
    HandoverLimits,
    MotionState,
    MovingPlan,
    angle_difference,
    check_handover,
)
from .commands import DirectionalAckermannCommand
from .moving_worker import MovingPlanWorker


class MovingReferenceController(ControlStrategy, abstract=True):
    """Kinematic timed-reference tracking with continuous steering state."""

    def __init__(self, speed=8.0):
        super().__init__()
        self.cruise_speed = speed
        self.active = None
        self.braking = False
        self.steering = 0.0
        self.last_acceleration = 0.0
        self.last_tracking_error = 0.0
        self.last_yaw = 0.0
        self.brake_heading = 0.0
        self.ego_distance_front_axle = 2.5

    def reset(self):
        self.active = None
        self.braking = False
        self.steering = self.last_acceleration = 0.0

    def control(self, ego, plan=None, control_dt=None, perception_model=None, sensors=None):
        self.last_yaw = ego.theta
        dt = 0.05 if control_dt is None else control_dt
        now = float(perception_model.simulation_time)
        speed, steering, feedforward = self.cruise_speed, 0.0, 0.0
        if self.active is not None:
            samples = self.active.samples
            t = float(np.clip(now, samples[0, 0], samples[-1, 0]))
            current = self.active.at(t)
            look = self.active.at(min(t + 0.12, samples[-1, 0]))
            forward = math.cos(current.yaw) * (current.x - ego.x) + math.sin(current.yaw) * (
                current.y - ego.y
            )
            lateral = -math.sin(current.yaw) * (ego.x - current.x) + math.cos(current.yaw) * (
                ego.y - current.y
            )
            self.last_tracking_error = math.hypot(current.x - ego.x, current.y - ego.y)
            yaw_rate = angle_difference(look.yaw, current.yaw) / max(look.stamp - t, 0.01)
            curvature = yaw_rate / max(current.speed, 0.5)
            steering = (
                math.atan(self.ego_distance_front_axle * curvature)
                + 1.2 * angle_difference(current.yaw, ego.theta)
                - math.atan2(0.9 * lateral, max(ego.velocity, 1))
            )
            speed = current.speed + 0.8 * forward
            feedforward = (look.speed - current.speed) / max(look.stamp - t, 0.01)
        acceleration = float(np.clip(feedforward + 2.0 * (speed - ego.velocity), -4, 2.5))
        if self.braking:
            acceleration = -4.0
            steering = 1.2 * angle_difference(self.brake_heading, ego.theta)
        # Never reset steering state on handover; bound its rate on every tick.
        steering = float(np.clip(steering, -0.45, 0.45))
        self.steering += float(np.clip(steering - self.steering, -0.6 * dt, 0.6 * dt))
        self.last_acceleration = acceleration
        return DirectionalAckermannCommand(
            steer=self.steering, acceleration=acceleration, direction=1, hold_brake=False
        )


class MovingManeuverTask(TaskStrategy, abstract=True):
    required_task_hooks = frozenset({"before_step", "prepare_reset", "filter_command"})

    def __init__(
        self, controller, drivable, *, world="moving-evaluation", frame="map", limits=None
    ):
        self.controller, self.drivable = controller, drivable
        self.world, self.frame = world, frame
        self.limits = HandoverLimits() if limits is None else limits
        self.worker = MovingPlanWorker()
        self.generation = 0
        self.request_id = None
        self.observation = None
        self.state, self.reason = "IDLE", ""
        self.events = []
        self.last_stamp = -1.0

    def observe(self, observation):
        if (observation.world, observation.frame) != (self.world, self.frame):
            raise ValueError("Observation from another world or frame")
        if self.observation is not None and observation.stamp < self.observation.stamp:
            raise ValueError("Observation time moved backward")
        self.observation = observation

    def submit(self, state, *, target_y, commit_x, finish_x, effort="full", lead_seconds=2.0):
        if self.state != "IDLE" or self.observation is None:
            raise RuntimeError("Configure a fresh task with observations before submitting")
        age = state.stamp - self.observation.stamp
        if not 0 <= age <= self.limits.observation_age:
            raise ValueError("Submission requires current observations")
        if age > 1e-6:
            raise ValueError("Snapshot and state must share a timestamp")
        self.generation += 1
        snapshot = dict(
            state=asdict(state),
            generation=self.generation,
            world=self.world,
            frame=self.frame,
            task="lane_transition",
            limits=asdict(self.limits),
            target_y=target_y,
            commit_x=commit_x,
            finish_x=finish_x,
            lead_seconds=lead_seconds,
            effort=effort,
            drivable=self.drivable.wkt,
            tracks=[
                dict(identity=t.identity, polygon=t.polygon.wkt, vx=t.vx, vy=t.vy)
                for t in self.observation.tracks
            ],
        )
        self.request_id = self.worker.start(snapshot)
        self.controller.braking = False
        self.controller.cruise_speed = state.speed
        self.state = "COMPUTING"
        self.events.append(
            dict(
                event="dispatch",
                stamp=state.stamp,
                speed=state.speed,
                request_id=self.request_id,
                generation=self.generation,
                effort=effort,
            )
        )

    def execute(self, executer, event=None):
        pass

    def cancel(self, reason, stamp):
        self.worker.close()
        self.generation += 1
        self.controller.brake_heading = self.controller.last_yaw
        self.controller.braking = True
        self.state, self.reason = "BRAKING", reason
        self.events.append(dict(event="cancel", stamp=stamp, reason=reason))

    def before_step(self, executer, *, tasks_enabled=True):
        if self.state in {"IDLE", "STOPPED"}:
            return
        now = float(executer.elapsed_sim_time)
        ego = executer.world.ego_state
        state = MotionState(now, ego.x, ego.y, ego.theta, max(0.0, ego.velocity))
        if not tasks_enabled or now < self.last_stamp:
            self.cancel("disabled_or_clock_reset", now)
        self.last_stamp = now
        if self.state == "BRAKING":
            if ego.velocity <= 0.02:
                self.state = "STOPPED"
            return
        if (
            self.observation is None
            or now - self.observation.stamp < -1e-8
            or now - self.observation.stamp > self.limits.observation_age
        ):
            self.cancel("stale_observation", now)
            return
        if self.state == "COMPUTING":
            # Check the braking reserve while the worker runs. Its result may fail.
            times = np.linspace(
                0, state.speed / 4 + 0.3, max(4, math.ceil((state.speed / 4 + 0.3) / 0.08) + 1)
            )
            moving_time = np.minimum(times, state.speed / 4)
            distance = state.speed * moving_time - 2 * moving_time**2
            samples = np.column_stack(
                (
                    now + times,
                    state.x + distance * math.cos(state.yaw),
                    state.y + distance * math.sin(state.yaw),
                    np.full(len(times), state.yaw),
                    np.maximum(0, state.speed - 4 * times),
                )
            )
            reserve = MovingPlan(
                self.request_id,
                self.generation,
                self.world,
                self.frame,
                "brake_reserve",
                now,
                now + 0.1,
                samples,
            )
            check = check_handover(
                reserve,
                state,
                self.observation,
                self.drivable,
                request_id=self.request_id,
                generation=self.generation,
                world=self.world,
                frame=self.frame,
                limits=self.limits,
            )
            if not check.accepted:
                self.cancel("brake_reserve_" + check.reason, now)
                return
        result = self.worker.poll()
        if result is not None:
            self.events.append(
                dict(
                    event="worker_result",
                    stamp=now,
                    status=result["status"],
                    wall_seconds=result["wall_seconds"],
                    search=result.get("search", {}),
                )
            )
            if result["plan"] is None:
                self.cancel(result["status"], now)
                return
            proposal = result["plan"]
            check = check_handover(
                proposal,
                state,
                self.observation,
                self.drivable,
                request_id=self.request_id,
                generation=self.generation,
                world=self.world,
                frame=self.frame,
                limits=self.limits,
            )
            self.events.append(
                dict(
                    event="handover",
                    stamp=now,
                    accepted=check.accepted,
                    reason=check.reason,
                    speed=state.speed,
                    conflict=check.conflict,
                )
            )
            if not check.accepted:
                self.cancel(check.reason, now)
                return
            self.controller.active = proposal
            self.state = "EXECUTING"
        if self.controller.active is not None:
            plan = self.controller.active
            if plan.samples[-1, 0] - now <= self.limits.minimum_horizon + 0.05:
                self.cancel("reference_complete", now)
                return
            check = check_handover(
                plan,
                state,
                self.observation,
                self.drivable,
                request_id=self.request_id,
                generation=self.generation,
                world=self.world,
                frame=self.frame,
                limits=self.limits,
                continuing=True,
            )
            if not check.accepted:
                self.cancel(check.reason, now)

    def filter_command(self, executer, command, dt):
        """Braking also applies when the normal controller tick is paced out."""
        if self.state not in {"BRAKING", "STOPPED"}:
            return command
        return DirectionalAckermannCommand(
            steer=self.controller.steering, acceleration=-4.0, direction=1, hold_brake=False
        )

    def prepare_reset(self, executer):
        self.cancel("reset", float(executer.elapsed_sim_time))

    def reset(self):
        self.worker.close()
        self.generation += 1
        self.controller.active = None
        self.controller.braking = True
        self.observation = None
        self.state = "IDLE"
        self.request_id = None
        self.last_stamp = -1.0
