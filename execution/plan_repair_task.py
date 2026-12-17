"""Opt-in behavior repair task for the native AVLite synchronous executor.

One detached worker proposes plans; only the executor thread may install one.
Thread cancellation is cooperative, not a hard real-time isolation guarantee.
"""

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
from avlite.c40_execution.c43_task_strategy import TaskStrategy

from ..planning.moving_handover import HandoverLimits, MotionState, check_handover
from ..planning.plan_repair import CheckStatus, RepairRequest
from ..planning.repair_motion import build_motion, geometric_check, validate_install
from ..planning.repair_search import solve_repair
from .commands import DirectionalAckermannCommand
from .moving_task import MovingReferenceController


class RepairReferenceController(MovingReferenceController, abstract=True):
    """Retain geometric path tracking during braking on curved routes."""

    def control(self, ego, plan=None, control_dt=None, perception_model=None, sensors=None):
        if not self.braking or self.active is None:
            return super().control(ego, plan, control_dt, perception_model, sensors)
        dt = 0.05 if control_dt is None else control_dt
        a = self.active.samples
        index = int(np.argmin(np.hypot(a[:, 1] - ego.x, a[:, 2] - ego.y)))
        current = a[index]
        distances = np.hypot(a[index:, 1] - current[1], a[index:, 2] - current[2])
        ahead = np.flatnonzero(distances >= 1.0)
        look = a[index + int(ahead[0])] if len(ahead) else current
        ds = max(0.1, math.hypot(look[1] - current[1], look[2] - current[2]))

        def angle(v):
            return math.atan2(math.sin(v), math.cos(v))

        curvature = angle(look[3] - current[3]) / ds
        lateral = -math.sin(current[3]) * (ego.x - current[1]) + math.cos(current[3]) * (
            ego.y - current[2]
        )
        desired = (
            math.atan(self.ego_distance_front_axle * curvature)
            + 1.2 * angle(current[3] - ego.theta)
            - math.atan2(0.9 * lateral, max(ego.velocity, 1.0))
        )
        desired = float(np.clip(desired, -0.45, 0.45))
        self.steering += float(np.clip(desired - self.steering, -0.6 * dt, 0.6 * dt))
        self.last_yaw = ego.theta
        self.last_tracking_error = math.hypot(ego.x - current[1], ego.y - current[2])
        self.last_acceleration = -3.0
        return DirectionalAckermannCommand(
            steer=self.steering, acceleration=-3.0, direction=1, hold_brake=False
        )


class PlanRepairTask(TaskStrategy, abstract=True):
    required_task_hooks = frozenset({"before_step", "prepare_reset", "filter_command"})

    def __init__(
        self,
        controller,
        behavior,
        drivable,
        *,
        policy="dependency",
        model=None,
        lead=1.0,
        budget=0.4,
        samples=24,
        seed=0,
        calibration=None,
        scope_override=None,
        feedback_rounds=2,
    ):
        self.controller, self.behavior, self.drivable = controller, behavior, drivable
        self.policy, self.model, self.calibration = policy, model, calibration
        self.scope_override, self.feedback_rounds = scope_override, feedback_rounds
        self.lead, self.budget, self.samples, self.seed = lead, budget, samples, seed
        self.limits = HandoverLimits()
        self.observation = self.future = self.request = self.pool = None
        self.cancelled = threading.Event()
        self.generation = 0
        self.next_check = self.next_retry = 0.0
        self.events = []
        self.last_time = -1.0
        self.attempts = 0
        self.disabled = False

    @property
    def busy(self):
        return self.future is not None

    def execute(self, executer, event=None):
        pass

    def observe(self, observation):
        if self.observation is not None and observation.stamp < self.observation.stamp:
            raise ValueError("Observation clock regressed")
        self.observation = observation

    def brake(self, stamp, reason):
        if not self.controller.braking:
            self.controller.brake_heading = self.controller.last_yaw
            self.events.append(dict(event="brake", stamp=stamp, reason=reason))
        self.controller.braking = True

    def before_step(self, executer, *, tasks_enabled=True):
        ego, now = executer.world.ego_state, float(executer.elapsed_sim_time)
        state = MotionState(now, ego.x, ego.y, ego.theta, max(0.0, ego.velocity))
        if not tasks_enabled or now < self.last_time or self.disabled:
            self.cancelled.set()
            self.brake(now, "disabled_or_clock_reset")
            self.disabled = True
            return
        self.last_time = now
        if self.observation is None or not 0 <= now - self.observation.stamp <= 0.15:
            self.cancelled.set()
            self.brake(now, "unknown_observation")
            return
        active = self.controller.active
        if active is None:
            raise RuntimeError("Install the initial checked reference before running")
        if self.future is not None and self.future.done():
            request, future = self.request, self.future
            self.future = None
            try:
                result = future.result()
                self.events.append(
                    dict(
                        event="result", stamp=now, status=result.status.value, **result.diagnostics
                    )
                )
                if result.status == CheckStatus.ACCEPTED and not self.cancelled.is_set():
                    validation_started = time.perf_counter()
                    check = validate_install(
                        request,
                        result.behavior,
                        result.motion,
                        state,
                        self.observation,
                        self.drivable,
                        current_version=self.behavior.version,
                        current_generation=self.generation,
                        limits=self.limits,
                    )
                    self.events.append(
                        dict(
                            event="handover",
                            checked_at=now,
                            **asdict(check),
                            old_tokens=self.behavior.tokens,
                            new_tokens=result.behavior.tokens,
                            mask=result.mask,
                            speed=state.speed,
                            validation_wall_seconds=time.perf_counter() - validation_started,
                        )
                    )
                    if check.status == CheckStatus.ACCEPTED:
                        # This is the sole writer: a matched behavior/reference pair
                        # becomes visible before the next native control tick.
                        self.behavior = result.behavior
                        self.controller.active = result.motion
                        self.controller.braking = False
                        active = result.motion
            except Exception as error:
                self.events.append(
                    dict(
                        event="worker_error",
                        stamp=now,
                        error=type(error).__name__,
                        message=str(error),
                    )
                )
                self.brake(now, "worker_error")
            self.next_retry = now + 0.5
        if now >= active.samples[-1, 0] - 0.2:
            self.brake(now, "reference_complete")
            return
        # Near-horizon guard, NOT a certified braking reachable-set test. A
        # near conflict triggers braking; retrying cannot disable this guard.
        short = geometric_check(
            active,
            self.behavior,
            self.observation,
            self.drivable,
            now=now,
            horizon=state.speed / 3 + 0.6,
        )
        if short.status != CheckStatus.ACCEPTED:
            self.cancelled.set()
            self.brake(now, "reserve_" + short.reason)
        expected = active.at(now)
        if math.hypot(expected.x - state.x, expected.y - state.y) > self.limits.position_error:
            self.cancelled.set()
            self.brake(now, "tracking_tube")
        if self.future is not None or now < self.next_check or now < self.next_retry:
            return
        self.next_check = now + 0.5
        if self.attempts >= 16:
            self.brake(now, "repair_attempt_limit")
            return
        if self.controller.braking:
            if state.speed > 0.05:
                return
            # A stopped retry has a new measured anchor. It is logged explicitly,
            # never disguised as reuse of a stale moving proposal.
            try:
                active = build_motion(self.behavior, state)
            except ValueError:
                return
            self.controller.active = active
        conflict = geometric_check(active, self.behavior, self.observation, self.drivable, now=now)
        if conflict.status == CheckStatus.ACCEPTED:
            if self.controller.braking:
                checked = check_handover(
                    active,
                    state,
                    self.observation,
                    self.drivable,
                    request_id=active.request_id,
                    generation=active.generation,
                    world=active.world,
                    frame=active.frame,
                    limits=self.limits,
                )
                if not checked.accepted:
                    self.events.append(
                        dict(event="resume_rejected", stamp=now, reason=checked.reason)
                    )
                    return
                self.controller.braking = False
                self.events.append(dict(event="resume_after_check", stamp=now))
            return
        if conflict.status == CheckStatus.UNKNOWN:
            self.brake(now, conflict.reason)
            return
        if now + self.lead >= active.samples[-1, 0]:
            self.brake(now, "insufficient_horizon")
            return
        # No moving proposal can be anchored to motion that braking will cancel.
        # A stopped recovery starts with a constant standstill prefix.
        if self.controller.braking:
            a = active.samples.copy()
            a[:, 0] += self.lead
            hold = np.array(
                [
                    [now, state.x, state.y, state.yaw, 0.0],
                    [now + self.lead, state.x, state.y, state.yaw, 0.0],
                ]
            )
            from ..planning.moving_handover import MovingPlan

            times = np.linspace(now, now + self.lead, math.ceil(self.lead / 0.08) + 1)
            hold = np.column_stack((times, np.tile(hold[0, 1:], (len(times), 1))))
            active = MovingPlan(
                active.request_id,
                active.generation,
                active.world,
                active.frame,
                active.task,
                now,
                now + self.lead - 0.05,
                np.vstack((hold, a[1:])),
            )
            self.controller.active = active
        self.generation += 1
        self.attempts += 1
        self.cancelled = threading.Event()
        self.request = RepairRequest(
            f"repair-{self.generation}",
            self.generation,
            self.behavior,
            active,
            state,
            self.observation,
            conflict,
            self.lead,
            self.budget,
        )
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="behavior-repair")
        self.future = self.pool.submit(
            solve_repair,
            self.request,
            self.drivable,
            policy=self.policy,
            model=self.model,
            samples=self.samples,
            seed=self.seed + self.generation,
            cancelled=self.cancelled.is_set,
            calibration=self.calibration,
            scope_override=self.scope_override,
            feedback_rounds=self.feedback_rounds,
        )
        self.events.append(
            dict(
                event="request",
                stamp=now,
                generation=self.generation,
                version=self.behavior.version,
                tokens=self.behavior.tokens,
                speed=state.speed,
                conflict=asdict(conflict),
            )
        )

    def filter_command(self, executer, command, dt):
        if not self.controller.braking:
            return command
        return DirectionalAckermannCommand(
            steer=self.controller.steering, acceleration=-3.0, direction=1, hold_brake=False
        )

    def prepare_reset(self, executer):
        self.close()
        self.disabled = True
        self.generation += 1
        self.brake(float(executer.elapsed_sim_time), "reset")

    def close(self):
        self.cancelled.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = self.future = None
