"""Closed-loop BasicSim evaluation of asynchronous maneuver preparation.

Only the computation phase is wall-paced (one sim second per wall second).
After no work is outstanding the same physical integration may run faster.
Obstacle inputs are explicitly geometric simulator observations, not perception.
"""

import math
import time
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c40_execution.c49_settings import ExecutionSettings, ExecutionSettingsSchema
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import Polygon, box

from ..execution.compute_task import ComputeParkingOption, ComputeParkingTask
from ..execution.compute_worker import ParkingComputeWorker
from ..execution.runtime import PlanningBasicSim, PlanningSyncExecuter
from ..parking.planner import ParkingController, ParkingRequest
from ..planning.computation import (
    HandoverOption,
    JointComputeScheduler,
    RuntimeModel,
    RuntimeSample,
)
from ..planning.surveyed_route import SurveyedRoutePlanner

POLICIES = (
    "early",
    "stop",
    "slow",
    "compute_only",
    "joint",
    "diffusion",
    "classifier",
    "guided_diffusion",
    "adaptive_diffusion",
    "guided_classifier",
)


def make_options(case="open"):
    if case not in {"open", "coarse_failure", "missed_near", "changed_obstacle"}:
        raise ValueError("Unknown compute scenario")
    area = box(-5, -4, 40, 16)
    entries = (0.6, 8.0) if case == "missed_near" else (5.0, 10.0)
    result = []
    for i, entry in enumerate(entries):
        dx, dy = (10.0, 8.0) if case == "coarse_failure" and i == 0 else (8.0, 8.0)
        goal = (entry + dx, dy, math.pi / 2)
        request = ParkingRequest(goal, box(goal[0] - 1.8, dy - 3, goal[0] + 1.8, dy + 3), area)
        # Public geometric estimate, deliberately not a measured future outcome.
        estimate = math.hypot(dx, dy) * 1.25 / 0.6 + 6.0
        result.append(
            ComputeParkingOption(
                HandoverOption(f"bay_{i}", entry, estimate), (entry, 0.0, 0.0), request
            )
        )
    return tuple(result)


def worker_snapshot(option, effort):
    return dict(
        generation=1,
        world_token="calibration",
        option=option.option.name,
        effort=effort,
        entry_pose=option.entry_pose,
        goal=option.request.goal,
        bay=option.request.bay.wkt,
        drivable=option.request.drivable.wkt,
        parking_type=option.request.parking_type.value,
        length=4.5,
        width=1.8,
        obstacles=[],
    )


def calibrate(repeats=3, *, snapshot_factory=None):
    """Separate process-startup + search measurements, before evaluation episodes."""
    if not 1 <= repeats <= 50:
        raise ValueError("Calibration repeats must be in [1, 50]")
    model = RuntimeModel()
    logs = []
    worker = ParkingComputeWorker()
    try:
        for effort in ("coarse", "full"):
            for _ in range(repeats):
                snapshot = (
                    worker_snapshot(make_options()[0], effort)
                    if snapshot_factory is None
                    else snapshot_factory(effort)
                )
                worker.start(snapshot)
                result = None
                while result is None:
                    time.sleep(0.01)
                    result = worker.poll()
                model.add(
                    RuntimeSample(
                        effort, result.wall_seconds, result.status in {"ready", "infeasible"}
                    )
                )
                logs.append(
                    dict(
                        effort=effort,
                        seconds=result.wall_seconds,
                        status=result.status,
                        reason=result.reason,
                    )
                )
    finally:
        worker.close()
    return model, logs


@contextmanager
def computation_settings():
    saved = ExecutionSettings.model_dump()
    try:
        ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
        ExecutionSettings.c41_world_capabilities = None
        yield
    finally:
        for key, value in saved.items():
            setattr(ExecutionSettings, key, value)


def run_episode(
    model,
    *,
    policy="joint",
    case="open",
    injected_delay=0.0,
    dt=0.05,
    deadline=110.0,
    options=None,
    scheduler_factory=None,
    observation_fn=None,
    initial_velocity=2.0,
    world_factory=None,
    prefilter_goals=True,
    forecast_model=None,
    parking_speed=None,
    extra_tasks=(),
    tick_callback=None,
):
    if policy not in POLICIES or not 0 < dt <= 0.1:
        raise ValueError("Invalid evaluation policy or timestep")
    if parking_speed is not None and (
        not math.isfinite(parking_speed) or not 0 < parking_speed <= 1.5
    ):
        raise ValueError("Parking speed must be in (0, 1.5] m/s")
    options = make_options(case) if options is None else tuple(options)
    if (
        policy
        in {
            "diffusion",
            "classifier",
            "guided_diffusion",
            "adaptive_diffusion",
            "guided_classifier",
        }
        and scheduler_factory is None
    ):
        raise ValueError("Learned policies require an explicit checkpoint-backed scheduler")
    task = ComputeParkingTask()
    started = time.perf_counter()
    trace = []
    collisions = boundary = 0
    minimum_speed = math.inf
    compute_distance = 0.0
    compute_ticks = 0
    compute_sim_seconds = compute_wall_seconds = 0.0
    overrun_ticks = 0
    stopped_wait = 0.0
    model = RuntimeModel(list(model.samples), model.fallback)  # No cross-method leakage.
    with computation_settings():
        ego = EgoState(x=0, y=0, theta=0, velocity=initial_velocity, length=4.5, width=1.8)
        pm = PerceptionModel(
            ego_vehicle=EgoState(
                x=0, y=0, theta=0, velocity=initial_velocity, length=4.5, width=1.8
            )
        )
        path = [(x, 0.0) for x in np.linspace(0, 35, 351)]
        route = GlobalPlan(
            path=path,
            velocity=[2.0] * len(path),
            trajectory=TrajectoryTracker(path=path, velocity=[2.0] * len(path)),
        )
        controller = ParkingController()
        world = (PlanningBasicSim if world_factory is None else world_factory)(
            ego,
            pm=PerceptionModel(ego_vehicle=ego),
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        ex = PlanningSyncExecuter(
            pm,
            world=world,
            controller=controller,
            global_planner=SurveyedRoutePlanner(route=route),
            tasks=[task, *extra_tasks],
        )
        task.configure(
            ex,
            options,
            JointComputeScheduler(model) if scheduler_factory is None else scheduler_factory(model),
            deadline=deadline,
            world_token="compute-evaluation",
            policy=policy,
            injected_delay=injected_delay,
            prefilter_goals=prefilter_goals,
            forecast_model=forecast_model,
        )
        task.parking.cruise_speed = parking_speed
        try:
            for _ in range(int(deadline / dt) + 30):
                tick_started = time.perf_counter()
                was_busy = task.worker.busy
                before = (ego.x, ego.y)
                obstacles = []
                if case == "changed_obstacle" and ex.elapsed_sim_time >= 1.0:
                    goal = options[0].request.goal
                    obstacles = [box(goal[0] - 1, goal[1] - 1, goal[0] + 1, goal[1] + 1)]
                if observation_fn is not None:
                    obstacles = list(observation_fn(ex.elapsed_sim_time))
                task.observe(obstacles, ex.elapsed_sim_time, world_token=task.world_token)
                ex.step(
                    sim_dt=dt,
                    control_dt=dt,
                    replan_dt=dt,
                    perception_dt=dt,
                    pace_control=False,
                    pace_replan=False,
                )
                body = Polygon(ego.get_bb_corners())
                if hasattr(world, "collision_obstacles"):
                    obstacles = world.collision_obstacles()
                collisions += int(any(body.intersects(p) for p in obstacles))
                boundary += int(not options[0].request.drivable.covers(body))
                busy_tick = was_busy or task.worker.busy
                if busy_tick:
                    compute_distance += math.hypot(ego.x - before[0], ego.y - before[1])
                    compute_ticks += 1
                    minimum_speed = min(minimum_speed, ego.velocity)
                    stopped_wait += dt if ego.velocity < 0.02 else 0.0
                    spent = time.perf_counter() - tick_started
                    overrun_ticks += int(spent > dt)
                    time.sleep(max(0, dt - spent))
                    compute_sim_seconds += dt
                    compute_wall_seconds += time.perf_counter() - tick_started
                trace.append(
                    dict(
                        time=round(ex.elapsed_sim_time, 6),
                        wall=round(time.perf_counter() - started, 6),
                        x=float(ego.x),
                        y=float(ego.y),
                        yaw=float(ego.theta),
                        speed=float(ego.velocity),
                        state=task.state,
                        busy=busy_tick,
                    )
                )
                if tick_callback is not None:
                    trace[-1].update(tick_callback(ex, task, world) or {})
                if collisions or boundary or getattr(world, "contacts", ()):
                    task.cancel("physical_safety_violation")
                if task.state in {"COMPLETE", "BLOCKED", "CANCELLED"} and ego.velocity <= 0.02:
                    break
            if task.state not in {"COMPLETE", "BLOCKED", "CANCELLED"}:
                task.cancel("rollout_limit")
            report = dict(
                policy=policy,
                simulator=getattr(world, "simulator_name", "BasicSim"),
                physics_contacts=list(getattr(world, "contacts", ())),
                environment_events=list(getattr(world, "environment_events", ())),
                vehicle_geometry=getattr(world, "vehicle_geometry", None),
                case=case,
                state=task.state,
                reason=task.reason,
                simulated_seconds=ex.elapsed_sim_time,
                wall_seconds=time.perf_counter() - started,
                injected_delay_seconds=injected_delay,
                collisions=collisions,
                boundary_violations=boundary,
                compute_distance=compute_distance,
                compute_ticks=compute_ticks,
                stopped_while_computing=stopped_wait,
                compute_sim_seconds=compute_sim_seconds,
                compute_wall_seconds=compute_wall_seconds,
                overrun_ticks=overrun_ticks,
                minimum_compute_speed=None if math.isinf(minimum_speed) else minimum_speed,
                runtime_samples=[asdict(s) for s in model.samples],
                events=list(task.events),
                final_pose=[ego.x, ego.y, ego.theta],
                trace=trace,
            )
        finally:
            task.worker.close()
            task.prepare_reset(ex)
            task.reset()
            close = getattr(world, "close", None)
            if close is not None:
                close()
    return report
