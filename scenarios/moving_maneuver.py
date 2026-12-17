"""Native AVLite integration trials for moving lane-transition contracts.

Surveyed straight road, geometric observations and kinematic BasicSim. This is a
moving-handover pilot, not validation of city driving or A2RL race dynamics.
"""

import math
import time
from contextlib import ExitStack

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c40_execution.c49_settings import ExecutionSettingsSchema
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import Polygon, box

from ..execution.moving_task import MovingManeuverTask, MovingReferenceController
from ..execution.runtime import PlanningBasicSim, PlanningSyncExecuter
from ..planning.moving_handover import ActorTrack, HandoverLimits, MotionObservation, MotionState
from ..planning.surveyed_route import SurveyedRoutePlanner
from .compute_motion import computation_settings

CASES = ("clear", "lane_closure", "slower_rival", "closing_gap", "pedestrian", "stale_sensor")


def observations(case, stamp, speed, seed=0):
    # Environment-only trajectories. Search receives just current geometry/velocity.
    jitter = float(np.random.default_rng(seed).uniform(-1, 1))
    if case == "lane_closure":
        return (ActorTrack("closure", box(65 + jitter, -1.8, 90, 1.4), 0, 0),)
    if case == "slower_rival":
        x = 40 + jitter + speed * 0.35 * stamp
        return (ActorTrack("rival", box(x - 2.2, -0.9, x + 2.2, 0.9), speed * 0.35, 0),)
    if case == "closing_gap":
        # Rival begins moving into the target corridor only after the initial search.
        x, y = 45 + jitter + speed * 0.15 * stamp, 6 - max(0, stamp - 2) * 1.4
        y = max(3.5, y)
        vy = -1.4 if 2 <= stamp < 2 + 2.5 / 1.4 else 0.0
        return (ActorTrack("rival", box(x - 2.2, y - 0.9, x + 2.2, y + 0.9), speed * 0.15, vy),)
    if case == "pedestrian":
        y = 8 - max(0, stamp - 2) * 1.0
        return (
            ActorTrack(
                "pedestrian",
                box(60 + jitter - 0.3, y - 0.3, 60 + jitter + 0.3, y + 0.3),
                0,
                -1.0 if stamp >= 2 else 0.0,
            ),
        )
    return ()


def run_trial(
    case="clear",
    *,
    seed=1,
    speed=8.0,
    effort="full",
    dt=0.05,
    lead=2.0,
    stress=None,
    world_factory=None,
):
    if (stress is None and (case not in CASES or not 3 <= speed <= 12)) or not 0 < dt <= 0.05:
        raise ValueError("Unsupported moving trial")
    drivable = box(-10, -2, 140, 8) if stress is None else stress.drivable
    finish = 100.0 if stress is None else stress.finish
    observe = observations if stress is None else stress.observations
    limits = HandoverLimits() if stress is None else stress.limits
    horizon = 25.0 if stress is None else stress.horizon
    events, trace = [], []
    with computation_settings(), ExitStack() as resources:
        ego = EgoState(x=0, y=0, theta=0, velocity=speed, length=4.5, width=1.8)
        pm = PerceptionModel(ego_vehicle=EgoState(x=0, y=0, theta=0, velocity=speed))
        controller = MovingReferenceController(speed)
        task = MovingManeuverTask(controller, drivable, limits=limits)
        points = [(float(x), 0.0) for x in np.linspace(0, finish + 30, 261)]
        route = GlobalPlan(
            path=points,
            velocity=[speed] * len(points),
            trajectory=TrajectoryTracker(path=points, velocity=[speed] * len(points)),
        )
        world = (PlanningBasicSim if world_factory is None else world_factory)(
            ego,
            pm=PerceptionModel(ego_vehicle=ego),
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        resources.callback(task.worker.close)
        if world_factory is not None:
            resources.callback(world.close)

            def observe(case, stamp, speed, seed):
                return world.tracks()

        ex = PlanningSyncExecuter(
            pm,
            world=world,
            controller=controller,
            global_planner=SurveyedRoutePlanner(route=route),
            tasks=[task],
        )
        task.observe(MotionObservation(0, task.world, task.frame, observe(case, 0, speed, seed)))
        task.submit(
            MotionState(0, ego.x, ego.y, ego.theta, ego.velocity),
            target_y=3.5,
            commit_x=70 if stress is None else stress.commit,
            finish_x=finish,
            effort=effort,
            lead_seconds=lead,
        )
        started = time.perf_counter()
        pending_sim = pending_wall = compute_distance = 0.0
        overruns = contacts = boundaries = 0
        max_error = max_steering_rate = 0.0
        reached = False
        minimum_gap = math.inf
        peak_speed = float(ego.velocity)
        peak_acceleration = peak_lateral_acceleration = 0.0
        previous_polygon = Polygon(ego.get_bb_corners())
        previous_tracks = observe(case, 0, speed, seed)
        try:
            for _ in range(math.ceil(horizon / dt)):
                tick_start = time.perf_counter()
                now = float(ex.elapsed_sim_time)
                tracks = observe(case, now, speed, seed)
                if case != "stale_sensor" or now < 2:
                    task.observe(MotionObservation(now, task.world, task.frame, tracks))
                busy = task.worker.busy
                x0, y0, steering0 = ego.x, ego.y, controller.steering
                v0, yaw0 = ego.velocity, ego.theta
                ex.step(
                    sim_dt=dt,
                    control_dt=dt,
                    replan_dt=dt,
                    perception_dt=dt,
                    pace_control=False,
                    pace_replan=False,
                )
                peak_speed = max(peak_speed, float(ego.velocity))
                peak_acceleration = max(peak_acceleration, abs(ego.velocity - v0) / dt)
                dyaw = math.atan2(math.sin(ego.theta - yaw0), math.cos(ego.theta - yaw0))
                peak_lateral_acceleration = max(peak_lateral_acceleration, abs(v0 * dyaw / dt))
                body = Polygon(ego.get_bb_corners())
                sweep = body.union(previous_polygon).convex_hull
                next_tracks = observe(case, ex.elapsed_sim_time, speed, seed)
                old = {p.identity: p.polygon for p in previous_tracks}
                for actor in next_tracks:
                    area = actor.polygon.union(old.get(actor.identity, actor.polygon)).convex_hull
                    contacts += int(sweep.intersects(area))
                    minimum_gap = min(minimum_gap, body.distance(actor.polygon))
                boundaries += int(not drivable.covers(sweep))
                if task.state == "EXECUTING":
                    max_error = max(max_error, controller.last_tracking_error)
                max_steering_rate = max(
                    max_steering_rate, abs(controller.steering - steering0) / dt
                )
                reached |= ego.x >= finish - max(4, speed * 0.5) and abs(ego.y - 3.5) < 0.5
                if busy or task.worker.busy:
                    compute_distance += math.hypot(ego.x - x0, ego.y - y0)
                    elapsed = time.perf_counter() - tick_start
                    overruns += int(elapsed > dt)
                    time.sleep(max(0.0, dt - elapsed))
                    pending_sim += dt
                    pending_wall += time.perf_counter() - tick_start
                trace.append(
                    dict(
                        time=float(ex.elapsed_sim_time),
                        x=float(ego.x),
                        y=float(ego.y),
                        yaw=float(ego.theta),
                        speed=float(ego.velocity),
                        state=task.state,
                        steering=controller.steering,
                        computing=busy,
                        actors=[
                            dict(identity=p.identity, bounds=p.polygon.bounds) for p in next_tracks
                        ],
                    )
                )
                previous_polygon, previous_tracks = body, next_tracks
                if getattr(world, "contacts", []):
                    contacts = max(contacts, len(world.contacts))
                if contacts or boundaries:
                    task.cancel("physical_violation", float(ex.elapsed_sim_time))
                    break
                if getattr(world, "environment_failures", []):
                    task.cancel("invalid_environment_actor", float(ex.elapsed_sim_time))
                    break
                if task.state == "STOPPED":
                    break
            if task.state != "STOPPED" and not (
                contacts or boundaries or getattr(world, "environment_failures", [])
            ):
                task.cancel("rollout_limit", float(ex.elapsed_sim_time))
            events = list(task.events)
            return dict(
                case=case,
                seed=seed,
                speed=speed,
                effort=effort,
                lead_seconds=lead,
                backend=("PlanningBasicSim" if world_factory is None else "CARLA")
                + "/PlanningSyncExecuter",
                stress=stress is not None,
                peak_speed=peak_speed,
                peak_acceleration=peak_acceleration,
                peak_lateral_acceleration=peak_lateral_acceleration,
                motion_limit_exceeded=bool(
                    peak_acceleration > limits.acceleration
                    or peak_lateral_acceleration > limits.lateral_acceleration
                ),
                minimum_gap=None if math.isinf(minimum_gap) else minimum_gap,
                physical_contacts=list(getattr(world, "contacts", [])),
                environment_failures=list(getattr(world, "environment_failures", [])),
                initial_speed=next(e["speed"] for e in events if e["event"] == "dispatch"),
                actor_count=max((len(row["actors"]) for row in trace), default=0),
                observations="simulator_geometry",
                selector="finite_geometric_search",
                neural=False,
                route_completed=bool(
                    reached
                    and task.state == "STOPPED"
                    and task.reason == "reference_complete"
                    and not contacts
                    and not boundaries
                ),
                success=bool(
                    (
                        stress is None
                        or (
                            peak_acceleration <= limits.acceleration
                            and peak_lateral_acceleration <= limits.lateral_acceleration
                        )
                    )
                    and reached
                    and task.state == "STOPPED"
                    and task.reason == "reference_complete"
                    and not contacts
                    and not boundaries
                ),
                state=task.state,
                reason=task.reason,
                contacts=contacts,
                boundary_violations=boundaries,
                max_tracking_error=max_error,
                max_steering_rate=max_steering_rate,
                wall_seconds=time.perf_counter() - started,
                sim_seconds=float(ex.elapsed_sim_time),
                compute_distance=compute_distance,
                pending_sim_seconds=pending_sim,
                pending_wall_seconds=pending_wall,
                overrun_ticks=overruns,
                events=events,
                trace=trace,
            )
        finally:
            task.worker.close()
