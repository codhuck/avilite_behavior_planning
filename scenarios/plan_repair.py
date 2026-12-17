"""Controlled whole-mission repair trials through AVLite physics and tasks.

Environment trajectories are private to the fixture. Planners receive current
range-limited simulator tracks, not the future script or camera perception.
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

from ..execution.plan_repair_task import PlanRepairTask, RepairReferenceController
from ..execution.runtime import PlanningBasicSim, PlanningSyncExecuter
from ..planning.moving_handover import ActorTrack, MotionObservation, MotionState
from ..planning.plan_repair import BehaviorPlan, RepairRequest
from ..planning.repair_motion import build_motion, geometric_check, road_geometry, route_points
from ..planning.surveyed_route import SurveyedRoutePlanner
from .compute_motion import computation_settings

CASES = ("clear", "bus_return", "closing_gap", "exit_blocked", "pedestrian", "dropout", "coupled")


class RepairScene:
    def __init__(self, case="bus_return", seed=1, bus_x=75.0):
        if case not in CASES:
            raise ValueError("Unknown repair case")
        self.case, self.seed, self.bus_x = case, seed, bus_x
        self.jitter = float(np.random.default_rng(seed).uniform(-2, 2))

    def poses(self, stamp):
        b = self.bus_x
        result = [dict(id="bus", kind="vehicle", x=b, y=0.0, vx=0.0, vy=0.0, length=8.0, width=2.0)]
        if self.case in {"bus_return", "coupled"}:
            # Enter from the curb; no teleport when the event begins.
            y = -4 + min(4.0, max(0.0, stamp - 2) * 1.5)
            result.append(
                dict(
                    id="return_blocker",
                    kind="vehicle",
                    x=b + (60 if self.case == "coupled" else 40) + self.jitter,
                    y=y,
                    vx=0.0,
                    vy=1.5 if 2 < stamp < 2 + 4 / 1.5 else 0.0,
                    length=4.5,
                    width=1.8,
                )
            )
        if self.case == "closing_gap":
            result.append(
                dict(
                    id="rival",
                    kind="vehicle",
                    x=25 + self.jitter + 4 * stamp,
                    y=3.5,
                    vx=4.0,
                    vy=0.0,
                    length=4.5,
                    width=1.8,
                )
            )
        if self.case in {"exit_blocked", "coupled"}:
            result.append(
                dict(
                    id="exit_queue",
                    kind="vehicle",
                    x=b + 100,
                    y=-30.0,
                    vx=0.0,
                    vy=0.0,
                    length=4.5,
                    width=1.8,
                )
            )
        if self.case == "pedestrian":
            y = 7 - min(12.0, max(0.0, stamp - 7))
            result.append(
                dict(
                    id="walker",
                    kind="walker",
                    x=b + 35 + self.jitter,
                    y=y,
                    vx=0.0,
                    vy=-1.0 if 7 < stamp < 19 else 0.0,
                    length=0.6,
                    width=0.6,
                )
            )
        return result

    def tracks(self, stamp, state=None):
        result = []
        for p in self.poses(stamp):
            if state is not None and math.hypot(p["x"] - state.x, p["y"] - state.y) > 120:
                continue
            result.append(
                ActorTrack(
                    p["id"],
                    box(
                        p["x"] - p["length"] / 2,
                        p["y"] - p["width"] / 2,
                        p["x"] + p["length"] / 2,
                        p["y"] + p["width"] / 2,
                    ),
                    p["vx"],
                    p["vy"],
                )
            )
        return tuple(result)


def snapshot_case(seed, *, family="train"):
    """Detached observations for proposal training; no future outcomes as inputs."""
    rng = np.random.default_rng(seed)
    bounds = {"train": (65.0, 85.0), "validation": (90.0, 105.0), "test": (110.0, 130.0)}
    low, high = bounds[family]
    bus_x = float(rng.uniform(low, high))
    behavior = BehaviorPlan(0, (1, 2, 0, 0), bus_x)
    initial = MotionState(0.0, 0.0, 0.0, 0.0, 8.0)
    active = build_motion(behavior, initial)
    now = float(rng.uniform(0.2, 4.5))
    state = active.at(now)
    tracks = [ActorTrack("bus", box(bus_x - 4, -1, bus_x + 4, 1), 0.0, 0.0)]
    kind = seed % 4
    if kind == 0:
        x, y, vx, vy = bus_x + float(rng.uniform(25, 65)), 0.0, float(rng.uniform(0, 3)), 0.0
    elif kind == 1:
        x, y, vx, vy = float(rng.uniform(25, 60)), 3.5, float(rng.uniform(1, 5)), 0.0
    elif kind == 2:
        x, y, vx, vy = behavior.exit_x, float(rng.uniform(-45, -22)), 0.0, 0.0
    else:
        x, y, vx, vy = bus_x + 30, float(rng.uniform(0, 6)), 0.0, -float(rng.uniform(0.4, 1.4))
    tracks.append(ActorTrack("observed_actor", box(x - 2, y - 0.9, x + 2, y + 0.9), vx, vy))
    observation = MotionObservation(now, "plan-repair", "map", tuple(tracks))
    drivable = road_geometry(bus_x)
    conflict = geometric_check(active, behavior, observation, drivable, now=now)
    request = RepairRequest(
        f"data-{seed}", 1, behavior, active, state, observation, conflict, lead=1.0, budget=0.4
    )
    return request, drivable


def run_trial(
    case="bus_return",
    *,
    seed=1,
    policy="dependency",
    model=None,
    bus_x=75.0,
    budget=0.4,
    lead=1.0,
    samples=24,
    calibration=None,
    scope_override=None,
    feedback_rounds=2,
    world_factory=None,
    horizon=120.0,
):
    scene = RepairScene(case, seed, bus_x)
    behavior = BehaviorPlan(0, bus_x=bus_x)
    road = road_geometry(bus_x)
    trace = []
    with computation_settings(), ExitStack() as stack:
        ego = EgoState(x=0, y=0, theta=0, velocity=8, length=4.5, width=1.8)
        pm = PerceptionModel(ego_vehicle=EgoState(x=0, y=0, theta=0, velocity=8))
        controller = RepairReferenceController(8)
        factory = PlanningBasicSim if world_factory is None else world_factory
        world = factory(
            ego,
            pm=PerceptionModel(ego_vehicle=ego),
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        if world_factory is not None:
            stack.callback(world.close)
        state = MotionState(0, ego.x, ego.y, ego.theta, ego.velocity)
        controller.active = build_motion(behavior, state)
        task = PlanRepairTask(
            controller,
            behavior,
            road,
            policy=policy,
            model=model,
            budget=budget,
            lead=lead,
            samples=samples,
            seed=seed,
            calibration=calibration,
            scope_override=scope_override,
            feedback_rounds=feedback_rounds,
        )
        stack.callback(task.close)
        path = route_points(behavior).tolist()
        route = GlobalPlan(
            path=path,
            velocity=[8.0] * len(path),
            trajectory=TrajectoryTracker(path=path, velocity=[8.0] * len(path)),
        )
        ex = PlanningSyncExecuter(
            pm,
            world=world,
            controller=controller,
            global_planner=SurveyedRoutePlanner(route=route),
            tasks=[task],
        )
        previous = Polygon(ego.get_bb_corners())
        old_tracks = {}
        collision = boundary = 0
        computing_distance = computing_sim = computing_wall = 0.0
        max_acceleration = max_lateral = max_error = 0.0
        completed = False
        step_wall = []
        rollout_started = time.perf_counter()
        for _ in range(math.ceil(horizon / 0.05)):
            start = time.perf_counter()
            now = float(ex.elapsed_sim_time)
            state = MotionState(now, ego.x, ego.y, ego.theta, max(0.0, ego.velocity))
            tracks = scene.tracks(now, state) if world_factory is None else world.tracks()
            if getattr(world, "environment_failures", []):
                break
            tracks = tuple(
                t
                for t in tracks
                if math.hypot(t.polygon.centroid.x - state.x, t.polygon.centroid.y - state.y) <= 120
            )
            if case != "dropout" or not 4 <= now < 5:
                task.observe(MotionObservation(now, "plan-repair", "map", tracks))
            x0, y0, speed0, yaw0 = ego.x, ego.y, ego.velocity, ego.theta
            busy = task.busy
            ex.step(
                sim_dt=0.05,
                control_dt=0.05,
                replan_dt=0.05,
                perception_dt=0.05,
                pace_control=False,
                pace_replan=False,
            )
            body = Polygon(ego.get_bb_corners())
            sweep = previous.union(body).convex_hull
            current_tracks = (
                scene.tracks(ex.elapsed_sim_time) if world_factory is None else world.tracks()
            )
            for track in current_tracks:
                occupied = track.polygon.union(
                    old_tracks.get(track.identity, track.polygon)
                ).convex_hull
                collision += int(sweep.intersects(occupied))
            boundary += int(not road.covers(sweep))
            previous = body
            old_tracks = {t.identity: t.polygon for t in current_tracks}
            max_acceleration = max(max_acceleration, abs(ego.velocity - speed0) / 0.05)
            dyaw = math.atan2(math.sin(ego.theta - yaw0), math.cos(ego.theta - yaw0))
            max_lateral = max(max_lateral, abs(dyaw * speed0 / 0.05))
            if not controller.braking:
                max_error = max(max_error, controller.last_tracking_error)
            elapsed = time.perf_counter() - start
            step_wall.append(elapsed)
            if busy or task.busy:
                computing_distance += math.hypot(ego.x - x0, ego.y - y0)
                computing_sim += 0.05
                time.sleep(max(0.0, 0.05 - elapsed))
                computing_wall += time.perf_counter() - start
            trace.append(
                dict(
                    time=float(ex.elapsed_sim_time),
                    x=float(ego.x),
                    y=float(ego.y),
                    yaw=float(ego.theta),
                    speed=float(ego.velocity),
                    version=task.behavior.version,
                    tokens=task.behavior.tokens,
                    computing=busy,
                    braking=controller.braking,
                    actors=[
                        dict(id=t.identity, bounds=t.polygon.bounds, vx=t.vx, vy=t.vy)
                        for t in current_tracks
                    ],
                )
            )
            if hasattr(world, "physical_state"):
                trace[-1]["physics"] = world.physical_state()
            completed = (
                math.hypot(ego.x - behavior.goal[0], ego.y - behavior.goal[1]) < 1
                and ego.velocity < 0.2
            )
            if completed or collision or boundary or getattr(world, "contacts", []):
                break
        physical_contacts = list(getattr(world, "contacts", []))
        valid = (
            collision == boundary == 0
            and not physical_contacts
            and max_acceleration <= 4.5 + 1e-5
            and max_lateral <= 4.5 + 1e-5
            and not getattr(world, "environment_failures", [])
        )
        return dict(
            case=case,
            seed=seed,
            policy=policy,
            backend="BasicSim" if world_factory is None else "CARLA",
            mission_completed=bool(completed),
            passed=bool(completed and valid),
            stopped_without_contact=bool(
                not completed
                and ego.velocity < 0.05
                and collision == boundary == 0
                and not physical_contacts
            ),
            environment_failures=list(getattr(world, "environment_failures", [])),
            contacts=collision,
            physical_contacts=physical_contacts,
            boundaries=boundary,
            peak_acceleration=max_acceleration,
            peak_lateral_acceleration=max_lateral,
            peak_tracking_error=max_error,
            sim_seconds=float(ex.elapsed_sim_time),
            computing_distance=computing_distance,
            computing_sim_seconds=computing_sim,
            computing_wall_seconds=computing_wall,
            final_tokens=task.behavior.tokens,
            rollout_wall_seconds=time.perf_counter() - rollout_started,
            step_wall_p95=float(np.quantile(step_wall, 0.95)) if step_wall else None,
            step_wall_max=max(step_wall) if step_wall else None,
            events=task.events,
            trace=trace,
        )
