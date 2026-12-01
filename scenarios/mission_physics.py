"""Small surveyed shuttle layouts executed by AVLite's BasicSim stack.

This backend deliberately uses geometric, range-limited simulated observations.
It does not claim camera perception. Hidden obstacle schedules stay in the world;
the policy receives only task reports and public layout geometry.
"""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentState, EgoState, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan, LocalPlan
from avlite.c20_planning.c23_local_planning_strategy import LocalPlanningStrategy
from avlite.c40_execution.c43_task_strategy import TaskStrategy
from avlite.c40_execution.c49_settings import ExecutionSettings, ExecutionSettingsSchema
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import Polygon

from ..execution.recovery_mission import MissionExecutionPort
from ..execution.runtime import PlanningBasicSim, PlanningSyncExecuter
from ..missions.grounding import MissionState, route_operations
from ..parking.planner import ParkingController, angle_error
from ..planning.surveyed_route import SurveyedRoutePlanner


@dataclass(frozen=True)
class ShuttleLayout:
    name: str
    stretch: float = 1.0
    lateral: float = 1.0
    yaw: float = 0.0
    origin: tuple = (0.0, 0.0)
    branch_b: float = 40.0
    branch_c: float = 60.0

    def __post_init__(self):
        if len(self.origin) != 2:
            raise ValueError("Layout origin must have two coordinates")
        if not self.name or not 0.9 <= self.stretch <= 1.5 or not 0.8 <= self.lateral <= 1.2:
            raise ValueError("Unsupported surveyed layout scale")
        if not np.isfinite([self.yaw, *self.origin, self.branch_b, self.branch_c]).all():
            raise ValueError("Nonfinite layout")
        if not 36 <= self.branch_b <= 43 or not 58 <= self.branch_c <= 64:
            raise ValueError("Branches outside surveyed layout limits")

    def world(self, xy):
        x, y = xy[0] * self.stretch, xy[1] * self.lateral
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.origin[0] + c * x - s * y, self.origin[1] + s * x + c * y

    def local(self, xy):
        x, y = xy[0] - self.origin[0], xy[1] - self.origin[1]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * x + s * y) / self.stretch, (-s * x + c * y) / self.lateral

    @property
    def sites(self):
        return {
            "G": (12, 4),
            "A": (24, 8),
            "B": (self.branch_b, 4),
            "C": (self.branch_c, -6),
            "N": (70, 6),
            "F": (100, -6),
        }

    @property
    def approaches(self):
        return {"A": (0, 0), "B": (0, 0), "C": (46, 0), "N": (54, 0), "F": (84, 0)}

    def region(self, name):
        x, y = self.sites[name]
        # Body-sized stopping/parking region, in world metres after transform.
        return Polygon(
            [
                self.world((x + dx / self.stretch, y + dy / self.lateral))
                for dx, dy in ((-3.2, -1.6), (3.2, -1.6), (3.2, 1.6), (-3.2, 1.6))
            ]
        )

    @property
    def area(self):
        return Polygon([self.world(p) for p in ((-9, -13), (110, -13), (110, 15), (-9, 15))])

    def resources(self, drop, park):
        return tuple((["G"] if drop in {"A", "B"} else []) + [drop, park])


@dataclass(frozen=True)
class ShuttleEpisode:
    """Simulator configuration. Never an argument to a policy/model method."""

    layout: ShuttleLayout
    seed: int
    blocked_until: tuple  # (resource, release simulation time); -1 means permanent.

    def __post_init__(self):
        if not isinstance(self.layout, ShuttleLayout) or type(self.seed) is not int:
            raise ValueError("Episode needs a surveyed layout and integer seed")
        seen = set()
        for resource, release in self.blocked_until:
            if resource not in self.layout.sites or resource in seen:
                raise ValueError("Unknown or duplicate blocked resource")
            if not math.isfinite(release) or (release < 0 and release != -1):
                raise ValueError("Release time must be nonnegative or -1 for permanent")
            seen.add(resource)

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


class ShuttlePathPlanner(LocalPlanningStrategy, abstract=True):
    """Low-speed tracking of surveyed monotone paths, with physical standstill."""

    def __init__(self, route, pm):
        super().__init__(route, pm)
        self.poses = None
        self.state = "IDLE"
        self._plan = LocalPlan()
        self.progress = 0
        self.hazards = ()

    def set_path(self, points, layout):
        if abs(self.pm.ego_vehicle.velocity) > 0.02:
            raise ValueError("Path replacement requires standstill")
        start = layout.local((self.pm.ego_vehicle.x, self.pm.ego_vehicle.y))
        nodes = [start, *points]
        poses = []
        for a, b in zip(nodes, nodes[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if abs(dx) < 0.25 and abs(dy) < 0.25:
                continue
            if dx < 4:
                raise ValueError("Destination is behind the one-way approach or too close to turn")
            for t in np.linspace(0, 1, max(2, int(dx * layout.stretch / 0.15))):
                y = a[1] + dy * (3 * t * t - 2 * t * t * t)
                slope = dy * 6 * t * (1 - t) * layout.lateral / (dx * layout.stretch)
                curvature = abs(dy * (6 - 12 * t) * layout.lateral / (dx * layout.stretch) ** 2)
                if curvature / (1 + slope * slope) ** 1.5 > math.tan(0.55) / 2.5:
                    raise ValueError("Surveyed turn exceeds steering limit")
                xw, yw = layout.world((a[0] + dx * t, y))
                poses.append((xw, yw, layout.yaw + math.atan(slope)))
        self.poses = np.asarray(poses) if poses else None
        self.progress = 0
        self.state = "DRIVING" if poses else "ARRIVED"

    def replan(self, perception_model=None, sensors=None):
        ego = self.pm.ego_vehicle
        target = 0.0
        if self.poses is not None:
            distance = np.linalg.norm(self.poses[:, :2] - [ego.x, ego.y], axis=1)
            self.progress = max(self.progress, int(np.argmin(distance)))
            left = float(distance[-1])
            if left < 0.12:
                self.state = "ARRIVED" if abs(ego.velocity) <= 0.02 else "STOPPING"
            elif self.state == "DRIVING":
                target = min(2.0, left * 0.8)
                # Brake before a sensed hazard. The independent evaluator checks
                # body collisions against world truth after each physics tick.
                horizon = 3.5 + ego.velocity**2 / 3
                end = min(len(self.poses), self.progress + int(horizon / 0.15) + 1)
                if any(
                    Polygon(
                        AgentState(
                            x=x, y=y, theta=yaw, length=ego.length, width=ego.width
                        ).get_bb_corners()
                    )
                    .buffer(0.2)
                    .intersects(p)
                    for x, y, yaw in self.poses[self.progress : end : 3]
                    for p in self.hazards
                ):
                    target = 0.0
                    if abs(ego.velocity) <= 0.02:
                        self.state = "OBSTRUCTED"
        poses = self.poses
        if poses is None:
            poses = np.array([[ego.x, ego.y, ego.theta], [ego.x + 0.01, ego.y, ego.theta]])
        self._plan = LocalPlan(path=[tuple(p[:2]) for p in poses], velocity=[target] * len(poses))
        self._plan.parking_poses = poses
        self._plan.parking_direction = 1
        self._plan.parking_progress = self.progress
        return self._plan

    def get_local_plan(self):
        return self._plan


class ShuttleSkillTask(TaskStrategy, abstract=True):
    """A drive/inspect/service sequence owned by AVLite's TaskRunner."""

    def __init__(self, scene):
        self.scene = scene
        self.queue = []
        self.active = None
        self.status = "IDLE"
        self.events = []
        self.failure = None
        self.deadline = math.inf

    def launch(self, ex, operations, deadline):
        if self.active is not None or abs(ex.world.get_ego_state().velocity) > 0.02:
            raise ValueError("Finish/cancel the current skill at standstill")
        self.queue = list(operations)
        self.status, self.failure = "RUNNING", None
        self.deadline = deadline
        ex.hold_motion(self, "mission_dispatch")

    def before_step(self, ex, *, tasks_enabled=True):
        if not tasks_enabled and self.status == "RUNNING":
            self.finish(ex, "CANCELLED", "tasks_disabled")
        if self.status == "RUNNING" and ex.elapsed_sim_time > self.deadline + 1e-8:
            self.finish(ex, "FAILED", "deadline")

    def finish(self, ex, status, reason=None):
        ex.hold_motion(self, reason or status)
        self.status, self.failure = status, reason
        self.queue = []
        self.active = None

    def execute(self, ex, event=None):
        if self.status != "RUNNING":
            return
        if self.active is None:
            if not self.queue:
                self.finish(ex, "COMPLETE")
                return
            self.active = self.queue.pop(0)
            self.since = ex.elapsed_sim_time
            if self.active[0] == "drive":
                try:
                    ex.local_planner.set_path(self.active[1], self.scene.layout)
                    ex.controller.reset()
                    ex.release_motion(self)
                    ex.invalidate_planning()
                except ValueError as error:
                    self.finish(ex, "FAILED", "unreachable:" + str(error))
                    return
        kind, value = self.active
        if kind == "drive":
            if ex.local_planner.state == "OBSTRUCTED":
                self.finish(ex, "FAILED", "observed_path_obstruction")
            elif ex.local_planner.state == "ARRIVED":
                ex.hold_motion(self, "waypoint_verified")
                self.active = None
        elif kind == "inspect":
            ex.hold_motion(self, "observing_target")
            if ex.elapsed_sim_time - self.since >= 0.5:
                result = self.scene.observe(value)
                self.events.append(
                    dict(
                        time=ex.elapsed_sim_time,
                        event="inspection",
                        resources=list(value),
                        result=result,
                    )
                )
                if result != "free":
                    self.finish(ex, "FAILED", "unavailable" if result == "occupied" else "unknown")
                else:
                    self.active = None
        elif kind == "wait":
            ex.hold_motion(self, "waiting")
            if ex.elapsed_sim_time - self.since >= value:
                self.active = None
        elif kind == "service":
            ex.hold_motion(self, "verifying_service")
            poses = (ex.pm.ego_vehicle, ex.world.get_ego_state())
            area = self.scene.layout.region(value)
            valid = all(
                abs(p.velocity) <= 0.02
                and area.covers(Polygon(p.get_bb_corners()))
                and abs(angle_error(p.theta - self.scene.layout.yaw)) < math.radians(5)
                for p in poses
            )
            if not valid:
                self.finish(ex, "FAILED", "service_pose_invalid")
            elif ex.elapsed_sim_time - self.since >= 1.0:
                self.events.append(dict(time=ex.elapsed_sim_time, event="service", target=value))
                if value in {"A", "B", "C"}:
                    self.scene.drop = value
                else:
                    self.scene.park = value
                self.active = None
        else:
            self.finish(ex, "FAILED", "unknown_operation")


@contextmanager
def shuttle_settings():
    saved = ExecutionSettings.model_dump()
    try:
        ExecutionSettings.c41_world_stack_capabilities = ["LOCALIZATION"]
        ExecutionSettings.c41_world_capabilities = None
        yield
    finally:
        for key, value in saved.items():
            setattr(ExecutionSettings, key, value)


class ShuttleSimulation:
    """Fresh world per branch; checkpoint restoration is deterministic prefix replay."""

    def __init__(self, episode):
        self.layout = episode.layout
        self._episode = episode
        self.drop = self.park = None
        self.trace = []
        self.collisions = self.boundary_violations = 0
        self._settings = shuttle_settings()
        self._settings.__enter__()
        x, y = self.layout.world((-6, 0))
        ego = EgoState(x=x, y=y, theta=self.layout.yaw)
        pm = PerceptionModel(ego_vehicle=EgoState(x=x, y=y, theta=self.layout.yaw))
        path = [self.layout.world((v, 0)) for v in np.linspace(-6, 108, 600)]
        route = GlobalPlan(
            path=path,
            velocity=[1.0] * len(path),
            start_point=path[0],
            goal_point=path[-1],
            trajectory=TrajectoryTracker(path=path, velocity=[1.0] * len(path)),
        )
        controller = ParkingController()
        world = PlanningBasicSim(
            ego,
            pm=PerceptionModel(ego_vehicle=ego),
            controller=controller,
            setting=ExecutionSettingsSchema(c46_npc_control=False),
        )
        planner = ShuttlePathPlanner(route, pm)
        self.task = ShuttleSkillTask(self)
        self.ex = PlanningSyncExecuter(
            pm,
            world=world,
            controller=controller,
            global_planner=SurveyedRoutePlanner(route=route),
            local_planner=planner,
            tasks=[self.task],
        )
        self.ex.hold_motion(self.task, "initial_hold")
        self._update_world()

    def _update_world(self):
        now = self.ex.elapsed_sim_time
        agents = []
        for resource, until in self._episode.blocked_until:
            if until < 0 or now < until:
                x, y = self.layout.world(self.layout.sites[resource])
                agents.append(AgentState(x=x, y=y, theta=self.layout.yaw))
        self.ex.world.pm.agent_vehicles = agents
        ego = self.ex.world.get_ego_state()
        self.ex.local_planner.hazards = tuple(
            Polygon(a.get_bb_corners())
            for a in agents
            if math.hypot(a.x - ego.x, a.y - ego.y) <= 45
        )

    def observe(self, resources):
        ego = self.ex.world.get_ego_state()
        areas = [self.layout.region(name) for name in resources]
        if any(math.hypot(p.centroid.x - ego.x, p.centroid.y - ego.y) > 45 for p in areas):
            return "unknown"
        # An explicit geometric simulator observation; no condition label escapes.
        occupied = self.ex.local_planner.hazards
        return "occupied" if any(a.intersects(p) for a in areas for p in occupied) else "free"

    def tick(self):
        self._update_world()
        self.ex.step(sim_dt=0.1, control_dt=0.1, replan_dt=0.1, perception_dt=0.1)
        ego = self.ex.world.get_ego_state()
        body = Polygon(ego.get_bb_corners())
        self.collisions += int(
            any(
                body.intersects(Polygon(a.get_bb_corners()))
                for a in self.ex.world.pm.agent_vehicles
            )
        )
        self.boundary_violations += int(not self.layout.area.covers(body))
        self.trace.append(
            dict(
                time=round(self.ex.elapsed_sim_time, 6),
                x=float(ego.x),
                y=float(ego.y),
                yaw=float(ego.theta),
                speed=float(ego.velocity),
            )
        )
        if self.collisions or self.boundary_violations:
            self.task.finish(self.ex, "FAILED", "physical_safety_violation")

    def run_operations(self, operations, deadline):
        self.task.launch(self.ex, operations, deadline)
        for _ in range(max(1, int((deadline - self.ex.elapsed_sim_time) / 0.1) + 30)):
            self.tick()
            if (
                self.task.status != "RUNNING"
                and abs(self.ex.world.get_ego_state().velocity) <= 0.02
            ):
                break
        return self.task.status

    def checkpoint(self):
        self.run_operations([("drive", [(0, 0)]), ("inspect", ("G", "A"))], 30)
        if self.task.failure != "unavailable":
            raise ValueError("Checkpoint requires the observed failed primary attempt")
        self.checkpoint_time = self.ex.elapsed_sim_time
        digest = self.fingerprint()
        self.checkpoint_digest = digest
        self.task.events = []
        return digest

    def fingerprint(self):
        # Include dynamic/controller state and prefix trace, not only a pose.
        state = dict(
            episode=self._episode.digest,
            trace=self.trace,
            events=self.task.events,
            controller={
                k: getattr(self.ex.controller, k)
                for k in ("_integral", "_last_speed", "cte_steer", "cte_velocity")
            },
            progress=self.ex.local_planner.progress,
            holds=sorted(self.ex.motion_holds.values()),
            drop=self.drop,
            park=self.park,
        )
        digest = hashlib.sha256(
            json.dumps(state, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return digest

    def operations(self, drop, park, wait=0.0):
        return route_operations(self.layout, self.drop, drop, park, wait)

    def observed_state(self, drop_period="early"):
        ego = self.ex.pm.ego_vehicle
        return MissionState(
            self.layout.local((ego.x, ego.y)),
            float(self.ex.elapsed_sim_time),
            self.checkpoint_time,
            self.drop,
            self.park,
            drop_period,
        )

    def continue_mission(self, drop, park, wait=0.0, deadline=250.0):
        began = self.ex.elapsed_sim_time
        start_event = len(self.task.events)
        status = self.run_operations(self.operations(drop, park, wait), deadline)
        return dict(
            success=status == "COMPLETE" and self.drop == drop and self.park == park,
            reason=self.task.failure,
            elapsed=self.ex.elapsed_sim_time - began,
            finish_time=self.ex.elapsed_sim_time,
            events=self.task.events[start_event:],
            drop=self.drop,
            park=self.park,
            pose=list(self.layout.local((self.ex.ego_state.x, self.ex.ego_state.y))),
            collisions=self.collisions,
            boundary_violations=self.boundary_violations,
        )

    def close(self):
        self.ex.stop()
        self._settings.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ShuttleMissionPort(MissionExecutionPort):
    """Nonblocking adapter; the physical skill task stays on the same executor."""

    def __init__(self, simulation):
        self.simulation = simulation
        self.pending = None
        self.drop_period = "early"

    @property
    def layout(self):
        return self.simulation.layout

    def state(self):
        return self.simulation.observed_state(self.drop_period)

    def start(self, candidate, deadline, request_id):
        if self.pending is not None:
            raise ValueError("An unconsumed skill result still owns this adapter")
        sim = self.simulation
        self.began = sim.ex.elapsed_sim_time
        self.start_event = len(sim.task.events)
        self.previous_drop = sim.drop
        self.pending = candidate
        self.request_id = request_id
        sim.task.launch(
            sim.ex, sim.operations(candidate.drop, candidate.park, candidate.wait), deadline
        )

    def poll(self):
        sim = self.simulation
        if self.pending is None or sim.task.status == "RUNNING":
            return None
        if abs(sim.ex.world.get_ego_state().velocity) > 0.02:
            return None
        candidate = self.pending
        if sim.drop and self.previous_drop is None:
            self.drop_period = candidate.key.split(":")[-1]
        result = dict(
            request_id=self.request_id,
            success=sim.task.status == "COMPLETE"
            and sim.drop == candidate.drop
            and sim.park == candidate.park,
            reason=sim.task.failure,
            elapsed=sim.ex.elapsed_sim_time - self.began,
            finish_time=sim.ex.elapsed_sim_time,
            events=sim.task.events[self.start_event :],
            drop=sim.drop,
            park=sim.park,
            pose=list(self.state().pose),
            collisions=sim.collisions,
            boundary_violations=sim.boundary_violations,
        )
        self.pending = None
        return result

    def cancel(self):
        self.simulation.task.finish(self.simulation.ex, "CANCELLED", "mission_cancelled")
        self.pending = None
