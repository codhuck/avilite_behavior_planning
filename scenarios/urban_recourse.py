"""Physical route recourse at a Town10 junction using the native AVLite executor.

Candidate routes use only directed longitudinal lane edges. Actor schedules are
scenario truth; the task sees range-limited current observations, never schedules.
"""

import copy
import itertools
import math
from pathlib import Path

import networkx as nx
import numpy as np
from avlite.c10_perception.c11_perception_model import HDMap, PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import LineString

from ..execution.runtime import BehaviorStanleyController
from ..execution.urban_recourse_task import UrbanRecourseTask
from ..planning.global_planner import HDMapLaneFollowingPlanner
from ..planning.hdmap_behavior import HDMapBehaviorPlanner
from .schema import Actor, Criteria, Fault, ScenarioSpec, Signal, StopRequirement
from .urban_carla import TownCarlaPerception, UrbanCarlaScenario
from .urban_town import UrbanPerception, UrbanTownScenario, directed_lane_path, pose_at


def sliced_route(route, end, speed):
    points = np.array(route.path[:end])
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    # Reserve a tracking-response interval, as for regulatory stops. A pure
    # sqrt(2*a*d) profile assumes instantaneous acceleration tracking.
    remaining = np.maximum(0, distances[-1] - distances)
    velocities = np.minimum(
        speed, np.minimum(0.5 * remaining, np.sqrt(1.2**2 + 3 * remaining) - 1.2)
    )
    return GlobalPlan(
        path=points.tolist(),
        velocity=velocities.tolist(),
        left_boundary_d=list(route.left_boundary_d[:end]),
        right_boundary_d=list(route.right_boundary_d[:end]),
        trajectory=TrajectoryTracker(path=points, velocity=velocities),
    )


def prepare_recourse(map_path, output, *, seed=801, speed=4, case="blocked"):
    if case not in {"clear", "blocked", "both_blocked", "dropout"}:
        raise ValueError("Unknown recourse fixture")
    hdmap = HDMap.from_path(str(map_path))
    start = (95.0, -66.0)
    lane = hdmap.lane_by_uid["21_-2"]
    goal = tuple(directed_lane_path(lane)[len(directed_lane_path(lane)) // 2])
    source, _ = hdmap.find_nearest_lane_and_idx(*start)
    target, _ = hdmap.find_nearest_lane_and_idx(*goal)
    graph = nx.subgraph_view(
        hdmap.lane_network,
        filter_edge=lambda a, b: not hdmap.lane_network[a][b].get("lane_change", False),
    )
    routes, lane_paths = {}, {}
    for index, nodes in enumerate(
        itertools.islice(nx.shortest_simple_paths(graph, source.uid, target.uid), 2)
    ):
        edges = set(zip(nodes, nodes[1:]))
        road_map = copy.copy(hdmap)
        road_map.lane_network = nx.subgraph_view(
            graph, filter_edge=lambda a, b, e=edges: (a, b) in e
        )
        planner = HDMapLaneFollowingPlanner(road_map, max_velocity=speed)
        planner.set_start_goal(start, goal)
        route = planner.plan()
        if route is None or not LineString(route.path).is_simple:
            raise ValueError("Expected two simple, connected routes")
        # Stock resampling omits a fraction of the original final segment;
        # every alternative must retain precisely the same mission destination.
        route.path[-1] = goal
        name = "direct" if index == 0 else "detour"
        routes[name] = sliced_route(route, len(route.path), speed)
        lane_paths[name] = nodes
    if len(routes) != 2:
        raise ValueError("Need two route choices")
    a, b = (np.array(r.path) for r in routes.values())
    common = 0
    for p, q in zip(a, b):
        if np.linalg.norm(p - q) > 0.1:
            break
        common += 1
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    end = int(np.searchsorted(distances, distances[common - 1] - 10))
    if end < 10:
        raise ValueError("No safe shared approach before branch")
    approach = sliced_route(routes["direct"], end, speed)
    output = Path(output)
    for name, route in {**routes, "approach": approach}.items():
        route.to_file(str(output / (name + ".json")))
    actors, paths = [], []
    for name in ("direct", "detour"):
        if case == "clear" or (name == "detour" and case != "both_blocked"):
            continue
        line = LineString(routes[name].path)
        s = distances[common - 1] + 14
        x, y, yaw = pose_at(line, s)
        key = "blocker_" + name
        actors.append(Actor(id=key, kind="vehicle", x=x, y=y, heading=yaw, length=4.5, width=2))
        paths.append(dict(id=key, path=list(line.coords), initial_s=s, end_s=s))
    # One moving vehicle on a separate lane, also observed by the road pipeline.
    traffic_lane = hdmap.lane_by_uid["12_1"]
    from .urban_town import traffic_path

    path = traffic_path(hdmap, traffic_lane, np.random.default_rng(seed), minimum_length=500)
    line = LineString(path)
    x, y, yaw = pose_at(line, 8)
    actors.append(
        Actor(id="traffic_0", kind="vehicle", x=x, y=y, heading=yaw, speed=3, length=4.5, width=2)
    )
    paths.append(dict(id="traffic_0", path=path, initial_s=8, end_s=line.length - 3))
    crossings, lights, stops = {}, {}, {}
    for route in routes.values():
        behavior = HDMapBehaviorPlanner(route, PerceptionModel(map=hdmap))
        for rule in behavior.route_rules:
            feature = rule.feature
            if feature.kind.value == "crosswalk":
                crossings[feature.id] = dict(id=feature.id, polygon=feature.polygon)
            elif feature.kind.value == "traffic_light":
                lights[feature.id] = rule.route_s
            elif feature.kind.value == "stop_sign":
                stops[feature.id] = rule.route_s
    spec = ScenarioSpec(
        name=f"urban-recourse-{case}-{seed}",
        map=str(Path(map_path).resolve()),
        route=str((output / "direct.json").resolve()),
        seed=seed,
        dt=0.1,
        duration=160,
        cruise_speed=speed,
        actors=actors,
        signals=[Signal(id=key, initial="Green") for key in lights],
        stop_signs=[StopRequirement(id=key) for key in stops],
        faults=[Fault(start=5, duration=8, kind="dropout")] if case == "dropout" else [],
        criteria=Criteria(
            require_completion=case != "both_blocked",
            max_stopped_seconds=160 if case == "both_blocked" else 40,
            max_acceleration_mps2=3,
            max_deceleration_mps2=4.5,
        ),
    )
    layout = dict(
        case="recourse",
        crossings=list(crossings.values()),
        lights=lights,
        stops=stops,
        actors=paths,
        lane_paths=lane_paths,
        routes={k: str((output / (k + ".json")).resolve()) for k in routes},
        approach=str((output / "approach.json").resolve()),
        recourse_case=case,
    )
    return spec, layout


class RecoursePerception(UrbanPerception, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = super().perceive(perception_model, sensors)
        pm.agent_vehicles = [
            a
            for a in pm.agent_vehicles
            if math.hypot(a.x - pm.ego_vehicle.x, a.y - pm.ego_vehicle.y) <= 60
        ]
        return pm


class RecourseCarlaPerception(TownCarlaPerception, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        pm = super().perceive(perception_model, sensors)
        pm.agent_vehicles = [
            a
            for a in pm.agent_vehicles
            if math.hypot(a.x - pm.ego_vehicle.x, a.y - pm.ego_vehicle.y) <= 60
        ]
        return pm


class RecourseMixin:
    def create_controller(self):
        controller = BehaviorStanleyController()
        controller.ego_max_acceleration = 1.5
        controller.ego_min_acceleration = -4.0
        controller.valpha = 2.0
        controller.vbeta = 0.0
        controller.vgamma = 0.0
        self.controller = controller
        return controller

    def setup_recourse(self, layout, selector):
        self.routes = {k: GlobalPlan.from_file(v) for k, v in layout["routes"].items()}
        self.approach = GlobalPlan.from_file(layout["approach"])
        self.selector, self.mission, self.audit_selected = selector, None, None
        # Validate topology independently of the proposal's learned scores.
        for name, nodes in layout["lane_paths"].items():
            for a, b in zip(nodes, nodes[1:]):
                if not self.map.lane_network.has_edge(a, b) or self.map.lane_network[a][b].get(
                    "lane_change", False
                ):
                    raise ValueError("Route requires an unsupported lane change")
            if not self.drivable.buffer(0.15).covers(LineString(self.routes[name].path)):
                raise ValueError("Candidate leaves driving geometry")

    def execution_route(self):
        return self.approach

    def create_tasks(self, pm, coordinator):
        self.mission = UrbanRecourseTask(
            coordinator,
            self.routes,
            self.selector,
            deadline=self.spec.duration,
            approach_end=self.approach.path[-1],
            map_token="Town10HD_Opt",
        )
        return [self.mission]

    def update_audit(self, audit, executer):
        if self.mission.selected is None or self.audit_selected == self.mission.selected:
            return
        self.audit_selected = self.mission.selected
        route = self.routes[self.audit_selected]
        audit.route = LineString(route.path)
        # Reproject the regulatory audit onto the actually installed route.
        rules = HDMapBehaviorPlanner(route, PerceptionModel(map=self.map)).route_rules
        audit.lights = {
            r.feature.id: r.route_s for r in rules if r.feature.kind.value == "traffic_light"
        }
        from .stops import StopDwellAudit

        stops = {r.feature.id: r.route_s for r in rules if r.feature.kind.value == "stop_sign"}
        audit.stops = StopDwellAudit([s for s in self.spec.stop_signs if s.id in stops], stops)

    def frame_info(self, world, pm):
        return dict(
            **super().frame_info(world, pm),
            mission_phase=self.mission.phase,
            selected_route=self.mission.selected,
        )

    def runtime_info(self, world):
        return dict(
            **super().runtime_info(world),
            recourse_events=list(self.mission.events),
            selected_route=self.mission.selected,
            inference_policy=self.selector.policy,
            observation_scope="60 m simulator-state range filter, no camera inference or occlusion model",
        )

    def run(self, emit):
        try:
            result = super().run(emit)
            result["mission_completed"] = bool(
                result["metrics"]["completed"] and self.mission.selected
            )
            if self.mission.selected:
                route = self.routes[self.mission.selected]
                line = LineString(route.path)
                rules = HDMapBehaviorPlanner(route, PerceptionModel(map=self.map)).route_rules
                result["stop_lines"] = [
                    dict(id=r.feature.id, xy=list(line.interpolate(r.route_s).coords[0]))
                    for r in rules
                    if r.feature.kind.value == "stop_sign"
                ]
            return result
        finally:
            if self.mission is not None:
                self.mission.close()


class UrbanRecourseScenario(RecourseMixin, UrbanTownScenario):
    def __init__(self, spec, layout, selector):
        super().__init__(spec, layout)
        self.setup_recourse(layout, selector)

    def create_perception(self, pm, world):
        return RecoursePerception(pm, self)


class UrbanRecourseCarlaScenario(RecourseMixin, UrbanCarlaScenario):
    def __init__(self, spec, layout, selector, recording=None):
        super().__init__(spec, layout, recording)
        self.setup_recourse(layout, selector)

    def create_perception(self, pm, world):
        return RecourseCarlaPerception(pm, self, world)
