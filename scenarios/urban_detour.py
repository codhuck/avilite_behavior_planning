"""Choose a verified diversion before committing to a blocked approach."""

import copy
import math

import networkx as nx
import numpy as np
from avlite.c10_perception.c11_perception_model import PerceptionModel
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c40_execution.c43_task_strategy import TaskStrategy
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import LineString, Point
from shapely.ops import substring

from ..planning.global_planner import HDMapLaneFollowingPlanner
from ..planning.hdmap_behavior import HDMapBehaviorPlanner
from ..planning.route_blockage import RouteBlockageMonitor
from .evaluation import footprint
from .schema import Signal
from .stops import StopDwellAudit


def prepare_detour(hdmap, route, speed):
    """Exclude the chosen turn at the first fork, preserving the original endpoint."""
    graph = hdmap.lane_network
    directed = nx.subgraph_view(
        graph, filter_edge=lambda a, b: not graph[a][b].get("lane_change", False)
    )
    start, goal = route.path[0], route.path[-1]
    src, dst = [hdmap.find_nearest_lane_and_idx(*xy)[0].uid for xy in (start, goal)]
    nodes = nx.shortest_path(directed, src, dst)
    turn = next((b for a, b in zip(nodes, nodes[1:]) if directed.out_degree(a) > 1), None)
    if turn is None:
        return None
    return _candidate(hdmap, directed, start, goal, speed, turn)


def _candidate(hdmap, graph, start, goal, speed, turn=None, avoid=()):
    alternate = copy.copy(hdmap)
    excluded = set(avoid)
    if turn is not None:
        excluded.add(turn)
    alternate.lane_network = nx.subgraph_view(graph, filter_node=lambda node: node not in excluded)
    planner = HDMapLaneFollowingPlanner(alternate, max_velocity=speed)
    planner.set_start_goal(start, goal)
    candidate = planner.plan()
    if candidate is None or len(candidate.path) < 2:
        return None
    path = np.array(candidate.path, dtype=float)
    if math.dist(path[-1], goal) > 1 or math.dist(path[0], start) > 0.2:
        return None
    path[-1] = goal
    line = LineString(path)
    if not line.is_simple:
        return None
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    velocity = np.minimum(speed, np.sqrt(3 * np.maximum(0, distance[-1] - distance)))
    plan = GlobalPlan(
        path=path.tolist(),
        velocity=velocity.tolist(),
        trajectory=TrajectoryTracker(path=path.tolist(), velocity=velocity.tolist()),
        lane_path=candidate.lane_path,
        left_boundary_d=list(candidate.left_boundary_d),
        right_boundary_d=list(candidate.right_boundary_d),
    )
    rules = HDMapBehaviorPlanner(plan, PerceptionModel(map=hdmap)).route_rules
    lights = {r.feature.id: r.route_s for r in rules if r.feature.kind.value == "traffic_light"}
    stops = {r.feature.id: r.route_s for r in rules if r.feature.kind.value == "stop_sign"}
    crossings = [
        dict(id=r.feature.id, polygon=r.feature.polygon, s=r.route_s)
        for r in rules
        if r.feature.kind.value == "crosswalk"
    ]
    return dict(
        path=plan.path,
        lane_uids=[lane.uid for lane in plan.lane_path],
        velocity=plan.velocity,
        left=plan.left_boundary_d,
        right=plan.right_boundary_d,
        lights=lights,
        stops=stops,
        crossings=crossings,
        excluded_turn=turn,
    )


def _plan(data, hdmap):
    """Resolve IDs against the active map. Stock AVLite accepts lane_path only."""
    return GlobalPlan(
        path=data["path"],
        lane_path=[hdmap.lane_by_uid[uid] for uid in data["lane_uids"]],
        velocity=data["velocity"],
        trajectory=TrajectoryTracker(path=data["path"], velocity=data["velocity"]),
        left_boundary_d=data["left"],
        right_boundary_d=data["right"],
    )


def _extend_approach(hdmap, route, spec, layout, late):
    """Extend only ego's approach. Vehicles keep their original world positions."""
    graph = hdmap.lane_network
    directed = nx.subgraph_view(
        graph, filter_edge=lambda a, b: not graph[a][b].get("lane_change", False)
    )
    # The original starting lane is already inside the turn. Enter one
    # decision earlier on its unique incoming through lane.
    entry = hdmap.find_nearest_lane_and_idx(*route.path[0])[0].uid
    (incoming,) = directed.predecessors(entry)
    from .urban_town import directed_lane_path

    approach = LineString(directed_lane_path(hdmap.lane_by_uid[incoming]))
    start = approach.interpolate(1).coords[0]
    args = hdmap, directed, start, route.path[-1], spec.cruise_speed
    primary = _candidate(*args)
    turn = late["excluded_turn"]
    regular = _candidate(*args, turn)
    # Exclude the entry and the downstream continuation of the blocked
    # turn. The shortest alternative otherwise returns via that same queue.
    downstream = tuple(directed.successors(turn))
    early = _candidate(*args, entry, downstream)
    if not primary or not regular or not early:
        raise ValueError("No connected upstream Town10 diversion")
    if entry not in regular["lane_uids"] or turn not in primary["lane_uids"]:
        raise ValueError("Unexpected Town10 approach")
    if (
        set(primary["stops"]) != set(late["stops"])
        or regular["stops"].keys() != primary["stops"].keys()
    ):
        raise ValueError("Different approach STOP")
    if early["stops"] or len(primary["stops"]) != 1:
        raise ValueError("Unexpected regulatory topology on Town10 diversion")
    for branch in (primary, regular, early):
        if math.dist(start, branch["path"][0]) > 0.2:
            raise ValueError("Mismatched start point")
    line = LineString(primary["path"])
    fork = line.project(Point(approach.coords[-1]))
    if fork < 7 or LineString(early["path"]).distance(line.interpolate(fork - 4)) > 0.3:
        raise ValueError("No shared decision area before upstream fork")
    early["fork_s"] = fork
    early["excluded_reentry"] = list(downstream)
    layout.update(
        early_detour=early,
        primary_lane_uids=primary["lane_uids"],
        route_length=line.length,
        crossings=list({c["id"]: c for c in primary["crossings"]}.values()),
        stops=primary["stops"],
        lights=primary["lights"],
    )
    _include_rules(spec, layout, primary)
    _plan(primary, hdmap).to_file(spec.route)
    spec.duration = 180
    return regular


def attach_detour(spec, layout, *, upstream=False):
    from avlite.c10_perception.c11_perception_model import HDMap

    route = GlobalPlan.from_file(spec.route)
    hdmap = HDMap.from_path(spec.map)
    alt = prepare_detour(hdmap, route, spec.cruise_speed)
    if not alt or set(alt["stops"]) != set(layout["stops"]) or len(alt["stops"]) != 1:
        raise ValueError("The Town10 detour must share its approach STOP")
    if upstream:
        alt = _extend_approach(hdmap, route, spec, layout, alt)
    layout["detour"] = alt
    for branch in [alt, layout.get("early_detour")]:
        if branch:
            _include_rules(spec, layout, branch)


def _include_rules(spec, layout, alt):
    # CARLA initializes all non-scripted lights green. Expose the previously
    # unused signal to the observer and to the audit on the longer route.
    for key in alt["lights"]:
        if key not in {signal.id for signal in spec.signals}:
            spec.signals.append(Signal(id=key, initial="Green"))
    known = {c["id"] for c in layout["crossings"]}
    layout["crossings"].extend(c for c in alt["crossings"] if c["id"] not in known)


def occupied(line, start, end, ego, agents):
    """Reject overlap with the measured oriented footprint, including a long tail."""
    corridor = substring(line, start, end).buffer(ego.width / 2 + 0.4)
    for a in agents:
        body = footprint(dict(x=a.x, y=a.y, heading=a.theta, length=a.length, width=a.width))
        if corridor.intersects(body):
            return True
    return False


class AccessMonitor:
    """Confirm a single stationary footprint across both outgoing corridors."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.since = self.anchor = self.last = None

    def update(self, stamp, ego, agents, mouth, bypass):
        if self.last is not None and not 0 <= stamp - self.last <= 0.3 + 1e-9:
            self.reset()
        candidates = []
        for a in agents:
            if a.length <= 1 or abs(a.velocity) >= 0.15:
                continue
            xy = (a.x, a.y)
            distance = math.dist((ego.x, ego.y), xy)
            if distance > 65:
                continue
            if occupied(mouth, 0, mouth.length, ego, [a]) and occupied(
                bypass, 0, bypass.length, ego, [a]
            ):
                candidates.append((distance, xy))
        if not candidates:
            self.reset()
            return None
        _, xy = min(candidates)
        if self.anchor is None or math.dist(xy, self.anchor) > 1:
            self.anchor, self.since = xy, stamp
        self.last = stamp
        return xy, stamp - self.since


class DetourTask(TaskStrategy, abstract=True):
    def __init__(self, scene, coordinator):
        self.scene, self.coordinator = scene, coordinator
        alt = scene.detour
        self.route = _plan(alt, scene.map)
        self.early = getattr(scene, "early_detour", None)
        self.early_route = _plan(self.early, scene.map) if self.early else None
        self.early_line = LineString(self.early_route.path) if self.early else None
        if self.early and (
            not self.early_line.is_simple
            or not scene.drivable.buffer(0.15).covers(self.early_line)
            or math.dist(self.early_line.coords[-1], scene.route.path[-1]) > 1e-4
        ):
            raise ValueError("Invalid early diversion")
        self.selected = None
        self.mission_blocked = False
        self.access = AccessMonitor()
        self.mouth = substring(
            scene.line, min(scene.stops.values()) - 3, min(scene.stops.values()) + 25
        )
        self.bypass = substring(
            LineString(self.route.path),
            min(alt["stops"].values()) - 3,
            min(alt["stops"].values()) + 25,
        )
        self.line = LineString(self.route.path)
        if (
            not self.line.is_simple
            or not scene.drivable.buffer(0.15).covers(self.line)
            or math.dist(self.line.coords[-1], scene.route.path[-1]) > 1e-4
        ):
            raise ValueError("Invalid detour geometry or endpoint")
        self.stop = min(alt["stops"].values())
        self.installed = self.audited = False
        self.events = []
        self.clear_since = None

    def execute(self, executer, event=None):
        pass

    def record(self, now, action, **details):
        if not self.events or self.events[-1]["action"] != action:
            self.events.append(dict(time=now, action=action, **details))

    def before_replan(self, ex, sensors=None):
        if self.installed or self.mission_blocked:
            return
        scene = self.scene
        pm = ex.pm
        now = float(pm.simulation_time)
        ego = pm.ego_vehicle
        obs = getattr(pm, "environment_observation", None)
        status = scene.blockage_status
        if obs is None or obs.status != "ok" or not 0 <= now - obs.time <= 0.3:
            self.clear_since = None
            self.access.reset()
            return
        scene.gate_distance = None
        point = Point(ego.x, ego.y)
        s = self.line.project(point)
        shared = self.access.update(obs.time, ego, pm.agent_vehicles, self.mouth, self.bypass)
        if self.early and self._before_fork(ex, obs, ego, point, shared):
            return
        # Stop upstream of both route-specific projections of the sign.
        # The monitor requires five seconds of continuous stationary evidence.
        distance = self.stop - s - ego.length / 2 - 3.5
        blocked = [
            (a.x, a.y)
            for a in pm.agent_vehicles
            if a.length > 1
            and abs(a.velocity) < 0.15
            and scene.line.distance(Point(a.x, a.y)) < (a.width + ego.width) / 2
            and self.stop < scene.line.project(Point(a.x, a.y)) < self.stop + 25
        ]
        if blocked and s < self.stop - ego.length / 2:
            scene.gate_distance = max(0, distance)
        if (
            not blocked
            or status.get("state") != "reroute_required"
            or not any(math.dist(xy, status["obstacle_xy"]) <= 1 for xy in blocked)
            or abs(ego.velocity) > 0.1
            or abs(ex.world.get_ego_state().velocity) > 0.1
        ):
            self.clear_since = None
            return
        if pm.map is not scene.map or point.distance(self.line) > 0.5 or distance < -2.0:
            self.record(now, "outside_shared_approach")
            self.clear_since = None
            return
        if occupied(self.line, s, self.stop + 24, ego, pm.agent_vehicles):
            if (
                shared
                and shared[1] >= 5 - 1e-9
                and math.dist(shared[0], status["obstacle_xy"]) <= 1
            ):
                self.record(
                    now, "mission_blocked", obstacle_xy=shared[0], observed_seconds=shared[1]
                )
                self.mission_blocked = True
            else:
                self.record(now, "alternate_occupied")
            self.clear_since = None
            return
        if self.clear_since is None:
            self.clear_since = obs.time
            self.record(now, "confirm_clear")
            return
        if obs.time - self.clear_since < 0.5 - 1e-9:
            return
        self._commit(ex, now, self.route, self.line, scene.detour)

    def _before_fork(self, ex, obs, ego, point, shared):
        scene = self.scene
        station = scene.line.project(point)
        remaining = self.early["fork_s"] - station - ego.length / 2
        if remaining < 1.0:
            return False
        if not shared:
            self.clear_since = None
            return False
        now = float(ex.pm.simulation_time)
        scene.gate_distance = max(0, remaining - 4)
        self.record(now, "common_access_obstructed", obstacle_xy=shared[0], remaining=remaining)
        if (
            shared[1] < 5 - 1e-9
            or abs(ego.velocity) > 0.1
            or abs(ex.world.get_ego_state().velocity) > 0.1
            or ex.pm.map is not scene.map
            or point.distance(self.early_line) > 0.5
            or occupied(
                self.early_line,
                self.early_line.project(point),
                self.early["fork_s"] + 24,
                ego,
                ex.pm.agent_vehicles,
            )
        ):
            self.clear_since = None
            return True
        if self.clear_since is None:
            self.clear_since = obs.time
        elif obs.time - self.clear_since >= 0.5 - 1e-9:
            self._commit(ex, now, self.early_route, self.early_line, self.early)
        return True

    def _commit(self, ex, now, route, line, selected):
        scene = self.scene
        previous = ex.local_planner
        self.coordinator.request(ex, "road-rules", route)
        if (self.coordinator.last_result or {}).get(
            "status"
        ) != "selected" or previous is ex.local_planner:
            self.record(now, "handover_rejected")
            self.clear_since = None
            return
        self.selected = selected
        self.route, self.line = route, line
        self.installed = True
        scene.gate_distance = None
        scene.blockage = RouteBlockageMonitor(self.route.path)
        self.record(now, "installed")

    def update_audit(self, audit):
        if self.installed and not self.audited:
            # The switch is upstream of the single shared sign. No earned
            # dwell or violation gets transferred to a different line.
            audit.route = self.line
            audit.lights = self.selected["lights"]
            self.scene.stops = self.selected["stops"]
            self.scene.line = self.line
            audit.stops = StopDwellAudit(
                [r for r in self.scene.spec.stop_signs if r.id in self.scene.stops],
                self.scene.stops,
            )
            self.audited = True
