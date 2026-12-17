"""Town10HD urban fixtures using native AVLite BasicSim and map lane geometry.

Kinematic actor paths and explicit synthetic visibility; not CARLA physics or
camera perception. Kept separate from the straight-road scenario adapter.
"""

import math
from pathlib import Path

import numpy as np
from avlite.c10_perception.c11_perception_model import HDMap
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c50_common.c54_trajectory_tracker import TrajectoryTracker
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from ..planning.global_planner import HDMapLaneFollowingPlanner
from ..planning.hdmap_behavior import HDMapBehaviorPlanner
from .basicsim import BasicSimScenario, ScriptedScenarioPerception
from .evaluation import footprint
from .schema import Actor, Criteria, Fault, ScenarioSpec, Signal, SignalChange, StopRequirement

CASES = (
    "junction_crossflow",
    "crosswalk_crowd",
    "occluded_crosswalk",
    "stopped_bus",
    "queue_spillback",
    "signal_and_dropout",
)


def pose_at(line, distance):
    s = float(np.clip(distance, 0, line.length))
    point = line.interpolate(s)
    a, b = line.interpolate(max(0, s - 0.25)), line.interpolate(min(line.length, s + 0.25))
    return point.x, point.y, math.atan2(b.y - a.y, b.x - a.x)


def directed_lane_path(lane):
    points = lane.center_line.T
    return points if int(lane.id) < 0 else points[::-1]


def traffic_path(hdmap, lane, rng, minimum_length=650):
    """Follow longitudinal graph edges; never park at an intermediate lane end."""
    points = list(directed_lane_path(lane))
    length = LineString(points).length
    for _ in range(100):
        if length >= minimum_length:
            return points
        choices = []
        for uid in hdmap.lane_network.successors(lane.uid):
            if hdmap.lane_network[lane.uid][uid].get("lane_change", False):
                continue
            nxt = hdmap.lane_by_uid[uid]
            path = directed_lane_path(nxt)
            if nxt.type == "driving" and len(path) > 1:
                gap = np.linalg.norm(np.asarray(points[-1]) - path[0])
                if gap < 2:
                    choices.append(nxt)
        if not choices:
            return None
        choices.sort(key=lambda item: str(item.uid))
        lane = choices[int(rng.integers(len(choices)))]
        for point in directed_lane_path(lane):
            segment = np.linalg.norm(point - points[-1])
            if segment > 1e-6:
                points.append(point)
                length += segment
    return None


class UrbanPerception(ScriptedScenarioPerception):
    def __init__(self, pm, scene):
        super().__init__(pm, scene.spec, scene.crossings)
        self.scene = scene

    def sample(self, stamp):
        return stamp, self.scene.actors_at(stamp)

    def perceive(self, perception_model=None, sensors=None):
        from dataclasses import replace

        from ..perception.environment import CrossingOccupancy

        pm = super().perceive(perception_model, sensors)
        if self.scene.spec.name.startswith("occluded_crosswalk"):
            area = self.scene.crossings[self.scene.target_crossing]
            ego = Point(pm.ego_vehicle.x, pm.ego_vehicle.y)
            if ego.distance(area) > 18:
                observation = pm.environment_observation
                pm.environment_observation = replace(
                    observation,
                    markers=tuple(
                        replace(m, occupied=None)
                        if isinstance(m, CrossingOccupancy)
                        and m.map_ref == self.scene.target_crossing
                        else m
                        for m in observation.markers
                    ),
                )
                # Hidden pedestrians are not supplied through the general agent channel.
                pm.agent_vehicles = [a for a in pm.agent_vehicles if a.length > 1]
        return pm


class UrbanTownScenario(BasicSimScenario):
    def __init__(self, spec, layout):
        self.spec = spec
        self.map = HDMap.from_path(spec.map)
        self.route = GlobalPlan.from_file(spec.route)
        # AVLite 0.6.7 omits lane identifiers when saving a route.
        if layout.get("primary_lane_uids"):
            self.route.lane_path = [
                self.map.lane_by_uid[uid] for uid in layout["primary_lane_uids"]
            ]
        self.line = LineString(self.route.path)
        if not self.line.is_simple or self.line.length < 30:
            raise ValueError("Urban route must be simple and nontrivial")
        self.crossings = {p["id"]: Polygon(p["polygon"]) for p in layout["crossings"]}
        self.target_crossing = layout.get("target_crossing")
        self.lights, self.stops = layout["lights"], layout["stops"]
        self.paths = {
            p["id"]: (LineString(p["path"]), p["initial_s"], p["end_s"]) for p in layout["actors"]
        }
        self.drivable = unary_union(
            [
                LineString(lane.center_line.T).buffer(lane.width / 2, cap_style=2)
                for lane in self.map.lanes
                if lane.type == "driving" and lane.width > 0 and len(lane.center_line.T) > 1
            ]
        )
        if self.drivable.is_empty:
            raise ValueError("No driving geometry")
        if not self.drivable.buffer(0.15).covers(self.line):
            raise ValueError("Route leaves parsed driving geometry")

    def actors_at(self, stamp):
        result = []
        for actor in self.spec.actors:
            line, initial, end = self.paths[actor.id]
            distance = min(end, initial + actor.speed * max(0, stamp - actor.start_time))
            x, y, heading = pose_at(line, distance)
            result.append(
                dict(
                    id=actor.id,
                    kind=actor.kind,
                    x=x,
                    y=y,
                    heading=heading,
                    speed=actor.speed if stamp >= actor.start_time and distance < end else 0,
                    length=actor.length,
                    width=actor.width,
                )
            )
        return result

    def truth(self, world, now):
        return self.actors_at(now)

    def create_perception(self, pm, world):
        return UrbanPerception(pm, self)

    def runtime_info(self, world):
        return dict(
            scope="Town10HD lane geometry; native AVLite BasicSim; scripted lane actors and synthetic visibility; not CARLA physics",
            replay_mode="exact",
        )


def prepare(map_path, output, case, seed, speed, *, clear_branch=False):
    """Resolve map-derived route, crossing polygons and actor paths before running."""
    from avlite.c10_perception.c11_perception_model import PerceptionModel

    if case not in CASES:
        raise ValueError(case)
    output = Path(output)
    hdmap = HDMap.from_path(map_path)
    planner = HDMapLaneFollowingPlanner(hdmap, max_velocity=speed)
    planner.set_start_goal((95.0, -66.0), (42.0, -25.0))
    route = planner.plan()
    points = np.array(route.path)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    points = points[distances <= 155]
    distances = distances[: len(points)]
    velocity = np.minimum(speed, np.sqrt(3 * np.maximum(0, distances[-1] - distances)))
    original = route
    route = GlobalPlan(
        left_boundary_d=list(original.left_boundary_d[: len(points)]),
        right_boundary_d=list(original.right_boundary_d[: len(points)]),
        path=points.tolist(),
        velocity=velocity.tolist(),
        trajectory=TrajectoryTracker(path=points.tolist(), velocity=velocity.tolist()),
    )
    route_path = output / "route.json"
    route.to_file(str(route_path))
    line = LineString(route.path)
    behavior = HDMapBehaviorPlanner(route, PerceptionModel(map=hdmap))
    rules = behavior.route_rules
    crossings = [
        dict(id=r.feature.id, polygon=r.feature.polygon, s=r.route_s)
        for r in rules
        if r.feature.kind.value == "crosswalk"
    ]
    if not crossings:
        raise ValueError("Route has no interior crossing")
    # Distinct same-ID references must not silently produce conflicting geometry.
    crossings = list({p["id"]: p for p in crossings}.values())
    interior = [p for p in crossings if 10 < p["s"] < line.length - 10]
    if not interior:
        raise ValueError("Route has no interior crossing")
    target = interior[0]
    lights = {r.feature.id: r.route_s for r in rules if r.feature.kind.value == "traffic_light"}
    stops = {r.feature.id: r.route_s for r in rules if r.feature.kind.value == "stop_sign"}
    rng = np.random.default_rng(seed)
    actors, paths = [], []

    def add(identity, kind, path, s=0.0, velocity=4.0, start=0.0, end=None, length=4.5, width=1.8):
        lane = LineString(path)
        x, y, heading = pose_at(lane, s)
        actors.append(
            Actor(
                id=identity,
                kind=kind,
                x=x,
                y=y,
                heading=heading,
                speed=velocity,
                start_time=start,
                length=length,
                width=width,
            )
        )
        paths.append(
            dict(
                id=identity,
                path=list(lane.coords),
                initial_s=s,
                end_s=lane.length if end is None else end,
            )
        )

    # Cars on real nearby lane centerlines, excluding the ego lane at the start.
    candidates = []
    for lane in hdmap.lanes:
        path = directed_lane_path(lane)
        if lane.type != "driving" or len(path) < 2:
            continue
        lane_line = LineString(path)
        if lane_line.length < 18 or lane_line.distance(line) > 35:
            continue
        s = min(lane_line.length - 5, 5 + float(rng.uniform(0, 5)))
        point = lane_line.interpolate(s)
        # Positive control: spawn background traffic outside the junction so
        # the two initial queues cannot lock each other before the first tick.
        if clear_branch and point.distance(line.interpolate(target["s"])) < 22:
            continue
        if point.distance(Point(line.coords[0])) < 12 or point.distance(line) < 2.5:
            continue
        if any(point.distance(Point(a.x, a.y)) < 8 for a in actors):
            continue
        candidates.append((lane_line.distance(line), str(lane.uid), lane, s))
    for _, uid, lane, s in sorted(candidates, key=lambda x: (x[0], x[1])):
        path = directed_lane_path(lane)
        point = LineString(path).interpolate(s)
        if any(point.distance(Point(a.x, a.y)) < 8 for a in actors):
            continue
        path = traffic_path(hdmap, lane, rng)
        if path is None:
            continue
        add(f"traffic_{len(actors)}", "vehicle", path, s, velocity=float(rng.uniform(3, 7)))
        if len(actors) == 10:
            break
    if len(actors) < 6:
        raise ValueError("Insufficient distinct traffic spawns")
    if case in {"crosswalk_crowd", "occluded_crosswalk", "signal_and_dropout"}:
        center_s = target["s"] + 1
        x, y, yaw = pose_at(line, center_s)
        area = Polygon(target["polygon"])
        normal = np.array([-math.sin(yaw), math.cos(yaw)])
        for i in range(5):
            shift = np.array([math.cos(yaw), math.sin(yaw)]) * (i - 2) * 0.8
            center = np.array([x, y]) + shift
            cross = area.intersection(LineString([center - 30 * normal, center + 30 * normal]))
            if cross.is_empty or cross.geom_type != "LineString":
                raise ValueError("Crossing transect must be a single segment")
            endpoints = sorted(cross.coords, key=lambda p: np.dot(p, normal))
            a = np.array(endpoints[0]) - normal * (3 + i * 0.8)
            b = np.array(endpoints[-1]) + normal * 3
            # Each shifted transect has different boundaries on a diagonal crossing.
            # Frozen actors must finish beyond the observation safety margin.
            if Point(b).distance(area) <= 1.9:
                b = np.array(endpoints[-1]) + normal * 6
            add(
                f"walker_{i}",
                "pedestrian",
                [a.tolist(), b.tolist()],
                velocity=1.2 + 0.1 * i,
                start=target["s"] / speed + 4 + i * 0.6,
                length=0.6,
                width=0.6,
            )
        if case == "occluded_crosswalk":
            x, y, yaw = pose_at(line, max(12, center_s - 7))
            offset = np.array([-math.sin(yaw), math.cos(yaw)]) * 3
            add(
                "occluding_van",
                "vehicle",
                [
                    (x + offset[0], y + offset[1]),
                    (x + offset[0] + math.cos(yaw), y + offset[1] + math.sin(yaw)),
                ],
                velocity=0,
                length=6,
                width=2,
            )
    if case in {"stopped_bus", "queue_spillback"}:
        for i in range(1 if case == "stopped_bus" else 4):
            add(
                f"blocker_{i}",
                "vehicle",
                route.path,
                s=min(line.length - 8, (55 if clear_branch else 45) + i * 8),
                velocity=0,
                length=7 if case == "stopped_bus" else 4.5,
                width=2,
            )
    # Remove incidental traffic spawns that overlap the scenario's fixtures.
    # Keep the deliberately placed bus, queue and crossing group unchanged.
    fixtures = [a for a in actors if not a.id.startswith("traffic_")]
    fixture_bodies = [footprint(a.model_dump()) for a in fixtures]
    removed = {
        a.id
        for a in actors
        if a.id.startswith("traffic_")
        and any(footprint(a.model_dump()).intersects(b) for b in fixture_bodies)
    }
    actors = [a for a in actors if a.id not in removed]
    paths = [p for p in paths if p["id"] not in removed]
    bodies = [footprint(a.model_dump()) for a in actors]
    if any(a.intersects(b) for i, a in enumerate(bodies) for b in bodies[i + 1 :]):
        raise ValueError("Overlapping actor spawns")
    if sum(a.id.startswith("traffic_") for a in actors) < 6:
        raise ValueError("Insufficient traffic after overlap filtering")
    signals = [
        Signal(
            id=key,
            initial="Red",
            changes=[
                SignalChange(time=10, state="Green"),
                SignalChange(time=30, state="Yellow"),
                SignalChange(time=33, state="Red"),
                SignalChange(time=48, state="Green"),
            ],
        )
        for key in lights
    ]
    spec = ScenarioSpec(
        name=f"{case}-{seed}-{speed:g}",
        map=str(Path(map_path).resolve()),
        route=str(route_path.resolve()),
        seed=seed,
        duration=180 if clear_branch else 90,
        dt=0.1,
        cruise_speed=speed,
        actors=actors,
        signals=signals,
        stop_signs=[StopRequirement(id=key) for key in stops],
        faults=[Fault(start=18, duration=2, kind="dropout")]
        if case == "signal_and_dropout"
        else [],
        criteria=Criteria(
            max_stopped_seconds=35, max_deceleration_mps2=4.5, max_acceleration_mps2=3
        ),
    )
    layout = dict(
        map="Town10HD_Opt",
        coordinate_convention="AVLite x, -CARLA y",
        case=case,
        seed=seed,
        route_length=line.length,
        actors=paths,
        crossings=crossings,
        target_crossing=target["id"],
        lights=lights,
        stops=stops,
        clear_branch=clear_branch,
    )
    return spec, layout


def add_detour_walkers(spec, layout, mode):
    """Match the curbside population across three Town10 diversion conditions."""
    if mode not in ("curb", "together", "staggered") or "early_detour" not in layout:
        raise ValueError("Detour walkers require an upstream approach and a valid mode")
    if any(a.kind == "pedestrian" for a in spec.actors):
        raise ValueError("This scene already has walkers")
    # Crossing 1139 spans the northbound road just after the right turn.
    branch = layout["early_detour"]
    crossing = next((c for c in branch["crossings"] if str(c["id"]) == "1139"), None)
    if crossing is None:
        raise ValueError("Missing Town10 diversion crosswalk 1139")
    area = Polygon(crossing["polygon"])
    if not LineString(branch["path"]).intersects(area):
        raise ValueError("Diversion misses the chosen crosswalk")
    layout["target_crossing"] = crossing["id"]
    layout["walker_trial"] = dict(mode=mode, trigger_distance_m=20.0)
    for i in range(3):
        y = area.centroid.y + (i - 1) * 0.85
        transect = area.intersection(LineString([(area.bounds[0] - 1, y), (area.bounds[2] + 1, y)]))
        if transect.geom_type != "LineString" or transect.length < 15:
            raise ValueError("Unexpected crosswalk geometry")
        start, end = transect.bounds[2] + 2.6, transect.bounds[0] - 2.6
        walker = Actor(
            id=f"walker_{i}",
            kind="pedestrian",
            x=start,
            y=y,
            heading=math.pi,
            speed=1.3,
            start_time=2.0 * i if mode == "staggered" else 0.0,
        )
        spec.actors.append(walker)
        layout["actors"].append(
            dict(id=walker.id, path=[[start, y], [end, y]], initial_s=0.0, end_s=start - end)
        )
