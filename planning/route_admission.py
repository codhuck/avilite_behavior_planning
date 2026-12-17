"""Pre-entry checks of sampled stopping poses and exits into a declared refuge."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from .moving_handover import body_polygon
from .route_rejoin import rejoin_candidates

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from avlite.c10_perception.c11_perception_model import AgentState, EgoState
    from avlite.c20_planning.c21_planning_model import GlobalPlan


@dataclass(frozen=True)
class AdmissionCheck:
    """A sampled bounded-model result, not a safety certificate."""

    reason: str
    checked_stops: int = 0
    escape_stops: int = 0


def _travel(speed: float, acceleration: float, time: float, cap: float) -> float:
    if acceleration < 0:
        t = min(time, speed / -acceleration)
        return speed * t + acceleration * t * t / 2
    ramp = min(time, max(0.0, cap - speed) / acceleration)
    return speed * ramp + acceleration * ramp * ramp / 2 + cap * (time - ramp)


def _occupied(actor, early, late):
    # Standing tracks are treated as possible starts; heading is held fixed.
    speed = abs(actor.velocity)
    direction = actor.theta + (math.pi if actor.velocity < 0 else 0)
    lo = _travel(speed, -2.0, early, max(8.0, speed))
    hi = _travel(speed, 2.0, late, max(8.0, speed))
    body = Polygon(actor.get_bb_corners())
    return (
        translate(body, lo * math.cos(direction), lo * math.sin(direction))
        .union(translate(body, hi * math.cos(direction), hi * math.sin(direction)))
        .convex_hull
    )


def _clear(body, actors, early, late):
    return all(not body.intersects(_occupied(a, early, late)) for a in actors)


def _braking_bodies(x, y, yaw, curvature, speed, ego):
    distance = 0.8 * speed + speed**2 / 4
    bodies = []
    for d in np.linspace(0, distance, max(2, math.ceil(distance / 0.5) + 1)):
        angle = yaw + curvature * d
        dx = (
            d * math.cos(yaw)
            if abs(curvature) < 1e-6
            else (math.sin(angle) - math.sin(yaw)) / curvature
        )
        dy = (
            d * math.sin(yaw)
            if abs(curvature) < 1e-6
            else (math.cos(yaw) - math.cos(angle)) / curvature
        )
        bodies.append(body_polygon(x + dx, y + dy, angle, ego.length, ego.width))
    return bodies, (x + dx, y + dy, angle)


def _escape(reference, pose, actors, early, late, area, refuge, clearance):
    for candidate in rejoin_candidates(reference, pose):
        path = np.asarray(candidate.path)
        delta = np.diff(path, axis=0)
        arc = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
        headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        headings = np.r_[headings, headings[-1]]
        curvature = np.gradient(headings, arc)
        speed = min(1.5, float(max(candidate.velocity)))
        previous = body_polygon(pose.x, pose.y, pose.theta, pose.length, pose.width)
        has_refuge_stop = False
        for i in range(1, len(path)):
            body = body_polygon(*path[i], headings[i], pose.length, pose.width)
            swept = previous.union(body).convex_hull.buffer(clearance)
            e = early + arc[i - 1] / speed
            latest = late + 1.5 + arc[i] / (0.7 * speed)
            if not area.covers(swept) or not _clear(swept, actors, e, latest):
                break
            # Keep checking until a complete stop envelope fits the refuge.
            if not has_refuge_stop:
                bodies, _ = _braking_bodies(*path[i], headings[i], curvature[i], speed, pose)
                stop = bodies[0]
                for b in bodies[1:]:
                    stop = stop.union(b)
                stop = stop.convex_hull.buffer(clearance)
                has_refuge_stop = refuge.covers(stop) and _clear(
                    stop, actors, e, latest + 0.8 + speed / 2 + 5
                )
            previous = body
        else:
            # The runtime installs the whole connector and suffix. A safe short
            # prefix alone cannot justify admission if that full plan is blocked.
            if has_refuge_stop:
                return True
    return False


def check_route_admission(
    points: Sequence[Sequence[float]] | np.ndarray,
    reference: GlobalPlan,
    ego: EgoState,
    actors: Iterable[AgentState],
    speed: float,
    clearance: float,
    drivable: Polygon,
    refuge: Polygon,
) -> AdmissionCheck:
    """Require a refuge stop or checked return for sampled route interruptions.

    Application supplies the refuge; an empty opposing lane is not implicitly
    a waiting area. Actor reachability assumes fixed heading, acceleration in
    [-2, 2] m/s² and a speed ceiling of at least 8 m/s. Samples are 2 m apart;
    braking uses 0.8 s response, 2 m/s² deceleration and a five-second dwell.
    Hidden actors and arbitrary heading changes are outside this model.
    """
    path = np.asarray(points, dtype=float)
    actors = tuple(actors)
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 2
        or not np.isfinite(path).all()
        or not np.isfinite(
            [speed, clearance, ego.x, ego.y, ego.theta, ego.velocity, ego.length, ego.width]
        ).all()
        or not 0 < speed <= 5
        or clearance < 0
        or ego.length <= 0
        or ego.width <= 0
        or refuge.is_empty
        or not refuge.is_valid
        or not drivable.covers(refuge)
    ):
        return AdmissionCheck("invalid_admission_state")
    if any(
        not np.isfinite([a.x, a.y, a.theta, a.velocity, a.length, a.width]).all()
        or a.length <= 0
        or a.width <= 0
        for a in actors
    ):
        return AdmissionCheck("invalid_admission_actor")
    if not refuge.covers(body_polygon(ego.x, ego.y, ego.theta, ego.length, ego.width)):
        return AdmissionCheck("entry_requires_refuge")
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-8):
        return AdmissionCheck("invalid_admission_state")
    arc = np.r_[0.0, np.cumsum(lengths)]
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    heading = np.r_[heading, heading[-1]]
    curvature = np.gradient(heading, arc)
    checked, escapes = 0, 0
    for s in np.unique(np.r_[np.arange(0, arc[-1], 2.0), arc[-1]]):
        checked += 1
        velocity = min(speed, max(0, math.sqrt(0.8**2 + 2 * max(0, arc[-1] - s - 0.15)) - 0.8))
        if s == 0:
            velocity = max(velocity, abs(ego.velocity))
        duration = 0.8 + velocity / 2
        yaw, k = float(np.interp(s, arc, heading)), float(np.interp(s, arc, curvature))
        x, y = (float(np.interp(s, arc, path[:, j])) for j in (0, 1))
        if s == 0:
            x, y, yaw = ego.x, ego.y, ego.theta
        bodies, end_pose = _braking_bodies(x, y, yaw, k, velocity, ego)
        early, late = s / speed, 1.5 + s / (0.7 * speed) + duration
        occupied = [_occupied(a, early, late) for a in actors]
        for a, b in zip(bodies, bodies[1:]):
            sweep = a.union(b).convex_hull.buffer(clearance)
            if not drivable.covers(sweep) or any(sweep.intersects(a) for a in occupied):
                return AdmissionCheck("entry_braking_conflict", checked, escapes)
        stopped = bodies[-1].buffer(clearance)
        if refuge.covers(stopped) and _clear(stopped, actors, early + duration, late + 5):
            continue
        pose = copy.deepcopy(ego)
        pose.x, pose.y, pose.theta = end_pose
        pose.velocity = 0.0
        if not _escape(
            reference, pose, actors, early + duration, late, drivable, refuge, clearance
        ):
            return AdmissionCheck("entry_without_wait_or_escape", checked, escapes)
        escapes += 1
    return AdmissionCheck("clear", checked, escapes)
