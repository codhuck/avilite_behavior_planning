"""Bounded cancellation rollouts for surveyed low-speed maneuver routes."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from .moving_handover import body_polygon

if TYPE_CHECKING:
    from avlite.c10_perception.c11_perception_model import AgentState, EgoState


REACTION_S = 0.8


def cancellation_estimate(braking_speed: float) -> tuple[float, float]:
    """Return distance (m) and time (s) under the route guard's simulation assumptions."""
    return REACTION_S * braking_speed + braking_speed**2 / 4, REACTION_S + braking_speed / 2


def stopping_conflict(
    points: Sequence[Sequence[float]] | np.ndarray,
    ego: EgoState,
    actors: Iterable[AgentState],
    speed: float,
    clearance: float,
    drivable: Polygon,
    *,
    hold_seconds: float = 5.0,
    lookahead_seconds: float = 5.0,
    startup_seconds: float = 1.5,
) -> str:
    """Check braking with retained curvature and a finite stopped-body dwell.

    Sample cancellation every 2 m along the next five seconds of the route.
    Assume 0.8 s reaction, 2 m/s² deceleration and constant-velocity actors.
    Arrival intervals match the route checker. This is an admission guard, not
    a proof that braking remains safe after arbitrary changes in actor motion.
    """
    path = np.asarray(points, dtype=float)
    actors = tuple(actors)
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 2
        or not np.isfinite(path).all()
        or not np.isfinite(
            [
                ego.x,
                ego.y,
                ego.theta,
                ego.velocity,
                speed,
                clearance,
                hold_seconds,
                lookahead_seconds,
                startup_seconds,
            ]
        ).all()
        or not 0 < speed <= 5
        or clearance < 0
        or hold_seconds <= 0
        or lookahead_seconds <= 0
        or startup_seconds < 0
        or drivable.is_empty
        or not drivable.is_valid
    ):
        return "invalid_stopping_state"
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-8):
        return "invalid_stopping_state"
    arc = np.r_[0.0, np.cumsum(lengths)]
    headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    headings = np.r_[headings, headings[-1]]
    curvatures = np.gradient(headings, arc)
    observed = []
    for actor in actors:
        if not np.isfinite([actor.x, actor.y, actor.theta, actor.velocity]).all():
            return "invalid_actor"
        observed.append(
            (
                Polygon(actor.get_bb_corners()),
                actor.velocity * math.cos(actor.theta),
                actor.velocity * math.sin(actor.theta),
            )
        )
    velocity = max(speed, abs(ego.velocity))
    for s in np.arange(0, min(arc[-1], velocity * lookahead_seconds) + 1e-6, 2.0):
        terminal_cap = max(0.0, math.sqrt(0.8**2 + 2 * max(0, arc[-1] - s - 0.15)) - 0.8)
        braking_speed = min(velocity, terminal_cap)
        if s == 0:
            braking_speed = max(braking_speed, abs(ego.velocity))
        stop_distance, stop_time = cancellation_estimate(braking_speed)
        x, y = (float(np.interp(s, arc, path[:, i])) for i in (0, 1))
        yaw = float(np.interp(s, arc, headings))
        curvature = float(np.interp(s, arc, curvatures))
        if s == 0:
            x, y, yaw = ego.x, ego.y, ego.theta
        bodies = []
        for distance in np.linspace(0, stop_distance, max(2, math.ceil(stop_distance / 0.5) + 1)):
            angle = yaw + curvature * distance
            if abs(curvature) < 1e-6:
                dx, dy = distance * math.cos(yaw), distance * math.sin(yaw)
            else:
                dx = (math.sin(angle) - math.sin(yaw)) / curvature
                dy = (math.cos(yaw) - math.cos(angle)) / curvature
            bodies.append(body_polygon(x + dx, y + dy, angle, ego.length, ego.width))
        stopped = bodies[-1].buffer(clearance)
        if any(not drivable.covers(body.buffer(clearance)) for body in bodies):
            return "cancellation_outside_permitted_area"
        early = s / velocity
        late = startup_seconds + s / (0.7 * velocity) + stop_time
        for body, vx, vy in observed:
            during_braking = (
                translate(body, vx * early, vy * early)
                .union(translate(body, vx * late, vy * late))
                .convex_hull
            )
            for first, second in zip(bodies, bodies[1:]):
                if first.union(second).convex_hull.buffer(clearance).intersects(during_braking):
                    return "cancellation_conflict"
            during_hold = (
                translate(body, vx * (early + stop_time), vy * (early + stop_time))
                .union(translate(body, vx * (late + hold_seconds), vy * (late + hold_seconds)))
                .convex_hull
            )
            if stopped.intersects(during_hold):
                return "stopped_body_conflict"
    return "clear"


def cancellation_speed_limit(
    points: Sequence[Sequence[float]] | np.ndarray,
    ego: EgoState,
    speed: float,
    clearance: float,
    drivable: Polygon,
) -> float | None:
    """Choose a route-wide geometric speed cap before starting a skill.

    Check retained-steering stops along the entire surveyed path with a 20%
    tracking-speed allowance. Actors are deliberately checked separately using
    the resulting speed. This never authorizes motion from the current pose.
    """
    path = np.asarray(points, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
        return None
    if not math.isfinite(speed) or not 0 < speed <= 5 / 1.2:
        return None
    pose = copy.deepcopy(ego)
    pose.x, pose.y = path[0]
    pose.theta = math.atan2(*(path[1] - path[0])[::-1])
    pose.velocity = 0.0
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    for factor in (1.0, 0.85, 0.7, 0.55):
        limit = speed * factor
        if (
            stopping_conflict(
                path,
                pose,
                [],
                limit * 1.2,
                clearance,
                drivable,
                lookahead_seconds=length / (limit * 1.2) + 1,
            )
            == "clear"
        ):
            return limit
    return None
