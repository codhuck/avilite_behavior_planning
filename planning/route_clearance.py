"""Time-indexed swept occupancy from current tracks for controlled route skills."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from .moving_handover import body_polygon

if TYPE_CHECKING:
    from avlite.c10_perception.c11_perception_model import AgentState, EgoState


def route_conflict(
    points: Sequence[Sequence[float]] | np.ndarray,
    ego: EgoState,
    actors: Iterable[AgentState],
    speed: float,
    clearance: float,
    drivable: Polygon | None = None,
) -> tuple[str, int, float]:
    """Return reason, segment index and projected obstacle speed.

    Arrival lies between nominal travel time and a slower traversal with a
    1.5-second startup allowance. Actor motion is constant velocity over that
    interval. This does not guarantee safety under arbitrary acceleration.
    """
    points = np.asarray(points, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 2
        or not np.isfinite(points).all()
        or not np.isfinite([ego.x, ego.y, ego.theta, ego.velocity, speed, clearance]).all()
    ):
        return "invalid_route_state", 0, 0.0
    speed = max(0.5, float(speed))
    delta = np.diff(points, axis=0)
    distance = np.linalg.norm(delta, axis=1)
    if np.any(distance < 1e-8):
        return "invalid_route_state", 0, 0.0
    arc = np.r_[0, np.cumsum(distance)]
    headings = np.r_[np.arctan2(delta[:, 1], delta[:, 0]), math.atan2(*delta[-1][::-1])]
    shapes = [
        body_polygon(x, y, yaw, ego.length, ego.width) for (x, y), yaw in zip(points, headings)
    ]
    shapes[0] = shapes[0].union(Polygon(ego.get_bb_corners())).convex_hull
    observed = []
    for actor in actors:
        if not np.isfinite([actor.x, actor.y, actor.theta, actor.velocity]).all():
            return "invalid_actor", 0, 0.0
        observed.append(
            (
                Polygon(actor.get_bb_corners()),
                actor.velocity * math.cos(actor.theta),
                actor.velocity * math.sin(actor.theta),
            )
        )
    for i in range(len(points) - 1):
        swept = shapes[i].union(shapes[i + 1]).convex_hull.buffer(clearance)
        if drivable is not None and not drivable.covers(swept):
            return "route_outside_permitted_area", i, 0.0
        early, late = arc[i] / speed, 1.5 + arc[i + 1] / (0.7 * speed)
        for body, vx, vy in observed:
            occupied = (
                translate(body, vx * early, vy * early)
                .union(translate(body, vx * late, vy * late))
                .convex_hull
            )
            if swept.intersects(occupied):
                velocity = max(0.0, vx * math.cos(headings[i]) + vy * math.sin(headings[i]))
                return "predicted_route_conflict", i, velocity
    return "clear", -1, 0.0
