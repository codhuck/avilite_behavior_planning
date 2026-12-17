"""Short forward connectors back to a supplied route; no traffic decisions."""

import math
from collections.abc import Iterator

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState
from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c50_common.c54_trajectory_tracker import (
    TrajectoryTracker,
    convert_sd_path_to_xy_path,
)
from shapely.geometry import LineString, Point


def rejoin_candidates(reference: GlobalPlan, ego: EgoState) -> Iterator[GlobalPlan]:
    """Yield bounded-curvature connectors and the remaining reference suffix.

    Candidates start at the measured pose, end at the original destination and
    travel forward at up to 1.5 m/s. The caller must validate permission, swept
    occupancy, localization agreement and the stopped replacement contract.
    """
    line = LineString(reference.path)
    pose = np.array([ego.x, ego.y, ego.theta, ego.velocity], dtype=float)
    if not np.isfinite(pose).all() or abs(ego.velocity) > 0.02:
        return
    origin = pose[:2]
    progress = line.project(Point(origin))
    if not 0.6 < line.distance(Point(origin)) < 6.0:
        return
    speed = min(1.5, float(np.max(reference.velocity)))
    for distance in (12.0, 18.0, 24.0):
        join = progress + distance
        if join >= line.length - 2:
            continue
        end = np.array(line.interpolate(join).coords[0])
        before = np.array(line.interpolate(join - 0.1).coords[0])
        after = np.array(line.interpolate(join + 0.1).coords[0])
        tangent = after - before
        tangent /= np.linalg.norm(tangent)
        start_tangent = np.array([math.cos(ego.theta), math.sin(ego.theta)])
        if np.dot(start_tangent, tangent) < 0.8:
            continue
        t = np.linspace(0, 1, math.ceil(distance / 0.25) + 1)[:, None]
        path = (
            (2 * t**3 - 3 * t**2 + 1) * origin
            + (t**3 - 2 * t**2 + t) * distance * start_tangent
            + (-2 * t**3 + 3 * t**2) * end
            + (t**3 - t**2) * distance * tangent
        )
        delta = np.diff(path, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        if np.min(lengths) < 1e-6 or np.any(delta @ tangent <= 0):
            continue
        heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        curvature = np.diff(heading) / ((lengths[:-1] + lengths[1:]) / 2)
        if np.max(np.abs(curvature)) > 0.18:
            continue
        tail = np.array(
            [line.interpolate(s).coords[0] for s in np.arange(join + 0.25, line.length, 0.25)]
            + [line.coords[-1]]
        )
        path = np.vstack([path, tail])
        if not LineString(path).is_simple:
            continue
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        velocity = np.minimum(speed, np.sqrt(2 * (arc[-1] - arc))).tolist()
        trajectory = TrajectoryTracker(path=path.tolist(), velocity=velocity)
        left, right = [2.0] * len(path), [-2.0] * len(path)
        lx, ly = convert_sd_path_to_xy_path(trajectory, trajectory.path_s, left)
        rx, ry = convert_sd_path_to_xy_path(trajectory, trajectory.path_s, right)
        yield GlobalPlan(
            start_point=path[0].tolist(),
            goal_point=path[-1].tolist(),
            path=path.tolist(),
            velocity=velocity,
            trajectory=trajectory,
            race_mode=False,
            left_boundary_d=left,
            right_boundary_d=right,
            left_boundary_x=lx,
            left_boundary_y=ly,
            right_boundary_x=rx,
            right_boundary_y=ry,
        )
