"""An alternative source of perpendicular bays on a calibrated level parking strip."""

import math

import numpy as np
from shapely.geometry import MultiPoint, box

from ..planning.passenger_routes import Bay


def marked_spaces(points, bgr, *, origin, aisle_y, side, yaw, fov=100.0):
    """Level camera and world points in metres above a flat ground plane.

    Fit pairs of longitudinal paint strips in ground coordinates. A bright
    patch alone is insufficient. Require LiDAR support throughout the bay.
    """
    if (
        side not in (-1, 1)
        or not 0 < fov < 180
        or origin[2] <= 0
        or not np.isfinite((*origin, aisle_y, yaw)).all()
    ):
        raise ValueError("Invalid calibration")
    if points.ndim != 2 or points.shape[1] != 3 or bgr.ndim != 3 or bgr.shape[2] < 3:
        raise ValueError("Invalid sensor shape")
    h, w = bgr.shape[:2]
    focal = w / (2 * math.tan(math.radians(fov / 2)))
    rgb = bgr[:, :, :3]
    v, u = np.nonzero((rgb.min(axis=2) > 200) & (np.ptp(rgb, axis=2) < 30))
    below = v > h / 2 + 1
    forward = origin[2] * focal / (v[below] - h / 2)
    right = (u[below] - w / 2) * forward / focal
    c, s = math.cos(yaw), math.sin(yaw)
    x = origin[0] + c * forward + s * right
    depth = side * (origin[1] + s * forward - c * right - aisle_y)
    stripe = (depth >= 7) & (depth <= 15)
    painted = np.column_stack((x[stripe], depth[stripe]))
    ordered = painted[np.argsort(painted[:, 0])]
    lines = []
    for row in np.split(ordered, np.where(np.diff(ordered[:, 0]) > 0.2)[0] + 1):
        if len(row) < 20 or np.ptp(row[:, 0]) > 0.35:
            continue
        lo, hi = np.percentile(row[:, 1], [2, 98])
        if hi - lo < 4.6 or np.diff(np.sort(row[:, 1])).max() > 0.65:
            continue
        lines.append((np.median(row[:, 0]), float(lo), float(hi)))
    cloud = points[np.isfinite(points).all(1)]
    elevated = cloud[(cloud[:, 2] > 0.16) & (cloud[:, 2] < 2.5), :2]
    obstacles = []
    if len(elevated):
        obstacles = [MultiPoint(elevated).buffer(0.14)]
    ground = cloud[np.abs(cloud[:, 2]) < 0.12, :2]
    spaces = {}
    for left, right in zip(lines, lines[1:]):
        x1, start, end = left
        x2, a, b = right
        if not 2.9 < x2 - x1 < 4.3 or max(abs(a - start), abs(b - end)) > 0.4:
            continue
        x = (x1 + x2) / 2
        y = aisle_y + side * (start + end + a + b) / 4
        half = min(end - start, b - a) / 2
        shape = box(x1 + 0.08, y - half, x2 - 0.08, y + half)
        if any(o.intersects(shape) for o in obstacles):
            continue
        grid = np.histogram2d(
            ground[:, 0],
            ground[:, 1],
            bins=(3, 4),
            range=((x1 + 0.1, x2 - 0.1), (y - half, y + half)),
        )[0]
        if grid.min() < 2:
            continue
        spaces[f"paint-{side}-{len(spaces)}"] = Bay(
            side, shape, (x, y, side * math.pi / 2), "perpendicular_forward"
        )
    return spaces, {}, obstacles
