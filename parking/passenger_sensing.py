"""Perpendicular gaps on a surveyed, straight parking aisle (simulation only)."""

import math

import numpy as np
from shapely.geometry import box

from ..planning.passenger_routes import Bay


def infer_spaces(points, bgr, *, origin, aisle_y, side, yaw, fov=100.0):
    """World XY and road-relative Z. Camera is level, at the laser origin.

    Fit facing edges in a parking strip and require ground returns inside the gap.
    Slot centres, neighbour poses and colours are not inputs.
    """
    if side not in (-1, 1) or points.ndim != 2 or points.shape[1] != 3 or bgr.ndim != 3:
        raise ValueError("Invalid sensor geometry")
    x, y, z = points.T
    depth = side * (y - aisle_y)
    strip = (depth > 7) & (depth < 15)
    objects = points[strip & (z > 0.22) & (z < 2.1)]
    if len(objects) < 24:
        return {}, {}, []
    ordered = objects[np.argsort(objects[:, 0])]
    groups = [
        v for v in np.split(ordered, np.where(np.diff(ordered[:, 0]) > 0.55)[0] + 1) if len(v) >= 12
    ]
    spaces, colors = {}, {}
    obstacles = [
        box(g[:, 0].min() - 0.25, g[:, 1].min() - 0.2, g[:, 0].max() + 0.25, g[:, 1].max() + 0.2)
        for g in groups
    ]
    for a, b in zip(groups, groups[1:]):
        left, right = a[:, 0].max(), b[:, 0].min()
        width = right - left
        if not 3.2 < width < 7.5:
            continue
        cx = (left + right) / 2
        cy = (
            np.percentile(side * (a[:, 1] - aisle_y), 5)
            + np.percentile(side * (b[:, 1] - aisle_y), 5)
        ) / 2 + 1.85
        inside = (abs(x - cx) < 1.4) & (abs(depth - cy) < 2.9)
        if (inside & (z > 0.18)).any():
            continue
        ground = inside & (abs(z) < 0.15)
        if any(
            np.count_nonzero(ground & (depth > cy + k) & (depth < cy + k + 2)) < 3
            for k in (-3, -1, 1)
        ):
            continue
        gy = aisle_y + side * cy
        key = f"strip{side}-{len(spaces)}"
        spaces[key] = Bay(
            side,
            box(cx - 1.55, gy - 3, cx + 1.55, gy + 3),
            (cx, gy, side * math.pi / 2),
            "perpendicular_forward",
        )
        # Project visible neighbour returns on the level camera.
        h, w = bgr.shape[:2]
        focal = w / (2 * math.tan(math.radians(fov / 2)))
        for cluster in (a, b):
            dx, dy, dz = (cluster - np.asarray(origin)).T
            front = dx * math.cos(yaw) + dy * math.sin(yaw)
            rightward = dx * math.sin(yaw) - dy * math.cos(yaw)
            u = (w / 2 + focal * rightward / np.maximum(0.1, front)).astype(int)
            v = (h / 2 - focal * dz / np.maximum(0.1, front)).astype(int)
            mask = (front > 1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            pixels = bgr[v[mask], u[mask], :3].astype(float)
            if (
                len(pixels) > 12
                and ((pixels.min(1) > 120) & (np.ptp(pixels, axis=1) < 40)).mean() > 0.22
            ):
                colors[key] = "white"
    return spaces, colors, obstacles
