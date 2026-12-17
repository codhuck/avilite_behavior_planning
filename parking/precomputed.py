"""Immutable parking trajectories and measured-state handover validation."""

import math
from dataclasses import dataclass

import numpy as np

from .planner import angle_error, footprint


@dataclass(frozen=True)
class ParkingSolution:
    segments: tuple
    rear_offset: float = 0.0

    def __post_init__(self):
        # Detach from mutable numpy arrays, including objects from a worker.
        segments = tuple(
            (int(d), tuple(tuple(float(v) for v in p) for p in poses)) for d, poses in self.segments
        )
        if not segments or len(segments) > 16:
            raise ValueError("Invalid parking segment count")
        if not math.isfinite(self.rear_offset) or not 0 <= self.rear_offset <= 3:
            raise ValueError("Invalid rear axle offset")
        count = 0
        previous = None
        for direction, poses in segments:
            count += len(poses)
            a = np.asarray(poses)
            if (
                direction not in {-1, 1}
                or a.ndim != 2
                or a.shape[1] != 3
                or len(a) < 2
                or count > 50000
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid parking path")
            reference = a[:, :2] - self.rear_offset * np.column_stack(
                [np.cos(a[:, 2]), np.sin(a[:, 2])]
            )
            distances = np.linalg.norm(np.diff(reference, axis=0), axis=1)
            turns = np.array([angle_error(v) for v in np.diff(a[:, 2])])
            if np.any(distances > 0.06) or np.any(abs(turns) > 0.205 * distances + 1e-5):
                raise ValueError("Discontinuous or over-curved parking path")
            if previous is not None and (
                np.linalg.norm(a[0, :2] - previous[:2]) > 0.06
                or abs(angle_error(a[0, 2] - previous[2])) > 0.02
            ):
                raise ValueError("Parking segments do not join")
            # Direction must agree with the body heading, except duplicate poses.
            delta = np.diff(reference, axis=0)
            heading = a[:-1, 2] + turns / 2
            longitudinal = delta[:, 0] * np.cos(heading) + delta[:, 1] * np.sin(heading)
            if np.any(direction * longitudinal < distances * 0.95 - 1e-6):
                raise ValueError("Path direction disagrees with heading")
            previous = a[-1]
        object.__setattr__(self, "segments", segments)

    def validate(self, request, ego, obstacles):
        if obstacles is None:
            raise ValueError("Current obstacle observation is unknown")
        if not np.isfinite([ego.x, ego.y, ego.theta, ego.velocity, ego.length, ego.width]).all():
            raise ValueError("Invalid localization or dimensions")
        if self.rear_offset >= ego.length / 2:
            raise ValueError("Rear axle lies outside the vehicle")
        if ego.length <= 0 or ego.width <= 0 or abs(ego.velocity) > 0.02:
            raise ValueError("Handover requires a stopped vehicle")
        start = self.segments[0][1][0]
        end = self.segments[-1][1][-1]
        if math.hypot(ego.x - start[0], ego.y - start[1]) > 0.12 or abs(
            angle_error(ego.theta - start[2])
        ) > math.radians(3):
            raise ValueError("Vehicle missed the future initiation pose")
        if (
            math.hypot(end[0] - request.goal[0], end[1] - request.goal[1]) > 0.02
            or abs(angle_error(end[2] - request.goal[2])) > 0.01
        ):
            raise ValueError("Solution belongs to a different goal")
        if not request.bay.covers(footprint(end, ego.length, ego.width, 0.15)):
            raise ValueError("Goal footprint does not fit the bay")
        poses = [(ego.x, ego.y, ego.theta)]
        poses.extend(p for _, segment in self.segments for p in segment)
        validate_clear(poses, request.drivable, ego.length, ego.width, obstacles)


def validate_clear(poses, drivable, length, width, obstacles):
    """Dense body footprints inflated by 15 cm; raises on unknown or unsafe space."""
    if obstacles is None:
        raise ValueError("Unknown obstacle observation")
    # Vectorized collision validation avoids thousands of Python GEOS calls.
    import shapely

    a = np.asarray(poses)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners = corners * [length / 2 + 0.15, width / 2 + 0.15]
    c, s = np.cos(a[:, 2, None]), np.sin(a[:, 2, None])
    x = a[:, 0, None] + c * corners[:, 0] - s * corners[:, 1]
    y = a[:, 1, None] + s * corners[:, 0] + c * corners[:, 1]
    bodies = shapely.polygons(np.stack([x, y], axis=-1))
    if not np.all(shapely.covers(drivable, bodies)):
        raise ValueError("Solution leaves the drivable area")
    for obstacle in obstacles:
        if obstacle.is_empty or not obstacle.is_valid:
            raise ValueError("Invalid obstacle observation")
        if np.any(shapely.intersects(bodies, obstacle)):
            raise ValueError("Solution intersects a current obstacle")
