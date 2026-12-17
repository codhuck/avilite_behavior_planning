"""Forward-only returns to a surveyed road after a stopped branch cancellation."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from shapely.geometry import LineString


def return_path(pose, road, side, permitted):
    """Join the surveyed road via two opposing arcs and their common tangent.

    Work in the road's canonical half-plane. Only forward travel is permitted.
    A failed fit leaves the current route intact. The caller must still check
    cancellation, traffic, perception and the live AVLite route admission.
    """
    p = np.asarray(pose, dtype=float)
    road = np.asarray(road, dtype=float)
    if (
        side not in (-1, 1)
        or p.shape != (3,)
        or road.shape != (217, 2)
        or not np.isfinite(p).all()
        or not np.isfinite(road).all()
        or permitted.is_empty
        or not permitted.is_valid
    ):
        return None
    origin = p[:2] * [1, side]
    heading = p[2] * side
    if not (0 < origin[0] < 8 and 0 <= origin[1] < 8 and 0 < heading < 1.45):
        return None
    # Prefer a shallow turn. A tighter turn can still fit on the approach.
    for index in (56, 48, 64, 72, 80, 88, 96, 104):
        end = road[index] * [1, side]
        tangent = (road[index + 1] - road[index - 1]) * [1, side]
        target = math.atan2(tangent[1], tangent[0])
        for radius in (5.4, 4.6, 4.0):
            curve = _connect(origin, heading, end, target, radius)
            if curve is None:
                continue
            route = np.vstack((curve * [1, side], road[index + 1 :]))
            if not np.allclose(route[-1], road[-1]) or np.any(np.diff(route[:, 0]) <= 0):
                continue
            # Circumscribed 4 x 2 m body, tracking tolerance and edge margin.
            if permitted.covers(LineString(route).buffer(math.hypot(2, 1) + 1.0)):
                return route
    return None


def _connect(origin, heading, end, target, radius):
    def radial(angle):
        return radius * np.array([math.sin(angle), -math.cos(angle)])

    first = origin + radial(heading)
    second = end - radial(target)

    def offset(angle):
        delta = second - first + 2 * radial(angle)
        return delta @ [-math.sin(angle), math.cos(angle)]

    lo, hi = -1.15, min(heading, target)
    if hi <= lo or offset(lo) * offset(hi) >= 0:
        return None
    angle = brentq(offset, lo, hi)
    start, finish = first - radial(angle), second + radial(angle)
    if finish[0] <= start[0]:
        return None
    a = np.linspace(heading, angle, 101)
    b = np.linspace(angle, target, 101)
    points = np.vstack(
        (
            first - radius * np.column_stack((np.sin(a), -np.cos(a))),
            second + radius * np.column_stack((np.sin(b), -np.cos(b))),
        )
    )
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0, arc[-1], math.ceil(arc[-1] / 0.16) + 1)
    return np.column_stack([np.interp(grid, arc, x) for x in points.T])


@dataclass
class RecoveryGate:
    """Require persistent evidence of a blockage and an independent clear exit."""

    last_frame: int | None = None
    occupied: int = 0
    clear: int = 0
    identity: tuple = ()

    def update(self, frame, *, blocked, stopped, clear, identity):
        if self.last_frame is not None and frame <= self.last_frame:
            self.occupied = self.clear = 0
            self.identity = ()
            return False
        if self.last_frame is None or frame != self.last_frame + 1:
            self.occupied = self.clear = 0
            self.identity = ()
        self.last_frame = frame
        self.occupied = self.occupied + 1 if blocked else 0
        if not (blocked and stopped and clear and identity):
            self.clear = 0
            self.identity = ()
        else:
            self.clear = self.clear + 1 if self.identity == identity else 1
            self.identity = identity
        return self.occupied >= 40 and self.clear >= 6
