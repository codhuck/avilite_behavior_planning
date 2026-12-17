"""Short-lived 2D tracks from timestamped road-frame LiDAR, in metres."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class StreetTrack:
    key: int
    stamp: float
    x: float
    y: float
    vx: float
    vy: float
    half_x: float
    half_y: float


def clusters(points, station):
    """Connected occupied cells. Retain measured bounds, including small road users."""
    xy = points[
        (points[:, 0] >= station - 18) & (points[:, 0] < station + 86) & (abs(points[:, 1]) < 40)
    ]
    cell = np.floor(xy / 0.55).astype(int) - np.floor([(station - 18) / 0.55, -40 / 0.55]).astype(
        int
    )
    mask = np.zeros((191, 147), dtype=bool)
    mask[tuple(cell.T)] = True
    labels, count = label(mask, structure=np.ones((3, 3), int))
    ids = labels[tuple(cell.T)]
    lo = np.full((count + 1, 2), np.inf)
    hi = np.full_like(lo, -np.inf)
    np.minimum.at(lo, ids, xy)
    np.maximum.at(hi, ids, xy)
    extent = hi - lo
    keep = (np.bincount(ids, minlength=count + 1) >= 4) & (extent.max(axis=1) <= 6.5)
    return (lo[keep] + hi[keep]) / 2, extent[keep] / 2


class StreetTracker:
    """Associate by predicted position, fit velocity on acquisition times, coast briefly."""

    def __init__(self):
        self.tracks = {}
        self.samples = {}
        self.counter = 0
        self.stamp = None

    def observe(self, stamp, points, station):
        if self.stamp is not None and stamp <= self.stamp:
            return tuple(self.tracks.values())
        self.stamp = stamp
        centers, radii = clusters(points, station)
        for key, obj in list(self.tracks.items()):
            if stamp - obj.stamp > 0.35:
                del self.tracks[key], self.samples[key]
        matches = {}
        if len(centers) and self.tracks:
            tracks = list(self.tracks.values())
            dt = np.array([stamp - o.stamp for o in tracks])
            prediction = np.array([(o.x, o.y) for o in tracks]) + dt[:, None] * np.array(
                [(o.vx, o.vy) for o in tracks]
            )
            dist = np.linalg.norm(prediction[:, None] - centers, axis=2)
            cost = np.where(dist <= np.minimum(3, 0.85 + dt[:, None] * 19), dist, 1e5)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e5:
                    matches[j] = tracks[i].key
        for j, ((x, y), (hx, hy)) in enumerate(zip(centers, radii)):
            key = matches.get(j)
            if key is None:
                self.counter += 1
                key = self.counter
                self.samples[key] = deque(maxlen=9)
            history = self.samples[key]
            history.append((stamp, x, y, hx, hy))
            vx = vy = 0.0
            if len(history) >= 5:
                # Fit both components against real timestamps rather than frame count.
                t, px, py, rx, ry = np.asarray(history).T
                weights = t - t.mean()
                weights /= weights @ weights

                # Moving occlusion boundaries can shift the centroid of a
                # stationary wall. Require consistent motion of both edges.
                def speed(pos, radius):
                    rate = weights @ pos
                    span = t[-1] - t[0]
                    if abs(rate) * span < 0.27 or abs(weights @ radius) > 0.8 * abs(rate):
                        return 0.0
                    residual = pos - pos.mean() - rate * (t - t.mean())
                    if np.max(np.abs(residual)) > 0.12 + 0.18 * abs(rate) * span:
                        return 0.0
                    return rate

                vx, vy = speed(px, rx), speed(py, ry)
                if max(hx, hy) < 0.08 or (abs(y) > 7 and (min(hx, hy) < 0.10 or max(hx, hy) > 2.8)):
                    vx = vy = 0.0
                if np.hypot(vx, vy) > 28:
                    history.clear()
                    history.append((stamp, x, y, hx, hy))
                    vx = vy = 0.0
            self.tracks[key] = StreetTrack(
                key, stamp, float(x), float(y), float(vx), float(vy), float(hx), float(hy)
            )
        return tuple(self.tracks.values())
