"""LiDAR tracking for a flat pad with surveyed parallel traffic lanes."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    lane: float
    position: float
    length: float
    returns: int


def detect(cloud, mount, gate, longitudinal=False):
    """Split elevated returns along each lane. No vehicle or object IDs are inputs."""
    if (
        cloud is None
        or mount is None
        or mount.shape != (4, 4)
        or cloud.ndim != 2
        or cloud.shape[1] < 3
        or not np.isfinite(mount).all()
        or not np.isfinite(cloud[:, :3]).all()
    ):
        return []
    cloud = cloud[(abs(cloud[:, 0]) > 2.45) | (abs(cloud[:, 1]) > 1.15)]
    xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
    xyz[:, 1] *= -1
    raised = xyz[(xyz[:, 2] > 0.18) & (xyz[:, 2] < 3.3)]
    uv = (raised[:, :2] - gate.center) @ gate.axes
    if longitudinal:
        uv = uv[:, ::-1]
    uv = np.column_stack((uv, raised[:, 2]))
    origin = (mount[:2, 3] * [1, -1] - gate.center) @ gate.axes
    result = []
    for lane in (-3.25, 3.25) if longitudinal else (0.0, 4.5, 9.0):
        points = uv[abs(uv[:, 0] - lane) < 1.95]
        points = points[np.argsort(points[:, 1])]
        # Bridge sparse returns from the side of a long vehicle.
        breaks = np.flatnonzero(np.diff(points[:, 1]) > 1.6) + 1
        for group in np.split(points, breaks):
            if len(group) < 6:
                continue
            lo, hi = np.min(group[:, 1]), np.max(group[:, 1])
            if longitudinal:
                # Only the rear face may be visible from behind.
                if np.ptp(group[:, 0]) < 0.7 and hi - lo < 1.6:
                    continue
                pos = lo + 1.8 if origin[0] < lo else hi - 1.8 if origin[0] > hi else (hi + lo) / 2
                length = 4.0
            elif np.count_nonzero(group[:, 2] > 2.25) >= 4:
                # The pad uses one bus class. Seen end-on the nearest face
                # stays visible as the far side vanishes. Use its 10 m prior.
                length = 10.0
                if hi - lo > 9.4:
                    pos = (lo + hi) / 2
                elif origin[1] < lo:
                    pos = lo + 5.0
                elif origin[1] > hi:
                    pos = hi - 5.0
                else:
                    continue
            else:
                # A sliver of visible bodywork biases the speed just before
                # occlusion. Coast until a full side is visible again.
                if hi - lo < 3.15:
                    continue
                pos = (lo + hi) / 2
                length = max(4.0, hi - lo + 0.5)
            result.append(Detection(lane, float(pos), float(length), len(group)))
    if longitudinal:
        # Sparse roof and rear returns can form separate groups. Two car
        # centres on a lane cannot fit within half a vehicle length.
        kept = []
        for obs in sorted(result, key=lambda d: -d.returns):
            if all(d.lane != obs.lane or abs(d.position - obs.position) > 2.0 for d in kept):
                kept.append(obs)
        return kept
    return result


@dataclass
class Track:
    identity: int
    lane: float
    length: float
    state: np.ndarray
    covariance: np.ndarray
    seen: float
    hits: int = 1

    def predict(self, dt):
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        accel = np.array([dt**2 / 2, dt])
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + 16 * np.outer(accel, accel)

    def update(self, obs, now):
        gain = self.covariance[:, 0] / (self.covariance[0, 0] + 0.12**2)
        self.state += gain * (obs.position - self.state[0])
        self.covariance -= np.outer(gain, self.covariance[0])
        self.hits += 1
        self.seen = now
        self.length = max(self.length, obs.length)


class LaneTracker:
    """One position/speed Kalman filter per target with gated global assignment."""

    def __init__(self):
        self.stamp = None
        self.next_id = 1
        self.tracks = []

    def step(self, stamp, detections):
        if not np.isfinite(stamp) or (self.stamp is not None and stamp <= self.stamp):
            raise ValueError("Expected increasing LiDAR timestamps")
        dt = stamp - self.stamp if self.stamp is not None else 0.0
        self.stamp = stamp
        self.tracks = [t for t in self.tracks if stamp - t.seen <= (4.0 if t.hits >= 3 else 0.16)]
        costs = np.full((len(self.tracks), len(detections)), 1e6)
        for i, t in enumerate(self.tracks):
            t.predict(dt)
            sigma = np.sqrt(t.covariance[0, 0] + 0.12**2)
            for j, d in enumerate(detections):
                # A bus viewed end-on can split into shortened fragments.
                # Never steer its velocity estimate with such fragments.
                residual = abs(d.position - t.state[0])
                if d.length < 0.8 * t.length:
                    continue
                if t.lane == d.lane and residual <= min(3.5, max(0.85, 4 * sigma)):
                    costs[i, j] = residual / sigma
        used = set()
        for i, j in zip(*linear_sum_assignment(costs)):
            if costs[i, j] < 1e6:
                self.tracks[i].update(detections[j], stamp)
                used.add(j)
        for j, d in enumerate(detections):
            if j not in used and not any(
                d.lane == t.lane
                and d.length < 0.8 * t.length
                and abs(d.position - t.state[0]) < 0.5 * t.length
                for t in self.tracks
            ):
                self.tracks.append(
                    Track(
                        self.next_id,
                        d.lane,
                        d.length,
                        np.array([d.position, 0.0]),
                        np.diag([0.12**2, 16.0]),
                        stamp,
                    )
                )
                self.next_id += 1
        return [
            dict(
                id=t.identity,
                lane=t.lane,
                position=float(t.state[0]),
                speed=float(t.state[1]),
                length=t.length,
                age=stamp - t.seen,
                hits=t.hits,
                sigma=float(np.sqrt(t.covariance[0, 0])),
            )
            for t in self.tracks
        ]


def conflict(track, ego_u, side, longitudinal):
    """Check the transverse conflict strip or the tangent entering the S bend."""
    s, v = track["position"], track["speed"]
    margin = 2 * track["sigma"]
    if longitudinal:
        if side * track["lane"] < 0 or s < ego_u - 6:
            return False
        # On the inside tangent, allow following only with observed progress
        # and a head start covering the remaining speed difference.
        horizon = max(0.0, 42.0 - ego_u) / 3.0
        return s - ego_u - margin < 8.0 + horizon * max(0.0, 3.0 - min(2.0, v))
    if ego_u > track["lane"] + 4:
        return False
    radius = 2.55 + track["length"] / 2 + margin
    end = s + 3 * v
    return min(s, end) <= radius and max(s, end) >= -radius
