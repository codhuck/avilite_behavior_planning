"""Recover a longitudinal lead obligation after a missing LiDAR stream.

Only for the closed, parallel, forward-only test lanes. A link changes the
identity being watched, never a motion command or an admission decision.
"""

import math

import numpy as np


def passage(cloud, mount, gate, old, new):
    """Check rays to the new rear through both halves of the old vehicle.

    Positions are along the lane. Rays that hit the ground or pass over a
    stationary car cannot support the match. Reject intervening raised points.
    """
    if (
        not isinstance(cloud, np.ndarray)
        or cloud.ndim != 2
        or cloud.shape[1] < 3
        or not isinstance(mount, np.ndarray)
        or mount.shape != (4, 4)
        or not np.isfinite(cloud[:, :3]).all()
        or not np.isfinite(mount).all()
        or not np.allclose(mount[3], [0, 0, 0, 1])
        or not np.allclose(mount[:3, :3].T @ mount[:3, :3], np.eye(3), atol=1e-4)
    ):
        return False
    lane = old["lane"]
    centre = old["position"]
    rear = new["position"] - new["length"] / 2
    if rear < centre + old["length"] / 2 + 0.25:
        return False
    start = (mount[:2, 3] * [1, -1] - gate.center) @ gate.axes
    if start[0] >= centre - old["length"] / 2:
        return False
    xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
    u, v = ((xyz[:, :2] * [1, -1] - gate.center) @ gate.axes).T
    z = xyz[:, 2]
    corridor = (abs(v - lane) < 1.15) & (z > 0.18) & (z < 3.3)
    if np.any(corridor & (u >= centre - old["length"] / 2 - 0.4) & (u < rear - 0.3)):
        return False
    hit = corridor & (abs(u - rear) < 0.65)
    if hit.sum() < 6:
        return False

    # Use the volume rather than the silhouette in one arbitrary slice.
    # Require rays crossing both the centre and front half of the old body,
    # with independent support to the left and right of the centreline.
    def section(at):
        t = (at - start[0]) / (u[hit] - start[0])
        y = start[1] + t * (v[hit] - start[1]) - lane
        height = mount[2, 3] + t * (z[hit] - mount[2, 3])
        return y, (height > 0.3) & (height < 1.25) & (abs(y) < 0.8)

    _, middle = section(centre)
    y, front = section(centre + 0.25 * old["length"])
    inside = middle & front
    return bool((inside & (y < -0.05)).sum() >= 2 and (inside & (y > 0.05)).sum() >= 2)


def stable(t):
    return (
        t["age"] == 0
        and t["hits"] >= 6
        and 0 <= t["sigma"] <= 0.2
        and -0.12 <= t["speed"] <= 3.5
        and math.isfinite(t["position"])
        and 3.5 <= t["length"] <= 4.5
    )


class LeadLink:
    """Require continuous positive evidence before transferring a pending ID."""

    def __init__(self, side):
        if side not in (-1, 1):
            raise ValueError("Unknown lane side")
        self.lane = side * 3.25
        self.last = None
        self.anchor = None
        self.gap = False
        self.candidate = None
        self.confirmed = 0

    def _reset(self):
        self.anchor = self.candidate = None
        self.confirmed = 0
        self.gap = False

    def update(self, row, pending, witness, *, missing):
        """Consume the post-control tick. A match takes effect next tick."""
        frame, stamp = row["frame"], row["sensor_stamp"]
        consecutive = self.last is None or (
            frame == self.last[0] + 1 and 0.04 <= stamp - self.last[1] <= 0.06
        )
        self.last = frame, stamp
        if not (
            consecutive
            and math.isfinite(stamp)
            and row["branch_active"]
            and not row["returned"]
            and row["state"] == "RUNNING"
            and row["action"] == "yield"
            and abs(row["speed"]) <= 0.02
            and abs(row["observed_speed"]) <= 0.02
        ):
            self._reset()
            return None
        tracks = row["tracks"]
        near = [t for t in tracks if t["lane"] == self.lane]
        if missing:
            if self.candidate is not None or row["detections"]:
                self._reset()
            self.gap = self.anchor is not None
            return None
        detections = [d for d in row["detections"] if d["lane"] == self.lane]
        fresh = [t for t in near if t["age"] == 0]
        if len(fresh) != 1 or len(detections) != 1 or row["unresolved"]:
            self._reset()
            return None
        lead = fresh[0]
        key = lead["id"]
        if not self.gap:
            self.anchor = (
                (stamp, lead.copy())
                if len(near) == 1 and pending == {key} and stable(lead)
                else None
            )
            return None

        then, old = self.anchor
        prior = old["id"]
        elapsed = stamp - then
        delta = lead["position"] - old["position"]
        if (
            key == prior
            or pending != {prior, key}
            or not 0 < elapsed <= 5.5
            or not 0 < delta <= 3.5 * elapsed + 0.4
            or abs(lead["length"] - old["length"]) > 0.25
            or not abs(detections[0]["position"] - lead["position"]) <= 0.35
            or any(t["id"] not in (prior, key) for t in near)
        ):
            self._reset()
            return None
        if self.candidate is not None:
            progression = lead["position"] - self.candidate["position"]
            if self.candidate["id"] != key or not -0.12 <= progression <= 0.32:
                self._reset()
                return None
        self.candidate = lead.copy()
        # Count fresh rays while the old prediction is coasting, but
        # never transfer a pending ID while both tracks are present.
        live = [t for t in tracks if t["id"] != prior]
        if (
            len(live) != 2
            or {t["lane"] for t in live} != {-3.25, 3.25}
            or not all(stable(t) for t in live)
            or lead["speed"] < 0.45
            or row["veto"] != [prior]
            or row["entry"]["status"] != "occupied"
        ):
            self.confirmed = 0
            return None
        seen = bool(witness(old, lead))
        self.confirmed = self.confirmed + 1 if seen else 0
        linked = self.confirmed >= 6 and len(tracks) == len(live)
        event = dict(previous=prior, current=key, clear=seen, frames=self.confirmed, linked=linked)
        if linked:
            # The new ID is already tracked and subject to all normal gap checks.
            pending.remove(prior)
            self._reset()
        return event
