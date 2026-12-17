"""End-on measurements of the compact cars on the surveyed crossing rig."""

import numpy as np

from .crossing_tracks import Detection, detect
from .occluded_identity import ScreenMemory


def detect_faces(cloud, mount, gate, longitudinal=False):
    """Supplement full-length detections only in the side-looking blind interval."""
    found = detect(cloud, mount, gate, longitudinal)
    if (
        longitudinal
        or cloud is None
        or mount is None
        or mount.shape != (4, 4)
        or cloud.ndim != 2
        or cloud.shape[1] < 3
        or not np.isfinite(mount).all()
        or not np.isfinite(cloud[:, :3]).all()
    ):
        return found
    origin = (mount[:2, 3] * [1, -1] - gate.center) @ gate.axes
    for lane in (0.0, 4.5, 9.0):
        if abs(origin[0] - lane) > 2.6 or any(d.lane == lane for d in found):
            continue
        xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
        xyz[:, 1] *= -1
        elevated = xyz[(xyz[:, 2] > 0.2) & (xyz[:, 2] < 3.3)]
        uv = (elevated[:, :2] - gate.center) @ gate.axes
        for sign in (-1, 1):
            distance = sign * (uv[:, 1] - origin[1])
            mask = (abs(uv[:, 0] - lane) < 1.15) & (distance > 1.3) & (distance < 9)
            if mask.sum() < 30 or elevated[mask, 2].max() > 2.25:
                continue
            nearest = float(np.min(distance[mask]))
            face = uv[mask & (distance < nearest + 0.45), 0]
            if (
                len(face) < 20
                or np.ptp(face) < 1.0
                or face.min() > lane - 0.3
                or face.max() < lane + 0.3
            ):
                continue
            # Retain a conservative near edge. Do not feed the centroid of
            # a shrinking roof patch into the velocity estimate.
            pos = origin[1] + sign * (nearest + 1.7)
            found.append(Detection(lane, float(pos), 4.0, len(face)))
    return found


class SideMemory(ScreenMemory):
    """An expired near-side track needs fresh, unambiguous evidence to clear."""

    def __init__(self):
        super().__init__()
        self.watch = {}

    def step(self, stamp, detections, ego_u, ego_v):
        tracks = super().step(stamp, detections, ego_u, ego_v)
        for key, (lane, position) in list(self.watch.items()):
            if ego_u > lane + 4:
                del self.watch[key]
                continue
            if any(t["id"] == key for t in tracks):
                continue
            same = [t for t in tracks if t["lane"] == lane]
            if (
                len(same) == 1
                and not same[0]["age"]
                and same[0]["hits"] >= 6
                and abs(same[0]["position"] - position) < 0.6
                and same[0]["length"] < 6
            ):
                del self.watch[key]
            else:
                self.unresolved.add(key)
        for t in tracks:
            if t["age"] or t["hits"] < 6 or t["length"] >= 6:
                continue
            if abs(t["position"]) <= 8 and ego_u <= t["lane"] + 4:
                self.watch[t["id"]] = (t["lane"], t["position"])
            else:
                self.watch.pop(t["id"], None)
        return tracks
