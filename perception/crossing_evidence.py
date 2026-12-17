"""Evidence of free space on a calibrated, flat CARLA crossing."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Evidence:
    camera: str = "unknown"
    lidar: str = "unknown"
    covered_cells: int = 0
    elevated_returns: int = 0
    foreground: float = 0.0


class Crossing:
    """A surveyed 3 by 4.6 m rectangle in the AVLite XY frame."""

    def __init__(self, x, y, heading):
        self.center = np.array([x, y])
        c, s = math.cos(heading), math.sin(heading)
        self.axes = np.array([[c, -s], [s, c]])
        grid = np.stack(
            np.meshgrid(np.linspace(-1.5, 1.5, 19), np.linspace(-2.3, 2.3, 35)), axis=-1
        )
        self.xy = self.center + grid.reshape(-1, 2) @ self.axes.T

    def camera(self, bgr, inverse, fov):
        """Compare the road patch with same-row road colours on the empty pad."""
        if bgr is None or inverse is None or not 0 < fov < 180:
            return "unknown", 0.0
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or inverse.shape != (4, 4):
            return "unknown", 0.0
        h, w = bgr.shape[:2]
        xyz = np.column_stack([self.xy[:, 0], -self.xy[:, 1], np.zeros(len(self.xy))])
        view = xyz @ inverse[:3, :3].T + inverse[:3, 3]
        if not np.isfinite(view).all() or view[:, 0].min() < 0.5:
            return "unknown", 0.0
        f = w / 2 / math.tan(math.radians(fov / 2))
        uv = np.column_stack(
            [w / 2 + f * view[:, 1] / view[:, 0], h / 2 - f * view[:, 2] / view[:, 0]]
        )
        if (
            uv.min() < 1
            or uv[:, 0].max() > w - 2
            or uv[:, 1].max() > h - 2
            or np.ptp(uv[:, 0]) < 18
            or np.ptp(uv[:, 1]) < 5
        ):
            return "unknown", 0.0
        u, v = np.rint(uv).astype(int).T
        pixels = bgr[v, u].astype(float)
        # The untextured pad is achromatic. A covered or saturated lens
        # cannot certify free space, even when the LiDAR sees the road.
        if np.ptp(bgr) < 20 or not 4 < np.median(pixels) < 245:
            return "unknown", 0.0
        rows, indices = np.unique(v, return_inverse=True)
        background = np.median(bgr[rows, ::8], axis=1)[indices]
        fg = float(
            np.mean((np.max(abs(pixels - background), axis=1) > 10) | (np.ptp(pixels, axis=1) > 6))
        )
        return ("occupied" if fg >= 0.04 else "clear" if fg <= 0.01 else "unknown"), fg

    def lidar(self, cloud, mount):
        """Require actual road returns throughout the gate, never just empty rays."""
        if (
            cloud is None
            or mount is None
            or cloud.ndim != 2
            or cloud.shape[1] < 3
            or mount.shape != (4, 4)
            or not np.isfinite(mount).all()
            or not np.isfinite(cloud[:, :3]).all()
        ):
            return "unknown", 0, 0
        # Remove roof and bonnet returns inside the mounting vehicle.
        cloud = cloud[(abs(cloud[:, 0]) > 2.0) | (abs(cloud[:, 1]) > 0.9)]
        xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
        xyz[:, 1] *= -1
        uv = (xyz[:, :2] - self.center) @ self.axes
        keep = (abs(uv[:, 0]) < 1.5) & (abs(uv[:, 1]) < 2.3)
        height = xyz[keep, 2]
        raised = int(np.count_nonzero((height >= 0.15) & (height <= 3.0)))
        ground = uv[keep][abs(height) < 0.08]
        hist = np.histogram2d(*ground.T, bins=(2, 4), range=((-1.5, 1.5), (-2.3, 2.3)))[0]
        covered = int((hist >= 2).sum())
        state = (
            "occupied" if raised >= 3 else "clear" if covered == 8 and raised == 0 else "unknown"
        )
        return state, covered, raised

    def measure(self, bgr, inverse, cloud, mount, fov=100.0):
        camera, fg = self.camera(bgr, inverse, fov)
        lidar, covered, raised = self.lidar(cloud, mount)
        return Evidence(camera, lidar, covered, raised, fg)


class CrossingGuard:
    """Latch a single crossing conflict until a continuous clear interval."""

    def __init__(self, *, recover=True):
        self.recover = recover
        self.missing = False
        self.seen = False
        self.clear_frames = 0
        self.frame = None
        self.release_frame = None
        self.reason = "initializing"

    def update(self, frame, evidence, track_present):
        if self.frame is not None and frame <= self.frame:
            self.clear_frames = 0
            self.reason = "stale"
            return True
        if self.frame is None or frame != self.frame + 1:
            self.clear_frames = 0
        self.frame = frame
        if track_present:
            self.seen = True
            self.missing = False
        elif track_present is None and self.seen:
            self.missing = True
        if track_present or "occupied" in (evidence.camera, evidence.lidar):
            self.reason = "occupied"
        elif evidence.camera != "clear" or evidence.lidar != "clear":
            self.reason = "unobserved"
        elif self.missing and not self.recover:
            self.reason = "lost_track"
        else:
            self.clear_frames += 1
            if self.clear_frames >= 11:
                if self.missing:
                    self.release_frame = frame
                self.missing = self.seen = False
                self.reason = "clear"
                return False
            self.reason = "confirming"
            return True
        self.clear_frames = 0
        return True
