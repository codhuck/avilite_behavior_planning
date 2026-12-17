"""All-around LiDAR ground coverage and obstruction checks on a known road."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class EntryEvidence:
    status: str
    covered: int
    raised: int
    required: int = 0


class BranchScan:
    def __init__(self, path):
        self.path = np.array(path, dtype=float, copy=True)
        if (
            self.path.ndim != 2
            or self.path.shape[1] != 2
            or len(self.path) < 3
            or not np.isfinite(self.path).all()
        ):
            raise ValueError("Invalid branch centreline")
        self.arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]
        self.tree = cKDTree(self.path)
        tangent = np.gradient(self.path, axis=0)
        if np.min(np.linalg.norm(tangent, axis=1)) < 1e-6 or np.min(np.diff(self.arc)) < 1e-6:
            raise ValueError("Degenerate branch tangent")
        self.normal = (
            np.column_stack((-tangent[:, 1], tangent[:, 0]))
            / np.linalg.norm(tangent, axis=1)[:, None]
        )

    def measure(self, cloud, mount):
        if (
            not isinstance(cloud, np.ndarray)
            or not isinstance(mount, np.ndarray)
            or mount.shape != (4, 4)
            or cloud.ndim != 2
            or cloud.shape[1] < 3
            or not np.isfinite(mount).all()
            or not np.allclose(mount[3], [0, 0, 0, 1])
            or not np.allclose(mount[:3, :3].T @ mount[:3, :3], np.eye(3), atol=1e-4)
            or not np.isfinite(cloud[:, :3]).all()
        ):
            return EntryEvidence("unknown", 0, 0)
        origin = mount[:2, 3] * [1, -1]
        _, i = self.tree.query(origin)
        progress = self.arc[i]
        cloud = cloud[(abs(cloud[:, 0]) > 2.0) | (abs(cloud[:, 1]) > 0.95)]
        xyz = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
        xyz[:, 1] *= -1
        raised = xyz[(xyz[:, 2] > 0.15) & (xyz[:, 2] < 3.3), :2]
        d, near = self.tree.query(raised)
        count = int(
            np.count_nonzero(
                (d <= 3.85) & (self.arc[near] >= progress - 1) & (self.arc[near] <= progress + 14)
            )
        )
        # Demand actual road returns in three strips. An empty point cloud
        # cannot certify a turn. Include a 3 m terminal footprint and keep
        # at least one row beyond the near blind zone.
        steps = np.arange(4.0, min(12.0, max(4.0, self.arc[-1] - progress + 3.0)) + 1e-6, 2.0)
        indices = np.minimum(len(self.arc) - 1, np.searchsorted(self.arc, progress + steps))
        line = self.path[indices].copy()
        line += (
            np.maximum(0, progress + steps - self.arc[-1])[:, None]
            * self.normal[-1, ::-1]
            * [1, -1]
        )
        xy = (
            line[:, None, :]
            + self.normal[indices, None, :] * np.array([-1.15, 0, 1.15])[None, :, None]
        )
        ground = xyz[abs(xyz[:, 2]) < 0.08, :2]
        local = ground[np.sum((ground - origin) ** 2, axis=1) < 16**2]
        histogram = cKDTree(local).query_ball_point(xy.reshape(-1, 2), 0.65, return_length=True)
        covered = int(np.sum(histogram >= 2))
        return EntryEvidence(
            "occupied"
            if count >= 3
            else "clear"
            if covered == len(histogram) and not count
            else "unknown",
            covered,
            count,
            len(histogram),
        )
