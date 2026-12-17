"""Early positive obstruction evidence beyond the normal clearance window."""

from dataclasses import replace

import numpy as np

from .fork_entry import BranchScan


class ObstructionScan(BranchScan):
    def measure(self, cloud, mount):
        local = super().measure(cloud, mount)
        if not local.required or local.status == "occupied":
            return local
        outside = (abs(cloud[:, 0]) > 2.0) | (abs(cloud[:, 1]) > 0.95)
        xyz = cloud[outside, :3] @ mount[:3, :3].T + mount[:3, 3]
        raised = xyz[(xyz[:, 2] > 0.15) & (xyz[:, 2] < 3.3), :2] * [1, -1]
        progress = self.arc[self.tree.query(mount[:2, 3] * [1, -1])[1]]
        d, nearest = self.tree.query(raised)
        ahead = self.arc[nearest] - progress
        count = int(np.count_nonzero((d <= 2.5) & (ahead > 14) & (ahead <= 25)))
        # A distant return can veto motion. Its absence never certifies free space.
        if count >= 6:
            return replace(local, status="occupied", raised=local.raised + count)
        return local
