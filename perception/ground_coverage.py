"""Short-lived ground coverage for a fixed, world-aligned sensor grid."""

import math


class GroundCoverage:
    """Retain per-cell ground observations only across consecutive unobstructed scans."""

    def __init__(self, count: int, lifetime: float = 0.25):
        if count < 1 or not 0 < lifetime <= 0.3:
            raise ValueError("Invalid grid or lifetime")
        self.count = count
        self.lifetime = lifetime
        self.last = None
        self.seen = [None] * count

    def update(self, stamp: float, hits, visible: bool, elevated: int) -> int:
        hits = list(hits)
        stale = not math.isfinite(stamp) or (self.last is not None and stamp <= self.last)
        if stale or (self.last is not None and stamp - self.last > 0.15):
            self.seen = [None] * self.count
        if stale:
            return 0
        self.last = stamp
        if (
            not visible
            or elevated != 0
            or len(hits) != self.count
            or not all(math.isfinite(h) and h >= 0 for h in hits)
        ):
            self.seen = [None] * self.count
            return 0
        for i, n in enumerate(hits):
            if n >= 2:
                self.seen[i] = stamp
        return sum(t is not None and stamp - t <= self.lifetime for t in self.seen)
