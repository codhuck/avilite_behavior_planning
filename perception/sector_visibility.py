"""Offline visibility checks for calibrated horizontal laser scanners."""

from dataclasses import dataclass

import numpy as np


def cells(x0, x1, y0, y1, nx, ny):
    """Return rectangular cells ordered like a flattened histogram2d."""
    x = np.linspace(x0, x1, nx + 1)
    y = np.linspace(y0, y1, ny + 1)
    return np.array(
        [[left, b, right, t] for left, right in zip(x, x[1:]) for b, t in zip(y, y[1:])]
    )


def first_echo(points):
    """Keep the nearest positive return per bearing from one planar scan."""
    xy = np.asarray(points, dtype=float)[:, :2]
    length = np.linalg.norm(xy, axis=1)
    ids = np.flatnonzero(np.isfinite(length) & (length > 0))
    xy = xy[ids[np.argsort(length[ids])]]
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    # The recorded LMS scanner has a 0.25 degree pitch. Cartesian float
    # conversion can otherwise separate the echoes from a single pulse.
    _, first = np.unique(np.rint(np.degrees(angle) * 4), return_index=True)
    return xy[first]


def traversal_counts(grid, origin, returns):
    """Count beams through cell interiors, ending beyond the cell.

    A return inside a cell never establishes visibility through it. The
    intersections are clipped to the finite segment, not the entire ray.
    """
    grid = np.asarray(grid, dtype=float)
    origin = np.asarray(origin, dtype=float)
    delta = np.asarray(returns, dtype=float) - origin
    if not np.isfinite(origin).all() or not np.isfinite(delta).all():
        return np.zeros(len(grid), dtype=int)
    length = np.linalg.norm(delta, axis=1)
    # Limit each return to the first surface and exclude grazing contact.
    parallel = np.abs(delta) < 1e-9
    lower = grid[:, None, :2] + 0.1 - origin
    upper = grid[:, None, 2:] - 0.1 - origin
    outside = (parallel & ((lower > 0) | (upper < 0))).any(axis=2)
    direction = np.where(parallel, 1, delta)
    t1, t2 = lower / direction, upper / direction
    enter = np.where(parallel, -np.inf, np.minimum(t1, t2)).max(axis=2)
    exit_at = np.where(parallel, np.inf, np.maximum(t1, t2)).min(axis=2)
    chord = (exit_at - np.maximum(enter, 0)) * np.where(length > 0, length, 1)
    return ((~outside) & (exit_at < 1) & (chord >= 0.4)).sum(axis=1)


def under_body(grid, position, heading, length, width):
    """All four corners must be strictly inside the oriented footprint."""
    c, s = np.cos(heading), np.sin(heading)
    corners = grid[:, [[0, 1], [0, 3], [2, 1], [2, 3]]]
    local = (corners - position) @ np.array([[c, -s], [s, c]])
    return (np.abs(local) < np.array([length, width]) / 2).all(axis=(1, 2))


@dataclass(frozen=True)
class SectorEvidence:
    status: str
    covered: int
    returns: int
    upstream: int
    source_count: int
    # None means an invalid observation or a veto. An empty tuple means
    # every sector was measured on this scan, without history or body masks.
    missing_now: tuple[int, ...] | None = None
    observed_at: float | None = None


class SectorMonitor:
    """Fuse ground observations with finite planar rays in a common route frame."""

    def __init__(self, grid, upstream=()):
        self.count = len(grid)
        self.grid = np.vstack([grid, upstream]) if len(upstream) else np.asarray(grid)
        self.last = None
        self.seen = np.full(len(self.grid), -np.inf)

    def update(self, now, scans, ground, elevated, camera_conflict, body=None):
        """Use current endpoints as vetoes, even in previously covered cells."""
        stale = not np.isfinite(now) or (self.last is not None and now <= self.last)
        if stale or (self.last is not None and now - self.last > 0.15):
            self.seen.fill(-np.inf)
        if stale:
            return SectorEvidence("unknown", 0, 0, 0, 0)
        self.last = now
        evidence = np.zeros(len(self.grid), dtype=int)
        near = far = sources = 0
        for origin, points in scans:
            if not len(points) or not np.isfinite(points).all() or not np.isfinite(origin).all():
                continue
            sources += 1
            inside = ((points >= self.grid[:, None, :2]) & (points <= self.grid[:, None, 2:])).all(
                axis=2
            )
            near += int(inside[: self.count].any(axis=0).sum())
            far += int(inside[self.count :].any(axis=0).sum())
            evidence += traversal_counts(self.grid, origin, points)
        ground = np.asarray(ground).ravel()
        invalid = len(ground) != self.count or not np.isfinite(ground).all() or (ground < 0).any()
        if near or far or elevated or camera_conflict or sources < 2 or invalid:
            self.seen.fill(-np.inf)
            state = "occupied" if near + far + elevated >= 3 else "unknown"
            return SectorEvidence(state, 0, near, far, sources)
        # Two different traversals or the original VLP ground criterion.
        current = evidence >= 2
        current[: self.count] |= ground >= 2
        self.seen[current] = now
        verified = now - self.seen <= 0.25
        # Only the covered part of the vehicle footprint can be excluded.
        # It must never seed history for later scans.
        if body is not None:
            verified[: self.count] |= body[: self.count]
        clear = verified.all() and current.any()
        missing = tuple(map(int, np.flatnonzero(~current)))
        return SectorEvidence(
            "clear" if clear else "unknown", int(verified.sum()), 0, 0, sources, missing, now
        )
