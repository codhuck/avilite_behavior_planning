"""Bounded constant-velocity clearance guard, independent of task selection.

Consumes current tracked footprints, not actor schedules. This conservative
guard yields and resumes; it does not generate an evasive trajectory or claim
robustness to unobserved actors and arbitrary future accelerations.
"""

import math
from dataclasses import dataclass

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..parking.planner import footprint
from .mission_runtime import MotionHoldTask, hold_motion, release_motion


@dataclass(frozen=True)
class MovingFootprint:
    identity: str
    polygon: Polygon
    vx: float
    vy: float

    def __post_init__(self):
        if (
            not self.identity
            or self.polygon.is_empty
            or not self.polygon.is_valid
            or self.polygon.area <= 0
            or not np.isfinite([self.vx, self.vy]).all()
        ):
            raise ValueError("Tracked actors need valid footprints and finite velocity")

    def swept(self, horizon, margin):
        end = translate(self.polygon, self.vx * horizon, self.vy * horizon)
        return unary_union([self.polygon, end]).convex_hull.buffer(margin)


class DynamicClearanceTask(MotionHoldTask):
    """Yield before a predicted crossing, then require a continuously clear gap."""

    def __init__(self, horizon=3.0, clear_time=0.5, margin=0.5, cruise_speed=1.2):
        if not np.isfinite([horizon, clear_time, margin, cruise_speed]).all() or not (
            0.5 <= horizon <= 5
            and 0 <= clear_time <= 3
            and 0.1 <= margin <= 2
            and 0 < cruise_speed <= 2
        ):
            raise ValueError("Invalid dynamic clearance bounds")
        self.horizon, self.clear_time = horizon, clear_time
        self.margin, self.cruise_speed = margin, cruise_speed
        self.stamp, self.tracks = None, None
        self.clear_since = None
        self.state, self.reason = "UNKNOWN", "awaiting_tracks"
        self.events = []
        self.conflicts = []

    def observe(self, tracks, stamp):
        if not math.isfinite(stamp) or (self.stamp is not None and stamp < self.stamp):
            raise ValueError("Track timestamps must be finite and ordered")
        tracks = None if tracks is None else tuple(tracks)
        if tracks is not None and (
            any(not isinstance(t, MovingFootprint) for t in tracks)
            or len({t.identity for t in tracks}) != len(tracks)
        ):
            raise ValueError("Unique tracked actor identities required")
        self.tracks, self.stamp = tracks, stamp

    def conflicts_with(self, ego, poses):
        current = (ego.x, ego.y, ego.theta)
        bodies = [footprint(current, ego.length, ego.width)]
        if poses is not None and len(poses):
            poses = np.asarray(poses)
            start = int(np.argmin(np.linalg.norm(poses[:, :2] - current[:2], axis=1)))
            remaining = poses[start:]
            distance = np.r_[
                0.0, np.cumsum(np.linalg.norm(np.diff(remaining[:, :2], axis=0), axis=1))
            ]
            # Include the stopping distance even if the chosen task speeds up.
            speed = max(abs(ego.velocity), self.cruise_speed)
            reach = speed * self.horizon + speed**2 / 3 + 2.0
            bodies.extend(
                footprint(p, ego.length, ego.width) for p in remaining[distance <= reach][::3]
            )
        corridor = unary_union(bodies)
        return [
            t.identity
            for t in self.tracks
            if corridor.intersects(t.swept(self.horizon, self.margin))
        ]

    def before_step(self, ex, *, tasks_enabled=True):
        now = ex.elapsed_sim_time
        valid = (
            tasks_enabled
            and self.tracks is not None
            and self.stamp is not None
            and 0 <= now - self.stamp <= 0.3
        )
        conflicts = (
            self.conflicts_with(ex.pm.ego_vehicle, getattr(ex.local_planner, "poses", None))
            if valid
            else []
        )
        self.conflicts = conflicts
        if not valid or conflicts:
            self.clear_since = None
            state, reason = (
                ("YIELD", "predicted_crossing") if valid else ("UNKNOWN", "stale_or_missing_tracks")
            )
            hold_motion(ex, self, reason)
        else:
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since + 1e-9 < self.clear_time:
                state, reason = "YIELD", "checking_clear_gap"
                hold_motion(ex, self, reason)
            else:
                state, reason = "CLEAR", "observed_clear"
                release_motion(ex, self)
        if (state, reason) != (self.state, self.reason):
            self.events.append(
                dict(time=float(now), state=state, reason=reason, actors=list(conflicts))
            )
        self.state, self.reason = state, reason

    def execute(self, ex, event=None):
        self.before_step(ex)

    def filter_command(self, ex, command, dt):
        self.before_step(ex, tasks_enabled=getattr(ex, "call_tasks", True))
        return super().filter_command(ex, command, dt)
