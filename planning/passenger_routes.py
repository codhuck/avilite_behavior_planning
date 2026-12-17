"""Surveyed approaches, timed branches and stopped parking handovers."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from ..parking.planner import ParkingRequest, ParkingType
from ..parking.precomputed import ParkingSolution, validate_clear


@dataclass(frozen=True)
class Bay:
    side: int
    shape: Polygon
    goal: tuple
    mode: str

    def request(self, area):
        return ParkingRequest(self.goal, self.shape, area, ParkingType(self.mode))


@dataclass(frozen=True)
class Campus:
    name: str
    fork: float
    entrances: dict
    stops: dict
    stage: float
    area: Polygon
    bays: dict

    def __post_init__(self):
        if set(self.entrances) != set(self.stops) or not self.stops or not self.area.is_valid:
            raise ValueError("Inconsistent survey")
        for x, y in self.stops.values():
            if not 0 < self.fork < x < self.stage or not math.isfinite(y):
                raise ValueError("Stops must be beyond the fork and before parking")


@dataclass(frozen=True)
class NearStop:
    """A surveyed drop-off on the approach, revalidated by the route adapter."""

    key: str
    last_switch: float
    seconds: float
    reason: str

    def __post_init__(self):
        if not self.key or not math.isfinite(self.last_switch):
            raise ValueError("Invalid stop or branch position")
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Invalid stop travel time")
        if self.reason not in ("all_exits_blocked", "signal_delay"):
            raise ValueError("Missing reason for early drop-off")


@dataclass(frozen=True)
class Scene:
    stamp: float
    obstacles: tuple = ()
    unknown: tuple = ()
    colors: dict | None = None
    pedestrian_m: float | None = None
    passing_forbidden: bool = False
    visible_m: float | None = None

    following: bool = False
    # An empty tuple means the approach has been checked and is clear.
    # None means the adapter does not provide junction observations.
    occupied_exits: tuple[str, ...] | None = None
    blocked_exits: tuple[str, ...] = ()
    near_stop: NearStop | None = None
    pull_in_blocked: bool = False

    def __post_init__(self):
        if not set(self.blocked_exits).issubset(self.occupied_exits or ()):
            raise ValueError("Blocked exits must be observed as occupied")
        if any(
            v is not None and (not math.isfinite(v) or v < 0)
            for v in (self.pedestrian_m, self.visible_m)
        ):
            raise ValueError("Invalid observation distance")
        if not math.isfinite(self.stamp) or any(
            o.is_empty or not o.is_valid for o in self.obstacles
        ):
            raise ValueError("Invalid observation")

    def available(self, shape, key):
        if key in self.unknown:
            return "unknown"
        return "occupied" if any(shape.intersects(o) for o in self.obstacles) else "free"


def path(*points):
    """Forward-only common road and smooth, zero-slope takeoffs on the campus pad."""
    parts = []
    for (x, y), (u, v) in zip(points, points[1:]):
        dx = u - x
        if dx <= 0 or 6 * abs(v - y) / dx**2 > 0.19:
            raise ValueError("Road outside turn limits")
        t = np.linspace(0.0, 1.0, math.ceil(dx / 0.05) + 1)
        q = np.column_stack(
            (
                x + t * dx,
                y + (v - y) * (3 * t * t - 2 * t**3),
                np.arctan(6 * (v - y) * t * (1 - t) / dx),
            )
        )
        parts.append(q if not parts else q[1:])
    return np.concatenate(parts)


def distance(poses):
    return float(np.linalg.norm(np.diff(np.asarray(poses)[:, :2], axis=0), axis=1).sum())


def branches(site):
    return {
        k: (path((0, 0), (site.fork, 0), pos), path(pos, (site.stage, 0)))
        for k, pos in site.stops.items()
    }


class Preparation:
    """Immutable survey geometry only. Occupancy is checked at consumption time."""

    def __init__(self, site):
        self.site = site
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="passenger-routes")
        self.job = None

    def submit(self, version):
        if self.job:
            self.job.cancel()
        self.key = (self.site.name, version)
        self.job = self.pool.submit(branches, self.site)

    def poll(self, version):
        if self.job and self.job.done() and self.key == (self.site.name, version):
            return self.job.result()
        return None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def rollback(planner, area, hazards):
    """Build the inverse of only the traversed geometry, never replay actuator signals."""
    ego = planner.pm.ego_vehicle
    if planner.poses is None or abs(ego.velocity) > 0.02:
        raise ValueError("rollback_before_stop")
    segments = list(planner.export_solution().segments)
    active = planner._segment
    direction, poses = segments[active]
    poses = np.asarray(poses)
    idx = int(np.argmin(np.linalg.norm(poses[:, :2] - [ego.x, ego.y], axis=1)))
    prefix = segments[:active]
    if idx:
        prefix.append((direction, poses[: idx + 1]))
    if not prefix:
        raise ValueError("empty_prefix")
    reverse = ParkingSolution([(-d, ps[::-1]) for d, ps in reversed(prefix)])
    goal = tuple(reverse.segments[-1][1][-1])
    from ..parking.planner import footprint

    bay = footprint(goal, ego.length, ego.width, 0.45)
    req = ParkingRequest(goal, bay, area)
    reverse.validate(req, ego, hazards)
    return req, reverse, sum(distance(ps) for _, ps in reverse.segments)


def check_road(poses, area, ego, obstacles):
    validate_clear(poses, area, ego.length, ego.width, obstacles)
