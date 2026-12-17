"""Compare two admissible low-speed paths before replacing the current one."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from shapely.geometry import LineString, Point

from .moving_handover import body_polygon


@dataclass(frozen=True)
class ReviewLimits:
    gain: float = 0.10
    max_loss: float = 0.05
    horizon: float = 16.0
    clearance_cap: float = 2.0


@dataclass(frozen=True)
class Margins:
    traffic: float
    stopping: float


def margins(route, ego, actors, area, limits):
    """Estimate moving clearance and road-edge margin after retained-steering stops."""
    xy = np.asarray(route.path, float)
    line = LineString(xy)
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.any(ds < 1e-6) or not np.isfinite(ds).all() or area.is_empty:
        raise ValueError("Invalid route")
    arc = np.r_[0.0, np.cumsum(ds)]
    start = line.project(Point(ego.x, ego.y))
    angles = np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    angles = np.r_[angles, angles[-1]]
    curvature = np.gradient(angles, arc)
    v = max(0.5, ego.velocity, max(route.velocity))
    traffic = stopping = limits.clearance_cap
    edge = area.boundary
    for d in np.arange(0.0, min(limits.horizon, arc[-1] - start) + 1e-8, 0.5):
        s = start + d
        x, y = [np.interp(s, arc, q) for q in xy.T]
        yaw, k = np.interp(s, arc, angles), np.interp(s, arc, curvature)
        if d == 0:
            x, y, yaw = ego.x, ego.y, ego.theta
        body = body_polygon(x, y, yaw, ego.length, ego.width)
        for a in actors:
            travel = a.velocity * d / v
            other = body_polygon(
                a.x + travel * math.cos(a.theta),
                a.y + travel * math.sin(a.theta),
                a.theta,
                a.length,
                a.width,
            )
            traffic = min(traffic, body.distance(other))
        # Same stopping model as the mandatory cancellation guard. This score
        # measures spare room at rest and never authorizes a maneuver.
        speed = min(v, math.sqrt(0.8**2 + 2 * max(0.0, arc[-1] - s - 0.15)) - 0.8)
        if d == 0:
            speed = max(speed, ego.velocity)
        length = 0.8 * speed + speed**2 / 4
        half = k * length / 2
        chord = length * np.sinc(half / np.pi)
        stopped = body_polygon(
            x + chord * math.cos(yaw + half),
            y + chord * math.sin(yaw + half),
            yaw + 2 * half,
            ego.length,
            ego.width,
        )
        stopping = min(stopping, stopped.distance(edge) if area.covers(stopped) else 0.0)
    return Margins(float(traffic), float(stopping))


def decide(current, candidate, limits=ReviewLimits()):
    delta = (candidate.traffic - current.traffic, candidate.stopping - current.stopping)
    if not all(map(math.isfinite, delta)):
        return "invalid_margin"
    if delta[1] < -limits.max_loss:
        return "less_braking_room"
    if delta[0] < -limits.max_loss:
        return "less_traffic_room"
    if max(delta) < limits.gain:
        return "no_material_gain"
    return "clear"


def evaluate(active, proposal, ego, actors, area, limits=ReviewLimits()):
    tracks = tuple(actors)
    values = [ego.x, ego.y, ego.theta, ego.velocity, ego.width, ego.length]
    for a in tracks:
        values.extend((a.x, a.y, a.theta, a.velocity, a.length, a.width))
    if not np.isfinite(values).all() or not area.is_valid or area.is_empty:
        return dict(reason="invalid_margin")
    if max(proposal.velocity) < max(active.velocity) - 1e-6:
        return dict(reason="lower_speed_cap")
    before = margins(active, ego, tracks, area, limits)
    after = margins(proposal, ego, tracks, area, limits)
    return dict(
        reason=decide(before, after, limits), current=asdict(before), candidate=asdict(after)
    )
