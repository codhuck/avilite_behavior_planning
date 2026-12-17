"""Observation history for the experimental bend yield condition."""

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point

from .departure_conflict import possible_departure
from .moving_handover import body_polygon


@dataclass
class _Track:
    x: float
    y: float
    seen: float
    state: str = "watch"
    quiet_since: float | None = None


class DepartureMonitor:
    """Give a stationary neighbour time to move before entering its projected path."""

    def __init__(self):
        self.tracks = {}
        self.stamp = -math.inf

    def observe_on_approach(self, key, track, now):
        """The original policy starts its quiet interval only after stopping."""

    @property
    def holding(self):
        return any(t.state in ("observe", "departing") for t in self.tracks.values())

    def update(self, route, ego, actors, context):
        now = context.observed_at
        if not context.fresh() or now <= self.stamp:
            return self.holding
        self.stamp = now
        progress = route.project(Point(ego.x, ego.y))
        actors = tuple(actors)
        visible = {a.agent_id for a in actors}
        for key, t in list(self.tracks.items()):
            if key not in visible:
                t.quiet_since = None
                if t.state not in ("departing", "observe") and now - t.seen > 0.3:
                    del self.tracks[key]
        for a in actors:
            key = a.agent_id
            track = self.tracks.get(key)
            if not np.isfinite([a.x, a.y, a.theta, a.velocity]).all():
                if track is not None:
                    track.quiet_since = None
                continue
            along = route.project(Point(a.x, a.y)) - progress
            if track is None:
                if along < -ego.length / 2 or not possible_departure(route, ego, [a]):
                    continue
                track = self.tracks[key] = _Track(a.x, a.y, now)
            if now - track.seen > 0.3 + 1e-8:
                track.quiet_since = None
            track.seen = now
            moved = abs(a.velocity) > 0.05 or math.hypot(a.x - track.x, a.y - track.y) > 0.1
            if moved:
                track.x, track.y = a.x, a.y
                track.quiet_since = None
                track.state = "departing"
            if track.state == "departing":
                ahead = (a.x - ego.x) * math.cos(a.theta) + (a.y - ego.y) * math.sin(a.theta)
                if ahead < -(ego.length + a.length) / 2 - 0.5:
                    track.state = "rear"
                elif ahead > (ego.length + a.length) / 2 + 0.5:
                    track.state = "passed"
                elif not moved and possible_departure(route, ego, [a]):
                    track.state = "observe"
                continue
            if track.state == "watch":
                self.observe_on_approach(key, track, now)
            if track.state == "watch" and along <= ego.length / 2:
                track.state = "observe"
            if track.state == "observe":
                if abs(ego.velocity) > 0.05:
                    track.quiet_since = None
                elif track.quiet_since is None:
                    track.quiet_since = now
                elif now - track.quiet_since >= 2.5 - 1e-8:
                    track.state = "parked_candidate"
        return self.holding


@dataclass(frozen=True)
class Refuge:
    actor_id: int
    path: np.ndarray
    center: tuple[float, float]
    heading: float


def find_refuge(points, ego, actor, area, clearance):
    """Try a smooth lateral offset beyond the crossing on a surveyed test pad."""
    points = np.asarray(points, dtype=float)
    axis = np.array([math.cos(actor.theta), math.sin(actor.theta)])
    normal = np.array([-axis[1], axis[0]])
    origin = np.array([actor.x, actor.y])
    lateral = (points - origin) @ normal
    sign = -np.sign(lateral[np.argmin(np.linalg.norm(points - origin, axis=1))])
    peak = np.argmax(sign * lateral)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    progress = LineString(points).project(Point(ego.x, ego.y))
    width = min(14, arc[-1] - arc[peak], arc[peak] - progress - 3)
    if width < 10 or sign * lateral[peak] < 1:
        return None
    weight = np.cos(np.clip((arc - arc[peak]) / width, -1, 1) * np.pi / 2) ** 2
    path = points + sign * 1.2 * weight[:, None] * normal
    if not refuge_clear(path, peak, ego, actor, area, clearance):
        return None
    return Refuge(actor.agent_id, path, tuple(path[peak]), actor.theta)


def refuge_clear(path, peak, ego, actor, area, clearance):
    """Check the stopping region against the entire line swept by the neighbour."""
    normal = np.array([-math.sin(actor.theta), math.cos(actor.theta)])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if min(arc[peak], arc[-1] - arc[peak]) < 1.25:
        return False
    for i in np.flatnonzero(abs(arc - arc[peak]) <= 1.25):
        yaw = math.atan2(*(path[i + 1] - path[i - 1])[::-1])
        body = body_polygon(*path[i], yaw, ego.length, ego.width)
        projections = (np.asarray(body.exterior.coords) - [actor.x, actor.y]) @ normal
        if (
            not area.covers(body.buffer(clearance))
            or max(projections.min(), -projections.max()) <= actor.width / 2 + clearance
        ):
            return False
    return True


def can_reach_refuge(points, ego, rear, speed, clearance, area, refuge):
    """Test forward separation to a specific refuge on the active path.

    The scripted neighbour stays on its heading below 2 m/s. The ego is
    already moving and must maintain at least 85% of its cruise speed up
    to the braking trigger. Recheck on every assessment.
    """
    low = 0.85 * min(ego.velocity, speed)
    if (
        not 0 < rear.velocity <= 2 < low
        or max(ego.velocity, speed) > 5
        or abs(rear.theta - refuge.heading) > 0.02
        or rear.agent_id != refuge.actor_id
    ):
        return False
    path = np.asarray(points)
    distances = np.linalg.norm(path - refuge.center, axis=1)
    peak = int(np.argmin(distances))
    if distances[peak] > 0.35 or not refuge_clear(path, peak, ego, rear, area, clearance):
        return False
    axis = np.array([math.cos(rear.theta), math.sin(rear.theta)])
    start = np.array([rear.x, rear.y])
    projected = (path[: peak + 1] - start) @ axis
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[: peak + 1], axis=0), axis=1))]
    margin = rear.length / 2 + math.hypot(ego.length, ego.width) / 2 + clearance
    return bool(
        (np.array([ego.x, ego.y]) - start) @ axis > margin
        and np.all(projected > margin + 2 * arc / low)
        and projected[-1] > margin + 2 * (arc[-1] / low + 1.0)
    )
