"""Rolling observations and conflict geometry for low-speed pull-out trials."""

import math
from dataclasses import replace

import numpy as np
from shapely.geometry import Point

from .departure_monitor import DepartureMonitor, find_refuge


class ApproachMonitor(DepartureMonitor):
    """Keep an unambiguous track when the observation provider changes its ID."""

    def __init__(self):
        super().__init__()
        self.previous = {}
        self.relabels = 0
        self.prepared_id = None

    def observe_on_approach(self, key, track, now):
        if track.quiet_since is None:
            track.quiet_since = now
        elif self.prepared_id == key and now - track.quiet_since >= 2.5 - 1e-8:
            track.state = "parked_candidate"

    def _associate(self, actors, now):
        # Only one-to-one matches across consecutive observed frames are allowed.
        dt = now - self.stamp
        if not 0 < dt <= 0.3 + 1e-8:
            return
        missing = self.previous.keys() - actors.keys()
        added = actors.keys() - self.previous.keys()
        pairs = []
        for old in missing:
            x, y, h, length, width = self.previous[old]
            for new in added:
                a = actors[new]
                if (
                    math.hypot(x - a.x, y - a.y) <= 0.1 + 2 * dt
                    and math.cos(h - a.theta) > 0.995
                    and abs(length - a.length) < 0.1
                    and abs(width - a.width) < 0.1
                ):
                    pairs.append((old, new))
        for old, new in pairs:
            if old not in self.tracks or new in self.tracks:
                continue
            if sum(i == old or j == new for i, j in pairs) != 1:
                continue
            self.tracks[new] = self.tracks.pop(old)
            if self.prepared_id == old:
                self.prepared_id = new
            self.relabels += 1

    def update(self, route, ego, actors, context):
        actors = tuple(actors)
        if context.fresh() and context.observed_at > self.stamp:
            current = {a.agent_id: a for a in actors}
            self._associate(current, context.observed_at)
            self.previous = {
                key: (a.x, a.y, a.theta, a.length, a.width) for key, a in current.items()
            }
        return super().update(route, ego, actors, context)


def approach_refuge(path, line, ego, actor, area, clearance):
    """Preserve a lateral buffer where braking beside the neighbour is still possible."""
    candidate = find_refuge(path, ego, actor, area, clearance)
    if candidate is None:
        return None
    axis = np.array([-np.sin(actor.theta), np.cos(actor.theta)])
    near = line.project(Point(actor.x, actor.y))
    sign = np.sign((np.asarray(line.interpolate(near).coords[0]) - [actor.x, actor.y]) @ axis)
    center = near + ego.length + clearance
    width = min(11.0, center - line.project(Point(ego.x, ego.y)) - 1.0)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(candidate.path, axis=0), axis=1))]
    if width < 8 or center + width >= arc[-1]:
        return None
    phase = np.clip((arc - center) / width, -1.0, 1.0)
    shift = np.where(abs(phase) < 1, np.cos(phase * np.pi / 2) ** 2 * 0.65, 0.0)
    return replace(candidate, path=candidate.path + sign * axis * shift[:, None])
