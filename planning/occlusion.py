"""Track continuity for a slow pull-out on a surveyed bend."""

import math
from collections import Counter

from .approach_yield import ApproachMonitor
from .departure_monitor import DepartureMonitor


def terminal_margin(points, ego, rear, speed, clearance, age):
    """Time left before the rear vehicle reaches the goal's clearance envelope.

    Use the trial's 2 m/s upper bound even while the observed car accelerates.
    Allow 1.35 s for the final speed taper, the normal 1.5 s stationary check,
    0.8 s reaction, one 0.2 s decision interval and a five-second dwell.
    """
    x, y = points[-1]
    projection = (x - rear.x) * math.cos(rear.theta) + (y - rear.y) * math.sin(rear.theta)
    space = projection - (math.hypot(ego.length, ego.width) + rear.length) / 2 - clearance
    remaining = sum(math.dist(p, q) for p, q in zip(points, points[1:]))
    return space / 2 - remaining / speed - age - (1.35 + 1.5 + 0.8 + 0.2 + 5.0)


class VisibilityMonitor(ApproachMonitor):
    """Keep unresolved neighbours until a unique, plausible observation returns."""

    def __init__(self):
        super().__init__()
        self.missing = set()
        self.ambiguous = set()
        self.recovered = 0

    def _matches(self, key, actor, now):
        x, y, heading, length, width = self.previous[key]
        dt = now - self.tracks[key].seen
        dx, dy = actor.x - x, actor.y - y
        along = dx * math.cos(heading) + dy * math.sin(heading)
        lateral = dy * math.cos(heading) - dx * math.sin(heading)
        return (
            all(math.isfinite(v) for v in (actor.theta, actor.velocity, dx, dy))
            and -0.15 <= along <= 0.15 + 2 * dt
            and abs(lateral) <= 0.15
            and math.cos(actor.theta - heading) > 0.995
            and abs(length - actor.length) < 0.1
            and abs(width - actor.width) < 0.1
        )

    def update(self, route, ego, actors, context):
        now = context.observed_at
        if not context.fresh() or now <= self.stamp:
            return self.holding or bool(self.missing)
        actors = tuple(actors)
        counts = Counter(a.agent_id for a in actors)
        candidates = {key: [a for a in actors if self._matches(key, a, now)] for key in self.tracks}
        uses = Counter(a.agent_id for group in candidates.values() for a in group)
        unresolved = {}
        excluded = set()
        self.ambiguous.clear()
        for key, group in candidates.items():
            track = self.tracks[key]
            if (
                len(group) != 1
                or counts[group[0].agent_id] != 1
                or uses[group[0].agent_id] != 1
                or (group[0].agent_id != key and group[0].agent_id in candidates)
            ):
                if group:
                    self.ambiguous.add(key)
                excluded.update(a.agent_id for a in group)
                excluded.add(key)
                track.quiet_since = None
                unresolved[key] = self.tracks.pop(key)
                continue
            new = group[0].agent_id
            if key in self.missing or now - track.seen > 0.3 + 1e-8:
                track.quiet_since = None
                if track.state in ("watch", "parked_candidate"):
                    track.state = "observe"
                self.recovered += 1
            if new != key:
                self.tracks[new] = self.tracks.pop(key)
                if self.prepared_id == key:
                    self.prepared_id = new
                self.relabels += 1
        # Exclude competing matches only from identity assignment. The motion
        # and collision checks still receive every observed body.
        visible = [
            a
            for a in actors
            if a.agent_id not in excluded
            and counts[a.agent_id] == 1
            and all(math.isfinite(v) for v in (a.x, a.y, a.theta, a.velocity, a.length, a.width))
        ]
        hold = DepartureMonitor.update(self, route, ego, visible, context)
        self.previous = {
            **{k: self.previous[k] for k in unresolved},
            **{
                a.agent_id: (a.x, a.y, a.theta, a.length, a.width)
                for a in visible
                if a.agent_id in self.tracks
            },
        }
        self.tracks.update(unresolved)
        self.missing = set(unresolved)
        return bool(unresolved) or hold
