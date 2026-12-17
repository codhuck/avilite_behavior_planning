"""Short term identity memory for surveyed crossings with a visible occluder."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .crossing_tracks import LaneTracker


@dataclass
class Memory:
    lane: float
    length: float
    stamp: float
    position: float
    speed: float
    screened: bool = False

    def estimate(self, now):
        return self.position + self.speed * (now - self.stamp)

    def compatible(self, target, now):
        age = now - self.stamp
        return (
            self.screened
            and 4.0 < age <= 10.0
            and self.lane == target["lane"]
            and abs(self.length - target["length"]) < 1.0
            and abs(self.estimate(now) - target["position"]) <= min(2.5, 0.65 + 0.23 * age)
        )


def obscured(memory, tracks, now, ego_u, ego_v):
    """Does a measured bus intersect the ray to the predicted centre?"""
    for t in tracks:
        if t["age"] > 0 or t["length"] < 7 or not ego_u < t["lane"] < memory.lane:
            continue
        ratio = (t["lane"] - ego_u) / (memory.lane - ego_u)
        at_bus = ego_v + ratio * (memory.estimate(now) - ego_v)
        if abs(t["position"] - at_bus) < 0.5 * t["length"] + 0.5:
            return True
    return False


def separate_buses(detections, ego_v, tracker, stamp):
    """Reject split returns beyond the visible face on the same surveyed lane.

    For end-on views the detector projects a 10 m bus from the nearest
    return. A second such face inside the body, away from the observer,
    cannot start a distinct bus. Leave a full cluster gap (1.6 m) at
    the far end. Never discard a closer, side-by-side or well-supported
    measurement using the prior track alone.
    """
    buses = [d for d in detections if d.length == 10.0]
    if not buses:
        return detections

    def behind(d, position, margin):
        delta = d.position - position
        return delta * (position - ego_v) > 0 and margin < abs(delta) < d.length - 1.6

    def fragment(d):
        if d.length != 10.0:
            return False
        if any(
            b.lane == d.lane and b.returns >= max(100, 10 * d.returns) and behind(d, b.position, 0)
            for b in buses
        ):
            return True
        # A distant bus can have few returns on both faces. Suppress
        # only very sparse off-centre returns for a recently seen bus.
        if d.returns > 24:
            return False
        for track in tracker.tracks:
            dt = stamp - track.seen
            if (
                track.lane == d.lane
                and track.length == 10.0
                and track.hits >= 3
                and 0.0 < dt <= 0.20
                and behind(d, track.state[0] + track.state[1] * (stamp - tracker.stamp), 0.85)
            ):
                return True
        return False

    return [d for d in detections if not fragment(d)]


class ScreenMemory:
    """Keep the four-second filter lifetime. Associate new tracks with screened histories."""

    def __init__(self, *, resolve_fragments=True):
        self.resolve_fragments = resolve_fragments
        self.tracker = LaneTracker()
        self.history = {}
        self.names = {}
        self.memory = {}
        self.unresolved = set()
        self.recovered = []

    def step(self, stamp, detections, ego_u, ego_v):
        if self.resolve_fragments:
            detections = separate_buses(detections, ego_v, self.tracker, stamp)
        raw = self.tracker.step(stamp, detections)
        live = {t["id"] for t in raw}
        self.names = {k: v for k, v in self.names.items() if k in live}
        self.recovered = []
        for key, m in list(self.memory.items()):
            age = stamp - m.stamp
            # Ten seconds limits reassociation. Keep an unresolved conflict
            # beyond this limit until a new trial or the lane is behind us.
            if (age > 10.0 and not m.screened) or ego_u > m.lane + 4.0:
                del self.memory[key]
                self.history.pop(key, None)
            elif 0 < age < 1.0 and obscured(m, raw, stamp, ego_u, ego_v):
                m.screened = True
        self.history = {
            key: h
            for key, h in self.history.items()
            if key in self.memory or key in self.names.values()
        }
        # Use mutually unique matches only. A continued observation on the
        # same lane is also a competing association.
        choices = {
            t["id"]: [
                k
                for k, m in self.memory.items()
                if m.compatible(t, stamp) and k not in self.names.values()
            ]
            for t in raw
            if t["age"] == 0
        }
        for t in raw:
            key = t["id"]
            if key not in self.names:
                links = choices.get(key, [])
                if len(links) == 1 and sum(links[0] in c for c in choices.values()) == 1:
                    old = links[0]
                    self.names[key] = old
                    self.recovered.append(old)
                    self.history.pop(old, None)
                    del self.memory[old]
                else:
                    self.names[key] = key
            t["id"] = self.names[key]
            if t["age"] or t["length"] > 6 or t["lane"] <= 0:
                continue
            identity = t["id"]
            h = self.history.setdefault(identity, deque(maxlen=24))
            if h and stamp - h[-1][0] > 0.11:
                h.clear()
            h.append((stamp, t["position"]))
            if len(h) >= 10:
                # Fit a velocity over several observations before the screen.
                x, y = np.asarray(h).T
                a = x - x.mean()
                speed = float(a @ (y - y.mean()) / (a @ a))
                if abs(speed) < 0.25:
                    speed = 0.0
                self.memory[identity] = Memory(
                    t["lane"], t["length"], stamp, float(y.mean() + speed * a[-1]), speed
                )
        self.unresolved = {
            k
            for k, m in self.memory.items()
            if m.screened
            and stamp - m.stamp > 4.0
            and k not in self.names.values()
            and min(m.position, m.estimate(stamp)) <= 6.0
            and max(m.position, m.estimate(stamp)) >= -6.0
        }
        return raw
