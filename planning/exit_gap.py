"""Extra pre-entry check for a pull-out into a surveyed, single-direction lane."""

import math

import numpy as np
from shapely.geometry import LineString, Point


class ExitGap:
    """Forecast a trailing vehicle along the road, including its approach tangent.

    The controlled fixture has one stream, no junctions and no reversing traffic.
    Keep earlier threats when a detection disappears before clearing the merge.
    A positive decision only allows the normal motion checks to proceed.
    """

    def __init__(self, lane: LineString, goal, path_length: float, speed: float):
        if (
            lane.is_empty
            or not lane.is_simple
            or not lane.is_valid
            or not 0 < speed <= 5
            or not math.isfinite(path_length)
            or path_length <= 0
        ):
            raise ValueError("Expected a forward lane, positive travel length and speed")
        self.lane = lane
        self.goal = lane.project(Point(goal))
        self.origin = np.asarray(lane.coords[0])
        tangent = np.asarray(lane.coords[1]) - self.origin
        if np.linalg.norm(tangent) < 1e-6:
            raise ValueError("Missing entry tangent")
        self.tangent = tangent / np.linalg.norm(tangent)
        # Startup, conservative traversal, a five-second interruption, and
        # two seconds of post-arrival occupancy in this experiment.
        self.required = 1.5 + path_length / (0.7 * speed) + 5 + 2
        self.unpassed = set()

    def station(self, x, y):
        point = np.array([x, y])
        approach = float((point - self.origin) @ self.tangent)
        return approach if approach < 0 else self.lane.project(Point(point))

    def assess(self, ego, tracks, age):
        ids = {a.agent_id for a in tracks}
        if len(ids) != len(tracks) or not 0 <= age <= 0.3:
            return "invalid_tracks"
        here = self.station(ego.x, ego.y)
        blocked = False
        for a in tracks:
            if (
                not all(math.isfinite(v) for v in (a.x, a.y, a.velocity, a.length, a.width))
                or a.velocity < 0
            ):
                return "invalid_tracks"
            station = self.station(a.x, a.y)
            margin = 0.5 * (math.hypot(a.length, a.width) + math.hypot(ego.length, ego.width)) + 1
            if station > here + margin:
                self.unpassed.discard(a.agent_id)
                continue
            self.unpassed.add(a.agent_id)
            # Allow a 10% underestimate of a constant stream speed. Check
            # terminal occupancy even where the current tangent misses the goal.
            upper_speed = a.velocity / 0.9
            if station + margin + upper_speed * (self.required + age) >= self.goal:
                blocked = True
        if self.unpassed - ids:
            return "lost_rear_track"
        return "rear_catch_up" if blocked else "clear"
