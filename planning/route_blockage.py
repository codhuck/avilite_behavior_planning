"""Report persistent route obstruction from current observations only."""

import math

from shapely.geometry import LineString, Point


class RouteBlockageMonitor:
    """Identify a stopped leader, without authorizing a lane change or bypass.

    The mission planner can consume reroute_required. Missing observations
    reset the dwell timer: absence of a track is not evidence of a clear road.
    """

    def __init__(self, path, wait_seconds=5.0):
        if not math.isfinite(wait_seconds) or wait_seconds <= 0:
            raise ValueError("Positive finite obstruction dwell required")
        self.route = LineString(path)
        if not self.route.is_simple or self.route.length <= 0:
            raise ValueError("A simple route is required")
        self.wait_seconds = wait_seconds
        self.since = None
        self.anchor = None
        self.last_time = None

    def update(self, now, ego, agents, *, fresh):
        if not math.isfinite(now) or (self.last_time is not None and now < self.last_time):
            raise ValueError("Ordered finite simulation time required")
        self.last_time = now
        candidates = []
        ego_s = self.route.project(Point(ego.x, ego.y))
        if fresh and abs(ego.velocity) <= 0.15:
            for agent in agents:
                point = Point(agent.x, agent.y)
                gap = self.route.project(point) - ego_s - (ego.length + agent.length) / 2
                if (
                    agent.length > 1
                    and abs(agent.velocity) < 0.15
                    and 0 <= gap <= 25
                    and point.distance(self.route) < (ego.width + agent.width) / 2
                ):
                    candidates.append((gap, agent))
        if not candidates:
            self.since = self.anchor = None
            return dict(state="clear" if fresh else "unknown", wait_seconds=0.0)
        gap, leader = min(candidates, key=lambda x: x[0])
        anchor = (leader.x, leader.y)
        if self.anchor is None or math.dist(anchor, self.anchor) > 1.0:
            self.since, self.anchor = now, anchor
        wait = now - self.since
        return dict(
            state="reroute_required" if wait >= self.wait_seconds else "waiting",
            wait_seconds=wait,
            gap_m=gap,
            obstacle_xy=list(anchor),
        )
