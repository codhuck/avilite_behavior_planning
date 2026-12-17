"""Optional sustained-blockage experiment for a surveyed two-lane bypass."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentType, EgoState
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .moving_handover import body_polygon
from .route_admission import _braking_bodies

if TYPE_CHECKING:
    from collections.abc import Sequence

    from avlite.c10_perception.c11_perception_model import AgentState

    from .behavior_policy import BehaviorContext


@dataclass(frozen=True)
class GapCheck:
    reason: str
    observed_seconds: float = 0.0
    checked_stops: int = 0
    margin_seconds: float | None = None


@lru_cache(maxsize=8)
def _corridor(points, pose, speed, clearance):
    # Only the geometric footprint is reusable. Recheck all tracks on every call.
    x, y, theta, length, width = pose
    ego = EgoState(x=x, y=y, theta=theta, length=length, width=width)
    path = np.asarray(points)
    delta = np.diff(path, axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
    headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    headings = np.r_[headings, headings[-1]]
    curvature = np.gradient(headings, arc)
    previous = body_polygon(x, y, theta, length, width)
    sections = []
    stops = 0
    next_stop = 0.0
    for i, (point, yaw, k, s) in enumerate(zip(path, headings, curvature, arc)):
        body = body_polygon(*point, yaw, length, width)
        sweep = previous.union(body).convex_hull
        if i == 0 or i == len(path) - 1 or s >= next_stop:
            v = min(speed, math.sqrt(0.8**2 + 2 * max(0, arc[-1] - s - 0.15)) - 0.8)
            start = (x, y, theta) if i == 0 else (*point, yaw)
            braking, _ = _braking_bodies(*start, k, v, ego)
            sweep = unary_union([sweep, *braking]).convex_hull
            stops += 1
            next_stop = s + 1.99
        sections.append((float(s), sweep.buffer(clearance)))
        previous = body
    return sections, stops


class SustainedGap:
    """Check a conditional forward exit after observing persistent blockage.

    Experimental only. The blocker must stay put and opposing tracks must
    hold their heading and stay below observed speed + 0.5 m/s. Neither
    assumption follows from the observation window alone.
    """

    def __init__(self) -> None:
        self._anchor = {}
        self._previous = {}
        self._since = self._last = None
        self.duration = 0.0

    @property
    def confirmed(self) -> bool:
        return self.duration + 1e-9 >= 8.0

    def _passed(self, key, departure) -> bool:
        """Last measured body is receding beyond the entire installed path."""
        ego, path, clearance = departure
        x, y, yaw, speed, length, width = self._previous[key]
        if speed <= 0 or length <= 0 or width <= 0 or not math.cos(yaw - ego.theta) < -0.95:
            return False
        # Disc bounds cover all yaw angles. Projection is linear between
        # consecutive path points, so checking their endpoints suffices.
        centers = np.vstack((path, [ego.x, ego.y]))
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        margin = (math.hypot(length, width) + math.hypot(ego.length, ego.width)) / 2 + clearance
        return bool(np.max((centers - [x, y]) @ direction) < -margin)

    def observe(
        self,
        context: BehaviorContext,
        actors: Sequence[AgentState],
        *,
        departure: tuple[EgoState, Sequence, float] | None = None,
    ) -> None:
        stamp = context.observed_at
        if (
            not context.fresh()
            or not context.blocked
            or context.yield_required
            or context.parking_requested
            or not actors
            or len({a.agent_id for a in actors}) != len(actors)
            or any(
                a.agent_id < 0
                or a.agent_type != AgentType.ACKERMANN
                or a.velocity < 0
                or not np.isfinite([a.x, a.y, a.theta, a.velocity, a.length, a.width]).all()
                for a in actors
            )
        ):
            self.__init__()
            return
        tracks = {a.agent_id: (a.x, a.y, a.theta, a.velocity, a.length, a.width) for a in actors}
        if departure is not None and self.confirmed:
            # Only during an installed departure. Missing tracks ahead or
            # alongside, new IDs, stale frames and changed tracks still veto.
            for key in self._anchor.keys() - tracks.keys():
                if self._passed(key, departure):
                    del self._anchor[key]
        stable = (
            self._last is not None
            and 0 <= stamp - self._last <= 0.3
            and tracks.keys() == self._anchor.keys()
        )
        if stable:
            for key, (x, y, yaw, v, length, width) in self._anchor.items():
                nx, ny, angle, speed, l2, w2 = tracks[key]
                travel = (stamp - self._since) * v
                if (
                    abs(speed - v) > 0.05
                    or abs(angle - yaw) > 0.02
                    or (length, width) != (l2, w2)
                    or math.hypot(nx - x - travel * math.cos(yaw), ny - y - travel * math.sin(yaw))
                    > 0.15
                ):
                    stable = False
                    break
        if not stable:
            self._since, self._anchor = stamp, tracks
        self._previous = tracks
        self._last = stamp
        self.duration = stamp - self._since

    def check(
        self,
        points: Sequence,
        ego: EgoState,
        actors: Sequence[AgentState],
        speed: float,
        clearance: float,
        area: Polygon,
        refuge: Polygon,
        context: BehaviorContext,
        *,
        check_passed_sections: bool = False,
    ) -> GapCheck:
        """Called only after valid geometry, motion and strict admission checks."""
        self.observe(context, actors)
        if not self.confirmed or abs(ego.velocity) > 0.05:
            return GapCheck("await_stable_observations", self.duration)
        blockers = [a for a in actors if a.velocity == 0]
        if len(blockers) != 1 or not refuge.covers(Polygon(blockers[0].get_bb_corners())):
            return GapCheck("ambiguous_obstruction", self.duration)
        blocker = blockers[0]
        axis = np.array([math.cos(ego.theta), math.sin(ego.theta)])
        start = np.array([ego.x, ego.y])
        center = np.array([blocker.x, blocker.y])
        if (
            (center - start) @ axis <= 0
            or (points[-1] - center) @ axis <= 0
            or math.cos(blocker.theta - ego.theta) < 0.99
        ):
            return GapCheck("unsupported_layout", self.duration)
        sections, stops = _corridor(
            tuple(map(tuple, points)),
            (ego.x, ego.y, ego.theta, ego.length, ego.width),
            speed,
            clearance,
        )
        obstacle = Polygon(blocker.get_bb_corners())
        if not refuge.covers(sections[-1][1]) or any(
            not area.covers(body) or body.intersects(obstacle) for _, body in sections
        ):
            return GapCheck("no_forward_exit", self.duration, stops)
        margin = None
        for actor in actors:
            if actor is blocker:
                continue
            direction = np.array([math.cos(actor.theta), math.sin(actor.theta)])
            if direction @ axis > -0.99:
                return GapCheck("unsupported_traffic", self.duration, stops)
            normal = np.array([-direction[1], direction[0]])
            origin = np.array([actor.x, actor.y])
            previous_s = 0.0
            for s, body in sections:
                earliest = previous_s / speed
                previous_s = s
                relative = np.asarray(body.exterior.coords) - origin
                lateral = relative @ normal
                if lateral.min() > actor.width / 2 or lateral.max() < -actor.width / 2:
                    continue
                longitudinal = relative @ direction
                if check_passed_sections:
                    # The staged route starts at rest. Even at the speed cap
                    # the ego cannot reach this sweep before its first point.
                    # Bound opposing progress under braking up to 4 m/s²,
                    # including the possibility of stopping before the sweep.
                    t = min(earliest, actor.velocity / 4.0)
                    minimum_travel = actor.velocity * t - 2.0 * t**2
                    rear = minimum_travel - actor.length / 2
                    if longitudinal.max() < rear:
                        continue
                    # At a turn the rear corner of a swept section may still
                    # be alongside the opponent but outside its lane. Clip
                    # the buffered hull to the opponent's full lateral span.
                    if longitudinal.min() < rear:
                        span = actor.width / 2 + 1e-8
                        strip = box(longitudinal.min() - 1, -span, longitudinal.max() + 1, span)
                        overlap = Polygon(np.c_[longitudinal, lateral]).intersection(strip)
                        if not overlap.is_empty and overlap.bounds[2] + 1e-8 < rear:
                            continue
                distance = longitudinal.min() - actor.length / 2
                # One interruption, five seconds held, two starts, delayed observation.
                required = (
                    context.stamp
                    - context.observed_at
                    + 2 * 1.5
                    + 0.8
                    + speed / 2
                    + 5
                    + s / (0.7 * speed)
                )
                slack = distance / (actor.velocity + 0.5) - required
                margin = slack if margin is None else min(margin, slack)
        return GapCheck(
            "clear" if margin is None or margin > 0 else "gap_too_short",
            self.duration,
            stops,
            margin,
        )
