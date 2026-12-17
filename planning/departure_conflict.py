"""Conservative admission check for a possible pull-out across a bend."""

import math

from shapely.geometry import LineString, Point
from shapely.ops import substring


def possible_departure(route, ego, actors):
    """Use heading and footprint only. A parked car can cause indefinite waiting."""
    start = route.project(Point(ego.x, ego.y))
    ahead = substring(route, start, min(route.length, start + 22.0))
    for a in actors:
        if abs(a.velocity) > 0.1 or a.length >= 6:
            continue
        origin = Point(a.x, a.y)
        if origin.distance(ahead) > 14.0:
            continue
        # Only the case of a stopped vehicle initially beside the route.
        margin = (ego.width + a.width) / 2
        if origin.distance(route) <= margin:
            continue
        swept = LineString(
            [(a.x, a.y), (a.x + 15 * math.cos(a.theta), a.y + 15 * math.sin(a.theta))]
        )
        if swept.distance(ahead) < margin:
            return True
    return False
