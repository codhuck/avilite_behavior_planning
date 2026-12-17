"""Observable constant-velocity pedestrian guard for background CARLA traffic.

This is an actor policy of the test fixture, not part of ego perception or a
claim about arbitrary human behavior. It uses no future scripted start times.
"""

import math

from .evaluation import footprint


def walking_path_blocked(pedestrian, heading, speed, vehicles):
    """Do not command a walker through an occupied immediate path segment."""
    start = footprint(pedestrian)
    end = dict(pedestrian, heading=heading)
    distance = max(0.6, speed * 0.8)
    end["x"] += distance * math.cos(heading)
    end["y"] += distance * math.sin(heading)
    swept = start.union(footprint(end)).convex_hull.buffer(0.25)
    return any(swept.intersects(footprint(v)) for v in vehicles)


def pedestrian_conflicts(vehicle, pedestrians, horizon=4.0):
    conflicts = []
    for pedestrian in pedestrians:
        reach = (vehicle["speed"] + pedestrian["speed"]) * horizon + vehicle["length"] / 2 + 2
        if math.hypot(vehicle["x"] - pedestrian["x"], vehicle["y"] - pedestrian["y"]) > reach:
            continue
        for step in range(17):
            t = horizon * step / 16
            states = []
            for state in (vehicle, pedestrian):
                predicted = dict(state)
                predicted["x"] += state["speed"] * math.cos(state["heading"]) * t
                predicted["y"] += state["speed"] * math.sin(state["heading"]) * t
                states.append(predicted)
            if footprint(states[0]).buffer(1.0).intersects(footprint(states[1])):
                conflicts.append(pedestrian["id"])
                break
    return conflicts


def crossing_exit(pedestrian, target, area, vehicles, reserved=()):
    """Choose the far sidewalk along the crosswalk if a stopped car cuts the transect."""
    from shapely.geometry import LineString, Point

    x, y = pedestrian["x"], pedestrian["y"]
    direct = LineString([(x, y), (target.x, target.y)])
    radius = math.hypot(pedestrian["length"], pedestrian["width"]) / 2 + 0.35
    if not direct.intersects(area):
        return None
    obstacles = [footprint(v).buffer(radius) for v in vehicles if abs(v["speed"]) < 0.15]
    if not any(direct.intersects(body) for body in obstacles):
        return None
    # Route along the long axis before turning towards the destination
    # sidewalk. Extending a diagonal indefinitely can lead into a wall.
    corners = list(area.minimum_rotated_rectangle.exterior.coords)
    edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(corners, corners[1:])]
    dx, dy = max(edges, key=lambda v: math.hypot(*v))
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    if dx * (target.x - x) + dy * (target.y - y) < 0:
        dx, dy = -dx, -dy
    ux, uy = dx / length, dy / length
    center = area.centroid
    side = math.copysign(1, ux * (target.y - center.y) - uy * (target.x - center.x))
    for lane in range(5):
        # Separate the exits and leave clearance for the original walkers.
        across = 0.5 * length - 3.7 + lane * 0.75
        offset = (0.65 - lane * 0.55) * side
        via = Point(center.x + 0.23 * dx - offset * uy, center.y + 0.23 * dy + offset * ux)
        exit_point = Point(
            center.x + across * ux - 4.3 * side * uy, center.y + across * uy + 4.3 * side * ux
        )
        path = LineString([(x, y), via.coords[0], exit_point.coords[0]])
        if (
            area.covers(via)
            and exit_point.distance(area) > 2
            and all(exit_point.distance(other) > 0.7 for other in reserved)
            and not any(path.intersects(body) for body in obstacles)
        ):
            return via, exit_point
    return None


def merge_speed_limit(ego, vehicles, age):
    """Limit closing speed beside slower traffic on a newly selected route.

    Keep two seconds to absorb relative speed plus a gap if the neighbour
    merges. Project the delayed measurement along its heading to ego time.
    The ordinary lane and stop rules remain responsible for stopped objects.
    """
    if not 0 <= age <= 0.3:
        return None
    c, s = math.cos(ego.theta), math.sin(ego.theta)
    limits = []
    for a in vehicles:
        alignment = math.cos(a.theta - ego.theta)
        if a.length <= 1 or a.velocity < 0.5 or alignment < math.cos(math.radians(30)):
            continue
        dx = a.x + age * a.velocity * math.cos(a.theta) - ego.x
        dy = a.y + age * a.velocity * math.sin(a.theta) - ego.y
        ahead, lateral = c * dx + s * dy, abs(c * dy - s * dx)
        if not 0 < ahead <= 32 or lateral > (a.width + ego.width) / 2 + 2.5:
            continue
        lead = alignment * a.velocity
        gap = ahead - (a.length + ego.length) / 2
        reserve = 2.0 + 0.6 * lead
        limits.append(max(0.0, lead + (gap - reserve) / 2.0))
    return min(limits, default=None)


def approaching_crosswalk(vehicle, crossing):
    """Test a vehicle-width approach corridor with a speed-dependent lookahead."""
    from shapely.geometry import LineString

    x, y = vehicle["x"], vehicle["y"]
    heading = vehicle["heading"]
    lookahead = vehicle["length"] / 2 + max(16.0, vehicle["speed"] * 3)
    tip = x + lookahead * math.cos(heading), y + lookahead * math.sin(heading)
    return LineString([(x, y), tip]).buffer(vehicle["width"] / 2, cap_style=2).intersects(crossing)
