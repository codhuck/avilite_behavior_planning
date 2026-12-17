"""Short-horizon estimates for interrupted passes in the two-lane simulator."""

from dataclasses import dataclass
from math import sqrt

from .recovery_window import LANE, STEP


@dataclass(frozen=True)
class Outlook:
    key: str
    release_s: float | None
    return_gap_m: float | None
    finish_s: tuple[float, ...]
    fallback: tuple[float, ...]
    switched: bool


def travel_time(distance, speed, cruise):
    """Time for a bounded 2.4 m/s² restart and cruise over a nonnegative distance."""
    speed = min(speed, cruise)
    ramp = (cruise - speed) / 2.4
    accelerating = (speed + cruise) * ramp / 2
    if distance <= accelerating:
        return (sqrt(speed**2 + 4.8 * distance) - speed) / 2.4
    return ramp + (distance - accelerating) / cruise


def project(scene, assessment, interval, edge, front, goal):
    """Model entry after one committed tick, using current tracks only.

    A stopped pedestrian has no known release time. Finish estimates in
    that case are conditional on immediate departure.
    """
    walker = min(
        (
            o
            for o in scene.tracks
            if o.pedestrian and 0 < o.x - scene.x < 55 and LANE - edge < o.y < edge
        ),
        key=lambda o: o.x,
        default=None,
    )
    if walker is None:
        return None
    release = None
    if abs(walker.vy) > 0.05:
        side = edge if walker.vy > 0 else LANE - edge
        release = (side - walker.y) / walker.vy + interval
    # The first 400 ms of each maneuver are committed. Project progress
    # to the crossing and then a return to the mission speed.
    finish = []
    line = walker.x - front
    for plan in assessment.plans:
        v = max(0.0, scene.v + STEP * plan.acceleration)
        gap = max(0.0, line - scene.x - STEP * (scene.v + v) / 2)
        travel = travel_time(gap, v, scene.cruise)
        wait = max(travel, (release or interval) - STEP)
        entry_speed = min(scene.cruise, v + 2.4 * travel, gap / wait + 1.2 * wait)
        finish.append(STEP + wait + travel_time(max(0.0, goal - line), entry_speed, scene.cruise))
    # While braking, a car currently behind may catch up before re-entry.
    # Sample longitudinal separation over the part of the three-second
    # return where the ego body overlaps the route lane.
    margin = None
    if scene.y < -1.8:
        for other in scene.tracks:
            if other.pedestrian or abs(other.y) >= 1.8 or other.x >= scene.x:
                continue
            for i, (x, y) in enumerate(
                zip(assessment.x[0, :15], assessment.y[0, :15], strict=True)
            ):
                if abs(y - other.y) < 2.15:
                    gap = min(float(x), line) - other.x - other.vx * 0.2 * (i + 1) - 5.6
                    margin = gap if margin is None else min(gap, margin)
    return Outlook(
        walker.key, release, margin, tuple(finish), tuple(map(float, assessment.reserve)), False
    )
