"""Pre-pass checks in the two-lane study. Inputs are observed road-frame tracks."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .recovery_window import LANE, STEP, predict

SAMPLE = STEP / 2
CHANGE = 3.0
HORIZON = 14.0
CLEARANCE = 5.6
BRAKE = 4.0
TIMES = np.arange(round(HORIZON / SAMPLE) + 1) * SAMPLE


@dataclass(frozen=True)
class PassForecast:
    lead: str
    crossing: str | None
    reason: str
    return_start_s: float | None = None
    return_s: float | None = None
    return_x: float | None = None
    return_speed: float | None = None
    stop_margin_m: float | None = None
    deadline_margin_s: float | None = None
    stop_in_pass_lane: bool = False
    deferred: bool = False


def protected_crossing(scene, exits, edge, goal):
    """Include a person waiting at either curb, until observed leaving."""

    def relevant(o):
        if not o.pedestrian or not scene.x < o.x <= goal or o.key in exits:
            return False
        if LANE - edge <= o.y <= edge:
            return True
        side = 1 if o.y > edge else -1
        distance = side * (o.y - (edge if side > 0 else LANE - edge))
        inward = -side * o.vy
        return inward >= 0 and distance <= max(1.5, inward * HORIZON)

    return min((o for o in scene.tracks if relevant(o)), key=lambda o: o.x, default=None)


def approach(scene, plan, walker, reaction, buffer, lead_x):
    """Integrate a committed first tick, then cap speed for a possible stop.

    At each later sample solve for the highest reachable next speed that
    retains reaction distance and braking room after travelling that sample.
    """
    x, v = scene.x, scene.v
    positions, speeds = [x], [v]
    for t in TIMES[1:]:
        if t <= STEP:
            next_v = max(0.0, v + SAMPLE * plan.acceleration)
        else:
            next_v = min(scene.cruise, v + 2.4 * SAMPLE)
            # Follow the lead through the overlap at lane departure. A
            # full-throttle rollout here can falsely trap a slow follower.
            if t <= 1.8:
                room = lead_x[round(2.0 / SAMPLE)] - CLEARANCE - x
                next_v = min(next_v, (room - 0.1) / (2.0 - t + SAMPLE))
            if walker:
                line = walker.x + min(0.0, walker.vx) * t - buffer
                free = max(0.0, line - x - v * SAMPLE / 2)
                # Plan one extra decision tick of braking slack.
                b = BRAKE * (reaction + STEP + SAMPLE / 2)
                next_v = min(next_v, sqrt(b * b + 2 * BRAKE * free) - b)
            next_v = max(0.0, v - BRAKE * SAMPLE, next_v)
        x += SAMPLE * (v + next_v) / 2
        v = next_v
        positions.append(x)
        speeds.append(v)
    return np.array(positions), np.array(speeds)


def evaluate_pass(scene, plan, hints, mission, exits, *, reaction, buffer, edge):
    """Search return times after passing the nearest lead vehicle.

    A positive result is a conditional forecast under the observed motion
    model. It cannot authorize a pass rejected by the local planner.
    """
    goal, deadline = mission
    lead = min(
        (o for o in scene.tracks if not o.pedestrian and abs(o.y) < 1.8 and o.x > scene.x),
        key=lambda o: o.x,
        default=None,
    )
    if lead is None:
        return None
    walker = protected_crossing(scene, exits, edge, goal)
    ids = (lead.key, walker.key if walker else None)
    paths = {o.key: predict(o, hints[o.key], TIMES)[:2] for o in scene.tracks if not o.pedestrian}
    lead_x = paths[lead.key][0]
    x, speed = approach(scene, plan, walker, reaction, buffer, lead_x)
    # A return starts only on a decision tick, after the first lane change.
    starts = np.arange(0, len(TIMES), 2)
    starts = starts[(TIMES[starts] >= CHANGE) & (TIMES[starts] + CHANGE <= HORIZON)]
    starts = starts[x[starts] - lead_x[starts] >= CLEARANCE]
    u = np.minimum(TIMES / CHANGE, 1.0)
    out = scene.y + (LANE - scene.y) * u**2 * (3 - 2 * u) + scene.vy * TIMES * (1 - u) ** 2

    def conflicts(y):
        conflict = (y < -4.15) | (y > 0.65)
        for ox, oy in paths.values():
            conflict |= (np.abs(x - ox) <= CLEARANCE) & (np.abs(y - oy) <= 2.15)
        return conflict

    # A second, distinct option is to wait in the adjacent same-direction
    # lane and postpone the return. Require a projected stop and an extra
    # decision tick free of conflicts, even if the pedestrian never leaves.
    staged = False
    if walker:
        margin = (
            walker.x
            + min(0.0, walker.vx) * TIMES
            - x
            - buffer
            - reaction * speed
            - speed**2 / (2 * BRAKE)
        )
        stops = np.flatnonzero((TIMES >= CHANGE) & (speed <= 0.15))
        if stops.size and stops[0] + 2 < len(TIMES):
            prefix = slice(0, stops[0] + 3)
            staged = bool(
                speed[1 : round(CHANGE / SAMPLE) + 1].min() >= 1.0
                and margin[prefix].min() >= -1e-7
                and not conflicts(out)[prefix].any()
            )
    if not len(starts):
        return PassForecast(*ids, "cannot_clear_lead", stop_in_pass_lane=staged)
    ends = starts + round(CHANGE / SAMPLE)
    back = np.clip((TIMES - TIMES[starts, None]) / CHANGE, 0, 1)
    y = out - LANE * back**2 * (3 - 2 * back)
    mask = TIMES <= TIMES[ends, None]
    available = ~np.any(mask & conflicts(y), axis=1)
    if not available.any():
        return PassForecast(*ids, "traffic_conflict", stop_in_pass_lane=staged)
    if walker:
        # Finishing a lane change while stopped is not a viable return.
        viable = (np.minimum.accumulate(margin)[ends] >= -1e-7) & (speed[ends] >= 1.0)
    else:
        viable = np.ones_like(available)
    on_route = available & viable & (x[ends] <= goal)
    feasible = on_route & (scene.stamp + TIMES[ends] <= deadline + 1e-9)
    if feasible.any():
        reason, options = "feasible", feasible
    elif on_route.any():
        reason, options = "late_return", on_route
    elif (available & viable).any():
        reason, options = "route_end", available & viable
    else:
        reason, options = "no_stopping_room", available
    i = np.flatnonzero(options)[0]
    end = ends[i]
    return PassForecast(
        *ids,
        reason,
        float(TIMES[starts[i]]),
        float(TIMES[end]),
        float(x[end]),
        float(speed[end]),
        float(margin[end]) if walker else None,
        float(deadline - scene.stamp - TIMES[end]),
        stop_in_pass_lane=staged,
    )
