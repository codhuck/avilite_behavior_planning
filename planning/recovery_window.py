"""Counterfactual start times for the research two-lane selector."""

from dataclasses import dataclass

import numpy as np

STEP = 0.4
DELAYS = np.arange(7) * STEP
HORIZON = 4.0
LANE = -3.5
MAX_APPROACH_DECEL = 0.5


@dataclass(frozen=True)
class Opportunity:
    starts: tuple[bool, ...]
    first_loss_s: float | None
    next_open_s: float | None
    wait_cost_s: float
    progress_gain_m: float
    adjustment: float
    return_eta_s: float | None
    follow_margin_m: float | None
    rear_budget_s: float | None
    late_return: bool


def travel(speed, acc, target, t):
    ramp = np.minimum(t, abs(target - speed) / np.maximum(abs(acc), 1e-6))
    return speed * t + acc * ramp * (t - ramp / 2), speed + acc * ramp


def predict(track, hint, t):
    ax, vy = hint
    ramp = np.minimum(t, min(1.6, max(0.0, track.vx) / max(1e-6, -ax)))
    x = track.x + track.vx * t + ax * ramp * (t - ramp / 2)
    y = track.y + vy * (t if track.pedestrian else np.minimum(t, 2.0))
    if not track.pedestrian:
        y = np.clip(y, min(track.y, LANE), max(track.y, 0.0))
    return x, y, track.vx + ax * ramp


def following_prefix(scene, tracks):
    """Close the loop on the predicted lead every 400 ms while waiting."""
    x, v = scene.x, scene.v
    positions, speeds = [x], [v]
    for i in range(round(HORIZON / STEP)):
        target = scene.cruise
        for px, py, pv in tracks:
            gap = px[i] - x
            if gap > 0 and abs(py[i]) < 2.1:
                target = min(target, max(0.0, pv[i] + 0.48 * (gap - 6.0 - 1.1 * v)))
        acc = max(-5.0, min(2.4, 1.2 * (target - v)))
        for _ in range(2):
            updated = max(0.0, v + acc * STEP / 2)
            x += (v + updated) * STEP / 4
            positions.append(x)
            v = updated
        speeds.append(v)
    return np.array(positions), np.array(speeds)[:, None]


def estimate(scene, assessment, hints, can_pass, mission=None, *, price_wait=True):
    """Simulate following for each delay, then try a fresh pass.

    Delayed starts must also keep the entire waiting prefix clear. Projected
    opportunities never grant permission to execute a currently rejected plan.
    """
    delay = DELAYS[:, None]
    steps = np.arange(round(HORIZON / STEP)) * STEP
    tracks = [predict(o, hints[o.key], steps) for o in scene.tracks]
    positions, speeds = following_prefix(scene, tracks)
    speed = speeds[: len(DELAYS)]
    stable = np.ones_like(speed, dtype=bool)
    stable[1:] = np.diff(speed, axis=0) >= -MAX_APPROACH_DECEL * STEP
    start = positions[::2, None][: len(DELAYS)]
    target = np.full_like(start, scene.cruise)
    feasible = np.ones_like(start, dtype=bool)
    t = np.arange(1, 33)[None, :] * 0.2
    waiting = np.minimum(t, delay)
    pre_x = positions[np.rint(waiting * 2 / STEP).astype(int)]
    u = waiting / 3
    pre_y = scene.y * (1 - u * u * (3 - 2 * u)) + scene.vy * waiting * (1 - u) ** 2
    objects = []
    for o, path in zip(scene.tracks, tracks, strict=True):
        fx, fy, fv = (values[: len(DELAYS), None] for values in path)
        gap = fx - start
        in_lane = abs(fy - LANE) < 2.1
        target = np.where(
            (gap > 0) & in_lane,
            np.minimum(target, np.maximum(0.0, fv + 0.48 * (gap - 6.0 - 1.1 * speed))),
            target,
        )
        if not o.pedestrian:
            feasible &= ~(
                (abs(fy - LANE) < 1.9)
                & (fv > speed)
                & (gap <= 0)
                & ((-gap <= 5.6 + 6 * (fv - speed)) | ~stable)
            )
        objects.append((*predict(o, hints[o.key], t)[:2], o.pedestrian))
    acc = np.clip(1.2 * (target - speed), -5.0, 2.4)
    after = np.maximum(0.0, t - delay)
    x = pre_x + travel(speed, acc, target, after)[0]
    z = np.minimum(after / 3.0, 1.0)
    lateral_rate = scene.vy * (1 - delay / 3) * (1 - delay) - scene.y * 2 * (delay / 3) * (
        1 - delay / 3
    )
    y = pre_y + (LANE - pre_y) * z * z * (3 - 2 * z) + lateral_rate * after * (1 - z) ** 2
    mask = t <= delay + HORIZON + 1e-8
    feasible &= ~np.any(mask & ((y < -4.15) | (y > 0.65)), axis=1, keepdims=True)
    for ox, oy, ped in objects:
        conflict = (abs(x - ox) <= (3.5 if ped else 5.6)) & (abs(y - oy) <= (1.65 if ped else 2.15))
        feasible &= ~np.any(mask & conflict, axis=1, keepdims=True)
    open_now = feasible[:, 0].copy()
    open_now[0] = can_pass
    losses = np.flatnonzero(~open_now)
    openings = np.flatnonzero(open_now)
    loss = float(DELAYS[losses[0]]) if len(losses) else None
    opening = float(DELAYS[openings[0]]) if len(openings) else None
    # Compare displacement at one common time, allowing a delayed vehicle to
    # stay home if its pass is unavailable. Convert the lost distance to seconds.
    gain = float(assessment.x[1, -1] - positions[-1])
    delayed = np.where(open_now[1:4], x[1:4, 19], positions[-1])
    cost = max(0.0, float(assessment.x[1, -1] - max(delayed.max(), positions[-1])) / scene.cruise)
    # Longitudinal catch-up plus a return to lane center. Use only the
    # current speed target and observed lead, never the traffic timetable.
    lead = min(
        (o for o in scene.tracks if 0 < o.x - scene.x < 55 and abs(o.y) < 1.8 and not o.pedestrian),
        key=lambda o: o.x,
        default=None,
    )
    eta = margin = None
    if lead:
        relative = assessment.plans[1].speed - lead.vx
        if relative > 0:
            deficit = max(0.0, assessment.plans[1].speed - scene.v) ** 2 / 4.8
            # The front vehicle must be clear before the return starts.
            # Allow one decision period to observe that clearance.
            clear_distance = lead.x - scene.x + deficit + 5.6
            eta = max(3.0, clear_distance / relative) + STEP + 3.0
        if mission:
            goal, deadline = mission
            remaining = max(0.0, deadline - scene.stamp)
            free = scene.x + scene.cruise * remaining - max(0.0, scene.cruise - scene.v) ** 2 / 4.8
            margin = min(free, lead.x + lead.vx * remaining - 6.0 - 1.1 * lead.vx) - goal
    # A closing window matters only if the overtake adds progress.
    urgency = 0.0 if loss is None else max(0.0, 1.0 - loss / 2.4)
    value = min(1.0, max(0.0, gain / scene.cruise))
    adjustment = 0.0
    late = margin is not None and margin > 0 and (eta is None or eta > remaining)
    # A gaining rear vehicle must still be clear when the return leaves
    # the adjacent corridor (about 1.2 s before reaching lane center).
    budget = min(
        (
            (scene.x - o.x - 5.6) / (o.vx - scene.v)
            for o in scene.tracks
            if o.x < scene.x and abs(o.y - LANE) < 1.9 and not o.pedestrian and o.vx > scene.v
        ),
        default=None,
    )
    if not can_pass:
        cost = 0.0
    elif late:
        # Remaining on route beats a late pass that cannot rejoin in time.
        adjustment = -3.0
    elif assessment.reserve[1] > 0:
        adjustment = value * min(2.0, (4.0 * cost if price_wait else 0.0) + urgency)
        if eta is not None and loss is not None and eta < 9.0 and gain >= 0:
            adjustment += urgency
    return Opportunity(
        tuple(map(bool, open_now)), loss, opening, cost, gain, adjustment, eta, margin, budget, late
    )
