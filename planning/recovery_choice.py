"""Opt-in simulation policy for a two-lane, same-direction road.

All coordinates are in a road frame. Only the observation history is available
to the selector. Scenario schedules and evaluation labels live in scenarios/.
"""

from dataclasses import dataclass, replace
from math import ceil, isfinite, sqrt
from threading import get_native_id
from time import perf_counter_ns

import numpy as np

from .behavior_policy import ActionAssessment, BehaviorContext, RuleBehaviorPolicy
from .behavior_policy import BehaviorAction as A
from .recovery_feasibility import PassForecast, evaluate_pass
from .recovery_outlook import Outlook, project
from .recovery_window import LANE, MAX_APPROACH_DECEL, STEP, Opportunity, estimate
from .return_timing import ReturnEstimator, ReturnTiming

TIMES = np.arange(1, 21) * 0.2
BASE_MODES = ("tree", "replan", "learned", "recovery", "no_intent")
WINDOW_MODES = ("opportunity", "no_wait_cost", "interactive")
MODES = BASE_MODES + ("mission_only",) + WINDOW_MODES
FEATURES = (
    "progress",
    "home",
    "stop",
    "conflict",
    "near",
    "clearance",
    "speed",
    "switch",
    "braking",
    "crossing",
    "closure",
    "return_space",
    "pass",
    "yield",
)


@dataclass(frozen=True)
class Track:
    key: str
    x: float
    y: float
    vx: float
    vy: float = 0.0
    pedestrian: bool = False


@dataclass(frozen=True)
class Scene:
    stamp: float
    x: float
    y: float
    v: float
    vy: float
    cruise: float
    tracks: tuple[Track, ...]

    def valid(self):
        return (
            all(isfinite(k) for k in (self.stamp, self.x, self.y, self.v, self.vy, self.cruise))
            and 0 <= self.v <= 30
            and 0 < self.cruise <= 22
            and -4.4 <= self.y <= 0.9
            and self.tracks is not None
            and len({a.key for a in self.tracks}) == len(self.tracks)
            and all(all(isfinite(k) for k in (a.x, a.y, a.vx, a.vy)) for a in self.tracks)
        )


@dataclass(frozen=True)
class Plan:
    name: str
    lane: float
    acceleration: float
    speed: float
    stamp: float
    worker: int
    start: int
    end: int
    stop_at: float | None = None


def _acc(scene, lane, desired, *, crossing_profile=False):
    speed = desired
    for a in scene.tracks:
        if (
            crossing_profile
            and a.pedestrian
            and (abs(a.vy) > 0.05 or LANE - CROSSING_EDGE < a.y < CROSSING_EDGE)
        ):
            continue
        gap = a.x - scene.x
        if gap > 0 and abs(a.y - lane) < 2.1:
            speed = min(speed, max(0.0, a.vx + 0.48 * (gap - 6.0 - scene.v * 1.1)))
    return max(-5.0, min(2.4, 1.2 * (speed - scene.v))), speed


class HomePlanner:
    """Follow a lead vehicle or return to the route lane."""

    def solve(self, scene):
        start = perf_counter_ns()
        acc, v = _acc(scene, 0.0, scene.cruise)
        return Plan("home", 0.0, acc, v, scene.stamp, get_native_id(), start, perf_counter_ns())


class PassPlanner:
    """Take the adjacent lane, respecting the vehicle ahead in it."""

    def solve(self, scene):
        start = perf_counter_ns()
        acc, v = _acc(scene, LANE, scene.cruise)
        return Plan("pass", LANE, acc, v, scene.stamp, get_native_id(), start, perf_counter_ns())


class YieldPlanner:
    """Brake in the current corridor, without requesting a lateral switch."""

    def solve(self, scene):
        start = perf_counter_ns()
        return Plan(
            "yield", scene.y, -5.0, 0.0, scene.stamp, get_native_id(), start, perf_counter_ns()
        )


SKILLS = (HomePlanner(), PassPlanner(), YieldPlanner())


CROSSING_EDGE = 1.65
STOP_BUFFER = 7.0
REACTION_TIME = 0.5
APPROACH_GAIN = 1.2
ENTRY_INTERVAL = 1.25
FRONT_CLEARANCE = 2.65


class CrossingGuard:
    """Limit acceleration between decisions, using observed corridor occupancy only."""

    def __init__(self, step):
        if not isfinite(step) or not 0 < step <= STEP:
            raise ValueError("Invalid control interval")
        self.step = step
        self.deadlines = {}

    def limit(self, scene, acceleration):
        now = scene.stamp
        for o in scene.tracks:
            if not o.pedestrian or o.x <= scene.x:
                continue
            if LANE - CROSSING_EDGE < o.y < CROSSING_EDGE:
                self.deadlines[o.key] = (o.x, None)
            elif o.key in self.deadlines:
                x, deadline = self.deadlines[o.key]
                if deadline is None and abs(x - o.x) <= 0.5:
                    self.deadlines[o.key] = (x, now + ENTRY_INTERVAL)
        for key, (x, deadline) in list(self.deadlines.items()):
            # A lost track cannot confirm that the crossing is clear.
            dt = ENTRY_INTERVAL + self.step if deadline is None else deadline - now
            if dt <= 1e-8 or x < scene.x:
                del self.deadlines[key]
                continue
            # Bound travel up to the entry time. Include a small tracking allowance.
            room = x - FRONT_CLEARANCE - scene.x - 0.15
            allowed = 2 * (room - scene.v * dt) / dt**2
            acceleration = min(acceleration, max(-5.0, allowed))
        return acceleration


def release_acceleration(scene, planned_scene, plan):
    """Track the approach speed between decisions and resume on observed clearance."""
    if plan.name == "yield":
        return plan.acceleration
    if (
        plan.speed == scene.cruise
        and any(o.pedestrian and 0 < scene.x - o.x < 80 for o in scene.tracks)
        and not any(0 < o.x - scene.x < 50 for o in scene.tracks)
    ):
        # Avoid holding a throttle or brake pulse for a full behavior tick
        # after passing the crossing on an empty stretch.
        return max(-5.0, min(2.4, 4.0 * (scene.cruise - scene.v)))
    if scene.stamp == plan.stamp:
        return plan.acceleration
    entering = {
        p.key
        for p in planned_scene.tracks
        if p.pedestrian
        and LANE - CROSSING_EDGE < p.y < CROSSING_EDGE
        and 0 < p.x - planned_scene.x < 35
    }
    if not entering or not entering <= {p.key for p in scene.tracks if p.pedestrian}:
        return plan.acceleration
    if any(not o.pedestrian and 0 < o.x - scene.x < 6 + 2 * scene.v for o in scene.tracks):
        return plan.acceleration
    if not crossing_released(scene):
        # A 400 ms braking command can bring a rolling approach to a halt
        # even after the controller has already reached its target speed.
        # Re-evaluate braking only. The crossing guard still runs afterwards.
        stopping = scene.v**2 / 8 + REACTION_TIME * scene.v + STOP_BUFFER
        if (
            plan.acceleration < 0
            and scene.v <= plan.speed
            and any(
                p.key in entering
                and p.pedestrian
                and abs(p.vy) <= 0.05
                and LANE - CROSSING_EDGE < p.y < CROSSING_EDGE
                and stopping < p.x - scene.x < 30
                for p in scene.tracks
            )
        ):
            fresh = APPROACH_SKILLS[int(plan.name == "pass")].solve(scene)
            return min(0.0, fresh.acceleration)
        return plan.acceleration
    candidate = APPROACH_SKILLS[int(plan.name == "pass")].solve(scene)
    if candidate.speed < scene.cruise:
        return plan.acceleration
    return candidate.acceleration


def entry_acceleration(scene, planned_scene, decision):
    """Refresh longitudinal demand between decisions on a clear approach.

    Steering remains committed. The caller must still apply CrossingGuard.
    """
    plan = decision.plan
    base = release_acceleration(scene, planned_scene, plan)
    if planned_scene.stamp != plan.stamp or not 0 < scene.stamp - plan.stamp < STEP - 1e-8:
        return base
    walkers = [o for o in planned_scene.tracks if o.pedestrian]
    if len(walkers) != 1 or not LANE - CROSSING_EDGE < walkers[0].y < CROSSING_EDGE:
        return base
    if any(not o.pedestrian and -6 < o.x - scene.x < 50 for o in scene.tracks):
        return base
    people = [o for o in scene.tracks if o.pedestrian]
    if len(people) != 1 or people[0].key != walkers[0].key:
        return base
    person = people[0]
    gap = person.x - scene.x
    if (
        not FRONT_CLEARANCE < gap < 36
        or abs(person.x - walkers[0].x) > 0.5
        or person.vy * walkers[0].vy <= 0
        or abs(person.vy) <= 0.05
    ):
        return base
    if plan.name == "yield":
        if (
            decision.reason != "crossing"
            or not decision.allowed[0]
            or not crossing_released(scene)
            or abs(scene.y) > 0.6
            or abs(scene.vy) > 1.0
        ):
            return base
        return max(-5.0, min(2.4, 2.0 * (scene.cruise - scene.v)))
    if not LANE - CROSSING_EDGE < person.y < CROSSING_EDGE:
        return base
    # During re-entry, even a slight negative command cuts the throttle.
    # Allow coasting only below the simulated A2's level-road drag, once
    # the walker has crossed our lateral position and braking room remains.
    if (
        plan.name != "home"
        or scene.y >= LANE / 2
        or (person.y - scene.y) * person.vy <= 0
        or not -0.42 < base < 0
        or scene.v > plan.speed
        or gap <= scene.v**2 / 8 + REACTION_TIME * scene.v + STOP_BUFFER
    ):
        return base
    candidate = OUTLOOK_SKILLS[0].solve(scene)
    return min(0.0, candidate.acceleration)


def braking_speed(distance, reaction):
    """Positive root of v * reaction + v**2 / (2 * 4 m/s²) = distance."""
    b = 4 * reaction
    return 8 * distance / (sqrt(b * b + 8 * distance) + b)


def crossing_released(scene):
    """Resume only if every nearby crossing ahead is visibly clear."""
    released = False
    for person in scene.tracks:
        if not person.pedestrian:
            continue
        gap = person.x - scene.x
        if not -60 < gap < 40:
            continue
        outside = person.y > CROSSING_EDGE or person.y < LANE - CROSSING_EDGE
        departing = (person.y - LANE / 2) * person.vy > 0
        if gap > 0 and not (outside and departing):
            return False
        if outside and (departing or gap <= 0):
            released = True
    return released


def crossing_cap(scene, walker):
    """Pace the approach until the first decision with observed clearance."""
    gap = walker.x - scene.x
    if gap <= 0 or not LANE - 3.2 < walker.y < 3.2:
        return scene.cruise
    if abs(walker.vy) <= 0.05:
        # A stationary person blocks both lanes. Keep braking room, and never
        # accelerate towards the crossing on an assumption that they will leave.
        return min(scene.v, braking_speed(max(0.0, gap - STOP_BUFFER), 2.6))
    edge = CROSSING_EDGE if walker.vy > 0 else LANE - CROSSING_EDGE
    remaining = (edge - walker.y) / walker.vy
    if remaining <= 0:
        return scene.cruise
    # Round up to the next observation. Even if the walker is almost clear,
    # leave space to stop if they pause or reverse before that observation.
    horizon = max(1, ceil(remaining / STEP)) * STEP
    distance = max(0.0, gap + min(walker.vx, 0.0) * horizon - STOP_BUFFER)
    # Reserve the reaction margin until the last occupied decision.
    # Over the last tick bound next speed by the remaining braking distance,
    # including travel during this tick. A forecast never disables the veto.
    if horizon <= STEP:
        free = max(0.0, distance - 0.5 * STEP * scene.v)
        limit = braking_speed(free, STEP / 2)
        target = scene.v + (limit - scene.v) / (APPROACH_GAIN * STEP)
        return min(scene.cruise, max(0.0, target))
    return min(scene.cruise, braking_speed(distance, horizon - STEP + REACTION_TIME))


def arrival_cap(scene, walker):
    """Pace the last approach for a rolling entry after the clearance interval."""
    gap = walker.x - scene.x
    if (
        not 0 < gap <= 36
        or abs(walker.vy) <= 0.05
        or not LANE - CROSSING_EDGE < walker.y < CROSSING_EDGE
    ):
        return crossing_cap(scene, walker)
    edge = CROSSING_EDGE if walker.vy > 0 else LANE - CROSSING_EDGE
    remaining = (edge - walker.y) / walker.vy
    window = remaining + ENTRY_INTERVAL
    # Keep distance for a bounded acceleration ramp at the end of the
    # window. A track approaching longitudinally reduces the available room.
    distance = gap + min(0.0, walker.vx) * remaining
    room = distance - FRONT_CLEARANCE - 0.2
    ramp = min(3.0, window) - STEP
    pace = max(room - 0.5 * 2.4 * ramp**2, 0.45 * room) / window
    # Enforce braking room at the next decision even if the walker pauses.
    free = max(0.0, distance - STOP_BUFFER - STEP * scene.v / 2)
    reaction = REACTION_TIME if remaining > STEP else 0.0
    limit = braking_speed(free, STEP / 2 + reaction)
    target = scene.v + (limit - scene.v) / (APPROACH_GAIN * STEP)
    return max(0.0, min(scene.cruise, target, pace))


class ApproachPlanner:
    """Meter speed before merging or approaching a moving pedestrian."""

    def __init__(self, lane, *, paced=False, predict_stop=False):
        self.lane = lane
        self.paced = paced
        self.predict_stop = predict_stop

    def solve(self, scene):
        start = perf_counter_ns()
        stop_at = None
        _, speed = _acc(scene, self.lane, scene.cruise, crossing_profile=True)
        for o in scene.tracks:
            gap = o.x - scene.x
            if gap <= 0:
                continue
            if o.pedestrian and (abs(o.vy) > 0.05 or LANE - CROSSING_EDGE < o.y < CROSSING_EDGE):
                cap = arrival_cap(scene, o)
                if self.paced and abs(o.vy) <= 0.05 and gap < 30:
                    # Coast through a pause only while retaining a braking envelope.
                    line = o.x - STOP_BUFFER
                    stop_at = min(stop_at, line) if stop_at is not None else line
                    cap = min(scene.v, braking_speed(max(0, gap - STOP_BUFFER), 0.9))
                speed = min(speed, cap)
            elif not o.pedestrian and self.lane == LANE and abs(o.y) < 1.8 and scene.y > -2.15:
                # The front car still occupies the lateral exit. A full-speed
                # proposal can be infeasible even when a rolling start is clear.
                time_to_clear = max(0.8, 2.4 * (1 + scene.y / 2.15))
                speed = min(speed, max(0.0, o.vx + (gap - 6.0) / time_to_clear))
        # Keep the ordinary gain whenever a lead or another crossing limits speed.
        resume = speed == scene.cruise and scene.v < speed and crossing_released(scene)
        gain = 2.0 if resume else APPROACH_GAIN
        acc = max(-5.0, min(2.4, gain * (speed - scene.v)))
        return Plan(
            "pass" if self.lane else "home",
            self.lane,
            acc,
            speed,
            scene.stamp,
            get_native_id(),
            start,
            perf_counter_ns(),
            stop_at if self.predict_stop else None,
        )


APPROACH_SKILLS = (ApproachPlanner(0.0), ApproachPlanner(LANE), YieldPlanner())


PACED_SKILLS = (ApproachPlanner(0.0, paced=True), ApproachPlanner(LANE, paced=True), YieldPlanner())


OUTLOOK_SKILLS = (
    ApproachPlanner(0.0, paced=True, predict_stop=True),
    ApproachPlanner(LANE, paced=True, predict_stop=True),
    YieldPlanner(),
)


def intent(scene, previous, enabled=True):
    """Observed braking and lateral drift. Never read a future actor pose."""
    dt = scene.stamp - previous.stamp if previous else 0
    old = {a.key: a for a in previous.tracks} if enabled and 0 < dt <= 0.61 else {}
    result = {}
    for a in scene.tracks:
        p = old.get(a.key)
        ax = max(-5.0, min(2.0, (a.vx - p.vx) / dt)) if p else 0.0
        vy = a.vy if enabled or a.pedestrian else 0.0
        if p and not a.pedestrian:
            vy = 0.5 * vy + 0.5 * (a.y - p.y) / dt
        result[a.key] = (ax, vy)
    return result


def forecast(scene, history, enabled):
    # Nominal and two stress hypotheses. These are possibilities, not calibrated odds.
    intentions = intent(scene, history, enabled)
    t = TIMES
    paths = []
    for a in scene.tracks:
        ax, vy = intentions[a.key]
        decel = np.array(
            [ax, min(-3.0, ax) if a.x > scene.x else ax, max(1.5, ax) if a.x < scene.x else ax]
        )[:, None]
        if a.pedestrian:
            decel[:] = 0
        horizon = np.minimum(t, np.minimum(1.6, np.maximum(a.vx, 0) / np.maximum(-decel, 1e-6)))
        x = a.x + a.vx * t + decel * horizon * (t - 0.5 * horizon)
        y = a.y + vy * (t if a.pedestrian else np.minimum(t, 2.0))
        if not a.pedestrian:
            y = np.clip(y, min(a.y, LANE), max(a.y, 0))
        paths.append((x, y, a.pedestrian))
    return paths, intentions


def rollout(scene, plans):
    t = TIMES
    a = np.array([p.acceleration for p in plans])[:, None]
    v = np.array([p.speed for p in plans])[:, None]
    ramp = np.minimum(t, abs(v - scene.v) / np.maximum(abs(a), 1e-6))
    x = scene.x + scene.v * t + a * ramp * (t - ramp / 2)
    for i, plan in enumerate(plans):
        if plan.stop_at is None:
            continue
        # If the pedestrian remains stationary, re-evaluate after the
        # committed tick and brake to the buffer rather than coasting for 4 s.
        start = x[i, 1]
        speed = max(0.0, scene.v + plan.acceleration * min(STEP, ramp[i, 1]))
        if speed > 0.0:
            decel = min(4.0, speed**2 / (2 * max(0.01, plan.stop_at - start)))
            duration = np.minimum(t[2:] - STEP, speed / decel)
            x[i, 2:] = start + duration * (speed - 0.5 * decel * duration)
    # Cubic Hermite interpolation preserves the lateral velocity at handover.
    u = np.minimum(t / 3.0, 1.0)
    dest = np.array([p.lane for p in plans])[:, None]
    y = scene.y + (dest - scene.y) * u**2 * (3 - 2 * u) + scene.vy * 3 * u * (1 - u) ** 2
    return x, y


def clearance(x, y, paths):
    # Axes: plan, forecast hypothesis, time. Inflate for the sample interval.
    result = np.full((len(x), 3, len(TIMES)), 12.0)
    for ox, oy, ped in paths:
        dx = np.abs(x[:, None, :] - ox) - (3.5 if ped else 5.6)
        dy = np.abs(y[:, None, :] - oy) - (CROSSING_EDGE if ped else 2.15)
        np.minimum(result, np.maximum(dx, dy), out=result)
    return result


def escape(x, y, paths):
    """After a 1 s prefix, brake in place laterally or brake and return home."""
    k = 4
    v = np.maximum(0.0, (x[:, k : k + 1] - x[:, k - 1 : k]) / 0.2)
    vy = (y[:, k : k + 1] - y[:, k - 1 : k]) / 0.2
    t = np.maximum(TIMES - 1.0, 0.0)
    ramp = np.minimum(t, v / 4.5)
    bx = np.where(t > 0, x[:, k : k + 1] + v * ramp - 2.25 * ramp**2, x)
    u = np.minimum(t, v / 4.5) / 3
    start = y[:, k : k + 1]
    options = []
    for target in (start, 0.0):
        by = np.where(
            t > 0, start + (target - start) * u**2 * (3 - 2 * u) + vy * 3 * u * (1 - u) ** 2, y
        )
        valid = (by.min(axis=1) >= -4.15) & (by.max(axis=1) <= 0.65)
        if target is not start:
            valid &= abs(by[:, -1]) <= 0.45
        options.append((clearance(bx, by, paths).min(axis=2) > 0) & valid[:, None])
    # Require one common fallback to cover as many hypotheses as possible.
    return np.maximum(*(o.mean(axis=1) for o in options))


@dataclass(frozen=True)
class Assessment:
    plans: tuple
    features: np.ndarray
    allowed: np.ndarray
    reserve: np.ndarray
    x: np.ndarray
    y: np.ndarray


def prepare(skill, scene, paths):
    start = perf_counter_ns()
    plan = skill.solve(scene)
    x, y = rollout(scene, (plan,))
    gap = clearance(x, y, paths)
    reserve = escape(x, y, paths)
    return plan, x, y, start, perf_counter_ns(), gap, reserve


def assess(scene, previous, active, plans, enabled=True, prepared=None):
    if prepared is None:
        paths, hints = forecast(scene, previous, enabled)
        x, y = rollout(scene, plans)
        gap = clearance(x, y, paths)
        reserve = escape(x, y, paths)
    else:
        hints = intent(scene, previous, enabled)
        x, y, gap, reserve = prepared
    nominal = gap[:, 0, :].min(axis=1)
    allowed = (gap[:, 0, :9].min(axis=1) > 0) & (y.min(axis=1) >= -4.15) & (y.max(axis=1) <= 0.65)
    allowed &= (nominal > 0) | np.array([abs(p.lane - scene.y) < 0.6 for p in plans])
    braking = any(ax < -0.8 for ax, _ in hints.values())
    crossing = any(abs(vy) > 0.25 for _, vy in hints.values())
    closing = max(
        (a.vx - scene.v for a in scene.tracks if a.x < scene.x and a.y < -1.75), default=0.0
    )
    f = np.column_stack(
        (
            (x[:, -1] - scene.x) / (4 * scene.cruise),
            -abs(y[:, -1]) / 3.5,
            [p.speed < 0.1 for p in plans],
            nominal <= 0,
            (gap.min(axis=2) <= 0).mean(axis=1),
            np.clip(nominal, -2, 8) / 8,
            np.full(3, scene.v / 18),
            [p.name != active for p in plans],
            np.full(3, braking),
            np.full(3, crossing),
            np.full(3, max(0.0, closing) / 15),
            np.clip((gap[:, 0, -1]) / 10, -1, 1),
            [0, 1, 0],
            [0, 0, 1],
        )
    )
    return Assessment(plans, f, allowed, reserve, x, y)


def basis(f):
    i, j = np.triu_indices(len(FEATURES))
    return np.column_stack((np.ones(len(f)), f, f[:, i] * f[:, j]))


@dataclass(frozen=True)
class Decision:
    plan: Plan
    reason: str
    scores: tuple
    recovery: tuple
    allowed: tuple
    overlap: bool = False
    workers: tuple = ()
    predictions: tuple = ()
    opportunity: Opportunity | None = None
    outlook: Outlook | None = None
    pass_forecast: PassForecast | None = None
    return_timing: ReturnTiming | None = None


def unstable_approach(scene, previous):
    """Require a recent speed sample before entering a lane with closing traffic."""
    if previous is None or not 0.0 < scene.stamp - previous.stamp <= 0.6:
        return True
    dt = scene.stamp - previous.stamp
    # A decelerating ego can lose its apparent rear clearance in one update.
    if scene.v - previous.v < -MAX_APPROACH_DECEL * dt:
        return True
    known = {o.key for o in previous.tracks if not o.pedestrian and abs(o.y - LANE) < 1.9}
    return any(
        o.key not in known
        for o in scene.tracks
        if not o.pedestrian and abs(o.y - LANE) < 1.9 and o.x < scene.x and o.vx > scene.v
    )


def observed_exits(scene, previous, confirmed):
    """Track walkers seen leaving the roadway, including a stop on the far curb."""
    if previous is None or not 0 < scene.stamp - previous.stamp <= 0.6:
        return set()
    old = {o.key: o for o in previous.tracks if o.pedestrian}
    exits = set()
    for person in scene.tracks:
        prior = old.get(person.key)
        if not person.pedestrian or prior is None or abs(person.x - prior.x) > 0.5:
            continue
        # Require continuous evidence on the same side, at least one metre
        # beyond the protected corridor. Revoke on the first inward movement.
        side = 1 if person.y > 0 else -1
        edge = CROSSING_EDGE if side > 0 else LANE - CROSSING_EDGE
        displacement = side * (person.y - prior.y)
        if (
            side * (person.y - edge) < 1.0
            or side * (prior.y - edge) < 0
            or not 0 <= displacement <= 1.2
            or side * person.vy < 0
        ):
            continue
        if person.key in confirmed or (side * prior.vy > 0.05 and displacement > 0):
            exits.add(person.key)
    return exits


class RecoverySelector:
    """One instance per drive. Submit, poll and commit on the owning thread."""

    def __init__(
        self,
        mode,
        weights=None,
        pool=None,
        *,
        mission=None,
        matched=False,
        anticipate=False,
        pass_check="off",
        return_estimator: ReturnEstimator | None = None,
    ):
        if mission is not None and (len(mission) != 2 or not all(map(isfinite, mission))):
            raise ValueError("Expected goal station and deadline")
        self.mission = mission
        if mode not in MODES:
            raise ValueError(mode)
        if mode in MODES[2:] and (
            weights is None
            or np.shape(weights) != (basis(np.zeros((1, len(FEATURES)))).shape[1],)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Missing or invalid recovery model")
        self.mode, self.weights, self.pool = mode, weights, pool
        if anticipate and (not matched or mode != "interactive" or mission is None):
            raise ValueError("Expected a matched interactive mission")
        if pass_check not in ("off", "observe", "defer", "staged") or (
            pass_check != "off" and not anticipate
        ):
            raise ValueError("Pass check requires a matched forecast mission")
        if return_estimator is not None and (
            pass_check == "off" or not isinstance(return_estimator, ReturnEstimator)
        ):
            raise ValueError("Expected an active pass check and return estimator")
        self.return_estimator = return_estimator
        self.pass_check = pass_check
        self.anticipate = anticipate
        self.matched = matched
        self.skills = (
            PACED_SKILLS if matched else (APPROACH_SKILLS if mode == "interactive" else SKILLS)
        )
        if anticipate:
            self.skills = OUTLOOK_SKILLS
        self.tree = RuleBehaviorPolicy()
        self.reset()

    def reset(self):
        for j in getattr(self, "jobs", ()):
            j.cancel()
        self.pending = None
        self.jobs = ()
        self.previous = None
        self.exited = set()
        self.active = "home"
        self.switch_time = -100.0

    def submit(self, scene):
        if self.pending is not None:
            raise RuntimeError("Previous generation still pending")
        if not scene.valid() or (self.previous and scene.stamp <= self.previous.stamp):
            raise ValueError("Invalid observation or clock")
        self.pending = scene
        if self.pool:
            try:
                paths, _ = forecast(scene, self.previous, self.mode != "no_intent")
                for skill in self.skills:
                    self.jobs += (self.pool.submit(prepare, skill, scene, paths),)
            except Exception:
                self.reset()
                raise

    def commit(self, scene, wait=False):
        old = self.pending
        if old is None:
            raise RuntimeError("No generation pending")
        if (
            not scene.valid()
            or not 0 <= scene.stamp - old.stamp <= 0.15
            or (scene.stamp == old.stamp and old != scene)
        ):
            self.reset()
            raise ValueError("Stale or inconsistent observation")
        if not wait and any(not j.done() for j in self.jobs):
            return None
        try:
            prepared = [j.result(timeout=1) for j in self.jobs] if self.pool else []
            if scene != old:
                # Rebuild the boundary conditions at the physical adoption time.
                prepared = []
            plans = (
                tuple(q[0] for q in prepared)
                if prepared
                else tuple(p.solve(scene) for p in self.skills)
            )
            xy = (
                tuple(np.concatenate([q[i] for q in prepared]) for i in (1, 2, 5, 6))
                if prepared
                else None
            )
            a = assess(scene, self.previous, self.active, plans, self.mode != "no_intent", xy)
            overlap = any(
                i[0].worker != j[0].worker and max(i[3], j[3]) < min(i[4], j[4])
                for i in prepared
                for j in prepared
            )
            return self.choose(scene, a, overlap)
        finally:
            for j in self.jobs:
                j.cancel()
            self.pending = None
            self.jobs = ()

    def choose(self, scene, a, overlap=False):
        f = a.features
        lead = any(
            not o.pedestrian
            and 0 < o.x - scene.x < 55
            and abs(o.y) < 1.8
            and o.vx < scene.cruise - 1.0
            for o in scene.tracks
        )
        if self.mode == "interactive" or self.matched:
            self.exited = observed_exits(scene, self.previous, self.exited)
        # Cover one decision period plus the approach to a potential crossing.
        # A stationary walker at either edge may step into the road before the next update.
        crossing = any(
            o.pedestrian
            and 0 < o.x - scene.x < scene.v**2 / 8 + REACTION_TIME * scene.v + STOP_BUFFER
            and (
                (
                    min(o.y, o.y + o.vy * 2.5) < CROSSING_EDGE
                    and max(o.y, o.y + o.vy * 2.5) > LANE - CROSSING_EDGE
                )
                or (abs(o.vy) <= 0.05 and LANE - 3.1 < o.y < 3.1 and o.key not in self.exited)
            )
            for o in scene.tracks
        )
        scores = 4 * f[:, 0] + 0.35 * f[:, 1] - 3 * f[:, 3] - 0.15 * f[:, 7]
        if self.mode in MODES[2:]:
            scores = scores + basis(f) @ self.weights
            if self.mode != "learned":
                scores -= 2.5 * (1 - a.reserve)
        if lead and scene.v < 0.8 * scene.cruise and a.plans[1].speed > scene.v + 2.0:
            scores[1] += 0.65
        valid = a.allowed.copy()
        # A new pass needs time for both lateral transitions. A fast vehicle
        # just beyond the rollout can trap the ego halfway through the return.
        if (
            scene.y > -0.45
            and self.active != "pass"
            and any(
                not o.pedestrian
                and abs(o.y - LANE) < 1.9
                and o.vx > scene.v
                and 0 <= scene.x - o.x <= 5.6 + 6.0 * (o.vx - scene.v)
                for o in scene.tracks
            )
        ):
            valid[1] = False
        stay_alongside = (
            self.mode == "interactive"
            and self.active in ("yield", "pass")
            and scene.y < LANE + 0.8
            and valid[1]
            and any(o.pedestrian and 0 < o.x - scene.x < 55 for o in scene.tracks)
            and any(
                not o.pedestrian and abs(o.y) < 1.8 and abs(o.x - scene.x) < 6.0
                for o in scene.tracks
            )
        )
        if stay_alongside:
            # A crossing can interrupt an overtake. Do not steer back alongside
            # the vehicle we were passing while both vehicles are braking.
            valid[0] = False
        if not lead and valid[0] and a.plans[0].speed >= a.plans[1].speed - 0.1:
            # The adjacent lane is for passing. End the maneuver when the
            # return is clear and the route lane permits the same target speed.
            valid[1] = False
        if not lead and scene.y > -0.4 and self.active != "pass":
            valid[1] = False
        if scene.stamp - self.switch_time < 0.8 and self.active in ("home", "pass"):
            index = int(self.active == "pass")
            if valid[index]:
                valid[1 - index] = False
        # Common admission check, applied before estimating the gap. Do
        # not strand a car already in the middle of a lateral transition.
        verify_gap = (
            valid[1]
            and self.active != "pass"
            and abs(scene.y) < 0.45
            and any(
                not o.pedestrian and abs(o.y - LANE) < 1.9 and o.x < scene.x and o.vx > scene.v
                for o in scene.tracks
            )
            and unstable_approach(scene, self.previous)
        )
        if verify_gap:
            valid[1] = False
        window = None
        reason = self.mode
        if self.mode in (*WINDOW_MODES, "mission_only") and not crossing and lead:
            if self.active != "pass" and abs(scene.y) < 0.45:
                window = estimate(
                    scene,
                    a,
                    intent(scene, self.previous),
                    bool(valid[1]),
                    self.mission,
                    price_wait=self.mode != "no_wait_cost",
                )
                if self.mode in WINDOW_MODES or window.late_return:
                    scores[1] += window.adjustment
                if (
                    self.mode in WINDOW_MODES
                    and window.rear_budget_s is not None
                    and (
                        window.return_eta_s is None
                        or window.return_eta_s - 1.2 > window.rear_budget_s
                    )
                ):
                    valid[1] = False
                reason = "wait_for_gap" if not valid[1] else "compare_starts"
            if (
                self.mode in WINDOW_MODES
                and self.active == "pass"
                and valid[1]
                and a.reserve[1] > 0
                and a.features[1, 3] == 0
                and a.plans[1].speed >= scene.cruise - 0.1
                and any(
                    o.x < scene.x and abs(o.y - LANE) < 1.9 and o.vx > scene.v and not o.pedestrian
                    for o in scene.tracks
                )
            ):
                scores[1] += 1.0
            if self.mode in WINDOW_MODES and self.active == "pass" and valid[0] and not valid[1]:
                # Return instead of stopping mid-transition if home remains feasible.
                if a.reserve[0] > 0 and a.features[0, 3] == 0:
                    scores[0] = max(scores[0], scores[2] + 0.01)
        if self.mode == "interactive" and not crossing:
            # Prefer a feasible rolling approach over alternating between a
            # hard stop and a lane change when a pedestrian hesitates.
            if any(
                o.pedestrian
                and 0 < o.x - scene.x < 30
                and LANE - CROSSING_EDGE < o.y < CROSSING_EDGE
                for o in scene.tracks
            ):
                for i in (0, 1):
                    if valid[i] and a.reserve[i] == 1 and f[i, 4] == 0:
                        scores[i] = max(scores[i], scores[2] + 0.01)
            if not lead and valid[0] and a.features[0, 3] == 0:
                # A moving walker is never a reason to initiate a pass.
                if any(o.pedestrian and 0 < o.x - scene.x < 55 for o in scene.tracks):
                    valid[1] = False
            if lead and valid[1] and a.features[1, 3] == 0 and scene.v < scene.cruise * 0.8:
                if a.plans[1].speed > a.plans[0].speed + 0.3 and not (
                    window and window.late_return
                ):
                    scores[1] = max(scores[1], scores[0] + 0.01)
        if stay_alongside and valid[1] and a.reserve[1] == 1 and f[1, 4] == 0:
            scores[1] = max(scores[1], scores[2] + 0.01)
        if verify_gap:
            reason = "verify_rear_gap"
        chosen = int(np.argmax(np.where(valid, scores, -np.inf))) if valid.any() else 2
        if self.mode == "tree":
            checks = {
                key: ActionAssessment(True, bool(ok), "route")
                for key, ok in zip((A.FOLLOW, A.BYPASS, A.YIELD), valid)
            }
            decision, _ = self.tree.choose(
                BehaviorContext(
                    scene.stamp, scene.stamp, True, blocked=lead, yield_required=crossing
                ),
                checks,
            )
            chosen = {A.FOLLOW: 0, A.BYPASS: 1, A.YIELD: 2}.get(
                decision.action, next((i for i in (0, 1, 2) if valid[i]), 2)
            )
        outlook = None
        if self.anticipate:
            outlook = project(
                scene, a, ENTRY_INTERVAL, CROSSING_EDGE, FRONT_CLEARANCE, self.mission[0]
            )
            if outlook and not crossing:
                original = chosen
                if (
                    outlook.return_gap_m is not None
                    and outlook.return_gap_m < 0
                    and valid[1]
                    and a.reserve[1] == 1
                    and f[1, 4] == 0
                    and scene.y < LANE + 0.8
                ):
                    chosen = 1
                if chosen == 2 and scene.v < 8:
                    # Avoid a stop-start cycle if the current corridor supports
                    # the same fallback across all motion hypotheses.
                    lane = int(scene.y < LANE / 2)
                    if (
                        abs(scene.y - a.plans[lane].lane) < 0.85
                        and valid[lane]
                        and a.reserve[lane] == 1
                        and f[lane, 4] == 0
                        and outlook.finish_s[lane] + 0.05 < outlook.finish_s[2]
                    ):
                        chosen = lane
                outlook = replace(outlook, switched=chosen != original)
        if crossing:
            chosen = 2
        if self.mode in WINDOW_MODES and not crossing:
            if chosen == 1:
                reason = "continue_pass" if self.active == "pass" else "start_pass"
            elif self.active == "pass" and chosen == 0:
                reason = "abort_pass" if lead else "rejoin"
            elif chosen == 2:
                reason = "yield"
        prediction = None
        if (
            self.pass_check != "off"
            and chosen == 1
            and self.active != "pass"
            and abs(scene.y) < 0.45
            and lead
        ):
            prediction = evaluate_pass(
                scene,
                a.plans[1],
                intent(scene, self.previous),
                self.mission,
                self.exited,
                reaction=REACTION_TIME,
                buffer=STOP_BUFFER,
                edge=CROSSING_EDGE,
            )
            # Missing a deadline alone is no reason to wait indefinitely.
            blocked = prediction.reason not in ("feasible", "late_return")
            if blocked and self.pass_check == "staged" and prediction.stop_in_pass_lane:
                reason = "staged_pass"
            elif blocked and self.pass_check in ("defer", "staged"):
                # Only defer before departure. Never force a lateral return
                # or grant admission to an action that failed a local check.
                valid[1] = False
                chosen = 0 if valid[0] else 2
                reason = "defer_pass" if valid[chosen] else "brake"
                prediction = replace(prediction, deferred=True)
        # Only time a departure that actually gets issued. The estimate
        # must not change admission or inherit a rejected plan's deadline.
        timing = None
        if self.return_estimator is not None and chosen == 1 and prediction is not None:
            timing = self.return_estimator.estimate(scene, a.plans[1], prediction)
        plan = a.plans[chosen]
        if plan.name != self.active:
            self.switch_time = scene.stamp
        self.previous, self.active = scene, plan.name
        return Decision(
            plan,
            "crossing" if crossing else ("brake" if not valid.any() else reason),
            tuple(map(float, scores)),
            tuple(map(float, a.reserve)),
            tuple(map(bool, valid)),
            overlap,
            tuple(p.worker for p in a.plans),
            tuple(
                (float(a.x[i, -1] - scene.x), float(f[i, 4]), float(p.speed))
                for i, p in enumerate(a.plans)
            ),
            window,
            outlook,
            prediction,
            timing,
        )
