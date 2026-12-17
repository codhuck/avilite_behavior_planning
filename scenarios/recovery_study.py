"""Paired, traffic-matched study. Only the simulator and offline labeler see scripts."""

import hashlib
import math
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from avlite.c10_perception.c11_perception_model import EgoState

from ..execution.commands import DirectionalAckermannCommand
from ..execution.runtime import PlanningBasicSim
from ..planning.recovery_choice import (
    FEATURES,
    SKILLS,
    TIMES,
    CrossingGuard,
    RecoverySelector,
    Scene,
    Track,
    assess,
    basis,
    entry_acceleration,
    release_acceleration,
)

FAMILIES = ("pass", "rear", "brake", "merge", "crosswalk", "queue", "double", "mixed", "pinch")
# Same initial positions and lead motion for each member of a gap-duration triplet.
WINDOWS = {"window_short": 6.5, "window_medium": 8.0, "window_long": 11.0}
ALL_FAMILIES = FAMILIES + tuple(WINDOWS)
DT = 0.05
GOAL = 175.0
HORIZON = 20.0


@dataclass(frozen=True)
class Trial:
    family: str
    seed: int
    speed: float
    gap: float
    lead: float
    onset: float
    lag: float
    walk: float

    @classmethod
    def generate(cls, family, seed):
        if family in WINDOWS:
            rng = np.random.default_rng([seed, len(FAMILIES)])
            return cls(
                family,
                seed,
                float(rng.uniform(13.0, 16.5)),
                float(rng.uniform(38.0, 48.0)),
                float(rng.uniform(4.5, 7.0)),
                0.0,
                float(rng.uniform(32.0, 40.0)),
                0.0,
            )
        if family not in FAMILIES:
            raise ValueError(family)
        rng = np.random.default_rng([seed, FAMILIES.index(family)])
        return cls(
            family,
            seed,
            *map(
                float,
                [
                    rng.uniform(12.0, 16.5),
                    rng.uniform(38, 52),
                    rng.uniform(4.2, 8.5),
                    rng.uniform(1.0, 3.5),
                    rng.uniform(16, 40),
                    rng.uniform(1.05, 1.8),
                ],
            ),
        )

    def traffic(self, t):
        f = self.family
        tau = max(0, t - self.onset)
        b = min(tau, (self.lead - 1.0) / 2.8) if f in ("brake", "mixed") else 0
        speed = min(4.3, self.lead) if f == "crosswalk" else self.lead
        front = self.gap + speed * t - 2.8 * b * (tau - b / 2)
        a = [Track("lead", front, 0, speed - 2.8 * b)]
        if f in WINDOWS:
            velocity = self.speed + (self.lag - 5.6) / WINDOWS[f]
            a.append(Track("rear", -self.lag + velocity * t, -3.5, velocity))
        if f in ("rear", "double", "mixed"):
            a.append(Track("rear", -self.lag + (self.speed + 6) * t, -3.5, self.speed + 6))
        if f in ("queue", "double"):
            # Slower vehicle ahead in the passing lane, accelerating out of the queue.
            u = max(0, t - self.onset - 2)
            ramp = min(4, u)
            v = 3.0 if f == "queue" else self.speed + 1.0
            a.append(
                Track(
                    "queue",
                    self.gap + 19 + v * t + 1.7 * ramp * (u - ramp / 2),
                    -3.5,
                    v + 1.7 * ramp,
                )
            )
        if f == "pinch":
            # A second vehicle in the passing lane brakes after the pass starts.
            v = self.speed - 0.5
            u = max(0.0, t - 0.7 * self.onset)
            ramp = min(u, (v - 2) / 4.5)
            a.append(
                Track(
                    "pinch",
                    self.gap - 8 + v * t - 4.5 * ramp * (u - ramp / 2),
                    -3.5,
                    v - 4.5 * ramp,
                )
            )
        if f == "merge":
            # A car farther ahead changes from the passing lane into the route lane.
            z = min(1.0, tau / 3)
            a.append(
                Track(
                    "merge",
                    self.gap + 18 + (self.lead + 1) * t,
                    -3.5 + 3.5 * z * z * (3 - 2 * z),
                    self.lead + 1,
                    7 * z * (1 - z),
                )
            )
        if f in ("crosswalk", "mixed"):
            # A pedestrian crosses both corridors. The approach distance is varied.
            start = self.onset
            if f == "mixed":
                start = max(start, (106 + self.lag * 1.3 + 8) / (self.speed + 6) - 1.1 / self.walk)
            y = min(3.5, -6.4 + self.walk * max(0, t - start))
            a.append(
                Track(
                    "walker",
                    106 + self.lag * 0.3,
                    y,
                    0,
                    self.walk if t >= start and y < 3.5 else 0.0,
                    True,
                )
            )
        return tuple(a)

    def digest(self):
        h = hashlib.sha256()
        for step in range(round(HORIZON / DT) + 1):
            h.update(repr(self.traffic(step * DT)).encode())
        return h.hexdigest()


def labels(trial, scene, assessment):
    """Training only. Evaluate each frozen four-second proposal against future traffic."""
    f = assessment.features
    actual = np.full(3, 20.0)
    for j, t in enumerate(TIMES):
        for a in trial.traffic(scene.stamp + t):
            dx = abs(assessment.x[:, j] - a.x) - (3.25 if a.pedestrian else 4.8)
            dy = abs(assessment.y[:, j] - a.y) - (1.45 if a.pedestrian else 1.95)
            actual = np.minimum(actual, np.maximum(dx, dy))
    # A common reward for a single proposed action, not a trip success label.
    return 1.8 * f[:, 0] + 0.45 * f[:, 1] - 5.0 * (actual <= 0) - 0.9 * (actual < 1) - 0.2 * f[:, 7]


def fit(count):
    # Generate matched counterfactuals at a range of positions before and during a pass.
    rng = np.random.default_rng(811)
    pairs = []
    for i in range(count):
        tr = Trial.generate(FAMILIES[i % 6], 1000 + i)
        t = rng.uniform(0.5, 8.0)
        v = rng.uniform(6.0, tr.speed)
        x = t * (v + tr.speed) * 0.5
        y = rng.choice([0.0, -3.5, rng.uniform(-3.5, 0)])
        s = Scene(
            t, x, y, v, rng.uniform(-1.2, 1.2) if -3.5 < y < 0 else 0.0, tr.speed, tr.traffic(t)
        )
        if any(abs(o.x - x) < 5 and abs(o.y - y) < 2 for o in s.tracks):
            continue
        prev = Scene(t - 0.5, x - v * 0.5, y, v, 0.0, tr.speed, tr.traffic(t - 0.5))
        a = assess(s, prev, "home" if y > -1.75 else "pass", tuple(p.solve(s) for p in SKILLS))
        pairs.append(np.column_stack((a.features, labels(tr, s, a))))
    rows = np.vstack(pairs)
    design = basis(rows[:, :-1])
    weights = np.linalg.solve(
        design.T @ design + 5 * np.eye(design.shape[1]), design.T @ rows[:, -1]
    )
    return dict(
        features=FEATURES,
        weights=weights.tolist(),
        samples=len(rows),
        contexts=len(pairs),
        train_count=count,
        seed=811,
    ), rows


class BasicRoad:
    def __init__(self, trial):
        self.ego = EgoState(x=0.0, y=0.0, theta=0.0, velocity=trial.speed, length=4.5, width=1.8)
        self.world = PlanningBasicSim(self.ego)
        self.contact = False

    def observe(self, t, trial):
        e = self.ego
        return Scene(
            t, e.x, e.y, e.velocity, e.velocity * math.sin(e.theta), trial.speed, trial.traffic(t)
        )

    def step(self, steer, acc, t, trial):
        cmd = DirectionalAckermannCommand(
            steer=steer, acceleration=acc, direction=1, hold_brake=False
        )
        self.world.control_ego_state(cmd, DT)

    def close(self):
        pass


def separation(scene, last):
    gap = 1000.0
    for a, b in zip(scene.tracks, last.tracks):
        # Conservative swept road-aligned bounding rectangles between adjacent frames.
        x0, x1 = b.x - last.x, a.x - scene.x
        y0, y1 = b.y - last.y, a.y - scene.y
        dx = max(min(x0, x1), -max(x0, x1), 0) - (2.65 if a.pedestrian else 4.50)
        dy = max(min(y0, y1), -max(y0, y1), 0) - (1.25 if a.pedestrian else 1.84)
        gap = min(gap, max(dx, dy))
    return gap


def drive(
    trial,
    mode,
    weights,
    world,
    pool=None,
    trace=None,
    *,
    refiner=None,
    observe_until=HORIZON,
    deadline=HORIZON,
    matched=False,
    anticipate=False,
    adaptive_entry=False,
    pass_check="off",
    return_estimator=None,
):
    """Use the same deadline for maneuver evaluation and arrival scoring."""
    if not np.isfinite(deadline) or deadline <= 0:
        raise ValueError("Expected a positive finite deadline")
    if not np.isfinite(observe_until) or observe_until < deadline:
        raise ValueError("Observation must cover the mission horizon")
    if adaptive_entry and not (matched and anticipate and mode == "interactive"):
        raise ValueError("Adaptive entry requires the matched forecast policy")
    last_tick = round(observe_until / DT)
    if abs(last_tick * DT - observe_until) > 1e-8:
        raise ValueError("Observation must end on a simulator tick")
    advance = getattr(trial, "advance", None)
    policy = RecoverySelector(
        mode,
        weights,
        pool,
        mission=(GOAL, deadline),
        matched=matched,
        anticipate=anticipate,
        pass_check=pass_check,
        return_estimator=return_estimator,
    )
    guard = CrossingGuard(DT) if matched or mode == "interactive" else None
    last = world.observe(0.0, trial)
    steer = 0.0
    active = "home"
    switches = moving = passes = returns = aborts = hard = 0
    closest = 1000.0
    times = []
    lane = False
    reason = "timeout"
    stopped = 0
    overlap = 0
    workers = set()
    for i in range(last_tick + 1):
        t = i * DT
        s = world.observe(t, trial)
        gap = separation(s, last)
        closest = min(closest, gap)
        if advance and trial.min_gap <= 0:
            reason = "background_contact"
            break
        if gap <= 0 or world.contact:
            reason = "contact"
            break
        if not -4.35 <= s.y <= 0.85:
            reason = "boundary"
            break
        if s.x >= GOAL and abs(s.y) < 0.45 and abs(s.vy) < 0.6:
            returns += int(lane)
            reason = "complete" if t <= deadline + 1e-9 else "late"
            break
        if i == last_tick:
            break
        if i % 8 == 0:
            begin = perf_counter()
            policy.submit(s)
            decision = policy.commit(s, wait=True)
            times.append((perf_counter() - begin) * 1e3)
            plan = decision.plan
            planned_scene = s
            workers.update(decision.workers)
            overlap += int(decision.overlap)
            if plan.name != active:
                switches += 1
                moving += int(s.v > 1.0)
                if active == "pass" and plan.name == "home" and s.y < -0.4 and s.tracks[0].x > s.x:
                    aborts += 1
                active = plan.name
            hard += int(decision.reason == "brake")
            if trace is not None:
                trace.append(
                    dict(
                        t=t,
                        x=s.x,
                        y=s.y,
                        v=s.v,
                        action=active,
                        **({"outlook": asdict(decision.outlook)} if decision.outlook else {}),
                        **(
                            {"pass_forecast": asdict(decision.pass_forecast)}
                            if decision.pass_forecast
                            else {}
                        ),
                        **(
                            {"return_timing": asdict(decision.return_timing)}
                            if decision.return_timing
                            else {}
                        ),
                        reason=decision.reason,
                        predictions=decision.predictions,
                        opportunity=asdict(decision.opportunity) if decision.opportunity else None,
                        scores=decision.scores,
                        reserve=decision.recovery,
                        allowed=decision.allowed,
                        tracks=[asdict(o) for o in s.tracks],
                    )
                )
        if s.y < -3 and not lane:
            lane = True
            passes += 1
        if s.y > -0.45 and lane:
            lane = False
            returns += 1
        # Preserve the steering state across all skill changes.
        accel = plan.acceleration
        if guard:
            requested = (
                entry_acceleration(s, planned_scene, decision)
                if adaptive_entry
                else release_acceleration(s, planned_scene, plan)
            )
            accel = guard.limit(s, requested)
        # At walking speed vy vanishes even with a large heading error. Match
        # the feedback to the 5 m/s steering gain floor during a rolling restart.
        lateral_rate = s.vy * max(1.0, 5.0 / max(0.25, s.v))
        correction = 1.45 * (plan.lane - s.y) - 2.05 * lateral_rate
        desired = max(-0.24, min(0.24, 2.5 * correction / max(25.0, s.v**2)))
        nominal = steer + max(-0.032, min(0.032, desired - steer))
        if refiner is not None:
            offset = refiner.tick(s, decision)
            if offset:
                adjusted = correction + 1.45 * offset
                desired = max(-0.24, min(0.24, 2.5 * adjusted / max(25.0, s.v**2)))
            steer += max(-0.032, min(0.032, desired - steer))
            refiner.record(t, offset, nominal, steer)
        else:
            steer = nominal
        stopped += int(s.v < 0.2)
        if advance:
            advance(s)
        world.step(steer, accel, t + DT, trial)
        last = s
    return dict(
        family=trial.family,
        seed=trial.seed,
        mode=mode,
        reason=reason,
        success=int(reason == "complete"),
        time=t,
        progress=s.x,
        stopped=stopped * DT,
        min_gap=closest,
        changes=switches,
        moving=moving,
        entries=passes,
        returns=returns,
        aborts=aborts,
        emergency=hard,
        p95_ms=float(np.percentile(times, 95)),
        worker_count=len(workers),
        overlap=overlap,
        decisions=len(times),
        sensor=int(world.contact),
        **(trial.metrics() if advance else {}),
    )
