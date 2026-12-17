"""Closed-course experiment. Refine the path only after a lane change is selected."""

from math import atan2, hypot
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .motion_diffusion import blend, vector_input
from .recovery_choice import LANE, clearance, escape, forecast, rollout

VARIANTS = {
    "diffusion": "finish",
    "refresh": "refresh",
    "guided": "guided_finish",
    "guided_refresh": "guided_refresh",
}
MIDPOINT = 0.15
RELEASE = 0.30
LIFETIME = 1.25


def snapshot(scene, lane, history):
    # Unroll the road and mirror the right-positive lateral axis into nuPlan.
    d = np.arange(0, 90.5, 0.5)
    u = np.minimum(d / (3 * scene.v), 1)
    y = scene.y + (lane - scene.y) * u**2 * (3 - 2 * u) + scene.vy * 3 * u * (1 - u) ** 2
    route = SimpleNamespace(path=np.c_[scene.x + d, -y])
    pose = (scene.x, -scene.y, atan2(-scene.vy, scene.v))
    ego = SimpleNamespace(x=pose[0], y=pose[1], theta=pose[2], velocity=hypot(scene.v, scene.vy))
    tensors = vector_input(route, ego, history)
    # The smooth reference is the tracking target. The map itself contains
    # both actual lane centers, including the approach behind the vehicle.
    lanes = tensors["lanes"][0]
    lanes.fill(0)
    c, sn = np.cos(pose[2]), np.sin(pose[2])
    for i, (start, center) in enumerate(
        (start, center) for start in (-15, 15, -45, 45, 75) for center in (0, LANE)
    ):
        dx = np.linspace(start, start + 30, 20)
        dy = scene.y - center
        lanes[i, :, 0] = c * dx + sn * dy
        lanes[i, :, 1] = -sn * dx + c * dy
        lanes[i, :-1, 2:4] = np.diff(lanes[i, :, :2], axis=0)
        lanes[i, :, 4:6] = np.array([sn, c]) * abs(LANE) / 2
        lanes[i, :, 6:8] = -lanes[i, :, 4:6]
        lanes[i, :, 11] = 1
    tensors["route_lanes"][0] = lanes[:25]
    return route, pose, tensors


def check_steps(xy, speed):
    """Keep the original first-point limit and reject later jumps in the guided horizon."""
    if xy.shape != (80, 2) or not np.isfinite(xy).all():
        raise ValueError("invalid_prediction")
    steps = np.linalg.norm(np.diff(xy[:30], axis=0, prepend=np.zeros((1, 2))), axis=1)
    limit = 0.1 * float(speed) + 1
    if steps[0] > limit:
        raise ValueError("discontinuous_start")
    # Allow speed to increase by up to 5 m/s per second after the first step.
    if np.any(steps[1:] > limit + 0.05 * np.arange(1, 30)):
        raise ValueError("discontinuous_path")


def check_path(scene, previous, plan, residual):
    """Veto a refinement if it introduces a conflict or removes a fallback."""
    x, y = rollout(scene, (plan,))
    candidate = y + np.interp(x, *residual, left=0, right=0)
    if not np.isfinite(candidate).all() or candidate.min() < -4.15 or candidate.max() > 0.65:
        return "boundary"
    paths, _ = forecast(scene, previous, True)
    both = np.vstack([y, candidate])
    xx = np.repeat(x, 2, axis=0)
    base, proposal = clearance(xx, both, paths)
    if (proposal[0] <= 0).any() or (proposal + 1e-6 < np.minimum(base, 0.2)).any():
        return "conflict"
    before, after = escape(xx, both, paths)
    if after < before:
        return "lost_fallback"
    return None


class Refinement:
    """One request at entry and one during lane alignment per direction. Two synchronous CPU calls with simulated release times."""

    def __init__(self, worker, variant, seed):
        self.worker = worker
        self.mode = VARIANTS[variant]
        self.seed = seed
        self.history = []
        self.events = []
        self.used = set()
        self.previous = None
        self.event = self.residual = None
        self.pending = False

    def stop(self, reason):
        if self.pending:
            self.worker.cancel()
            self.pending = False
        if self.event is not None:
            self.event["end"] = reason
        self.event = self.residual = None
        return 0.0

    def tick(self, s, decision):
        if not s.valid() or (self.previous and s.stamp <= self.previous.stamp):
            self.history.clear()
            self.previous = None
            return self.stop("invalid_scene")
        previous, self.previous = self.previous, s
        self.history.append(
            {
                a.key: (
                    a.x,
                    -a.y,
                    atan2(-a.vy, a.vx),
                    hypot(a.vx, a.vy),
                    0.8 if a.pedestrian else 1.84,
                    0.8 if a.pedestrian else 4.5,
                    a.pedestrian,
                )
                for a in s.tracks
            }
        )
        self.history = self.history[-41:]
        plan = decision.plan
        if plan.name not in ("home", "pass") or decision.reason in ("crossing", "brake") or s.v < 3:
            return self.stop("veto")
        if self.event and self.event["action"] != plan.name:
            self.stop("switched")
        if self.event is None:
            error = abs(plan.lane - s.y)
            phase = "entry" if error > 1.25 else "align"
            key = (plan.name, phase)
            if (
                key in self.used
                or error < 0.45
                or (
                    phase == "entry"
                    and decision.reason not in ("start_pass", "continue_pass", "rejoin")
                )
                or (
                    phase == "align"
                    and ((plan.name, "entry") not in self.used or s.vy * (plan.lane - s.y) <= 0)
                )
            ):
                return 0.0
            self.used.add(key)
            seed = self.seed * 4 + 2 * int(phase == "align") + int(plan.name == "home")
            event = dict(start=s.stamp, phase=phase, action=plan.name, seed=seed, controls=[])
            self.events.append(event)
            self.event = event
            begin = perf_counter()
            self.source = snapshot(s, plan.lane, self.history)
            reply = self.worker.start(
                self.mode, seed, s.stamp, self.source, sorted(self.history[-1])
            )
            self.pending = True
            event.update(prefix_s=perf_counter() - begin, nfe=reply["nfe"])
            if event["prefix_s"] > MIDPOINT:
                return self.stop("prefix_late")
            return 0.0
        event = self.event
        age = s.stamp - event["start"]
        if age >= LIFETIME - 1e-8:
            return self.stop("expired")
        if self.pending and age >= MIDPOINT - 1e-8:
            if age > MIDPOINT + 1e-8:
                return self.stop("missed_update")
            begin = perf_counter()
            if self.mode in ("refresh", "guided_refresh"):
                self.source = snapshot(s, plan.lane, self.history)
            reply, xy = self.worker.complete(s.stamp, self.source, sorted(self.history[-1]))
            self.pending = False
            route, pose, _ = self.source
            event.update(
                nfe=reply["nfe"],
                transport=reply["transport"],
                prediction=xy.tolist(),
                pose=pose,
                update=s.stamp,
            )
            try:
                check_steps(xy, self.source[2]["ego_current_state"][0, 4])
                path, peak = blend(route, pose, xy)
            except ValueError as exc:
                event["suffix_s"] = perf_counter() - begin
                return self.stop(str(exc))
            event.update(suffix_s=perf_counter() - begin, peak_m=peak)
            if event["suffix_s"] > RELEASE - MIDPOINT:
                return self.stop("suffix_late")
            self.residual = (path[:, 0], route.path[:, 1] - path[:, 1])
        if age < RELEASE - 1e-8:
            return 0.0
        if "released" not in event and age > RELEASE + 1e-8:
            return self.stop("missed_release")
        if s.x >= self.residual[0][0] + 20:
            return self.stop("past_path")
        reason = check_path(s, previous, plan, self.residual)
        if reason:
            return self.stop(reason)
        event.setdefault("released", s.stamp)
        return float(np.interp(s.x + 0.45 * s.v, *self.residual, left=0, right=0))

    def record(self, stamp, offset, original, actual):
        if self.event is not None and offset and abs(actual - original) > 1e-9:
            self.event["controls"].append([stamp, offset, original, actual])
