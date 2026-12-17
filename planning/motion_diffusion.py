"""Optional local path proposal on the forward two-lane motion fixtures."""

import math

import numpy as np
from shapely.geometry import LineString

from .behavior_policy import BehaviorAction, BehaviorDecision
from .behavior_tree import Action, Condition, Selector, Sequence, Status, Tick


def vector_input(route, ego, history):
    """Encode the selected corridor and up to two seconds of observed tracks."""
    rot = np.array(
        [[math.cos(ego.theta), -math.sin(ego.theta)], [math.sin(ego.theta), math.cos(ego.theta)]]
    )
    origin = np.array([ego.x, ego.y])
    points = (np.asarray(route.path) - origin) @ rot
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    lanes = np.zeros((70, 20, 12), np.float32)
    for i, lo in enumerate(np.arange(0, arc[-1] - 0.1, 32)[:25]):
        s = np.linspace(lo, min(lo + 32, arc[-1]), 20)
        xy = np.array([np.interp(s, arc, col) for col in points.T]).T
        delta = np.gradient(xy, axis=0)
        left = (
            2
            * np.c_[-delta[:, 1], delta[:, 0]]
            / np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-6)
        )
        lanes[i, :, :2] = xy
        lanes[i, :-1, 2:4] = np.diff(xy, axis=0)
        lanes[i, :, 4:6] = left
        lanes[i, :, 6:8] = -left
        lanes[i, :, 11] = 1
    if not history:
        raise ValueError("Missing observations")
    past = np.zeros((32, 21, 11), np.float32)
    frames = history[::-2][:21][::-1]
    for i, key in enumerate(sorted(frames[-1])[:32]):
        first = next(f[key] for f in frames if key in f)
        for j, frame in enumerate([frames[0]] * (21 - len(frames)) + frames):
            x, y, h, v, width, length, ped = frame.get(key, first)
            dx, dy = (np.array([x, y]) - origin) @ rot
            c, s = math.cos(h - ego.theta), math.sin(h - ego.theta)
            past[i, j] = [dx, dy, c, s, v * c, v * s, width, length, not ped, ped, 0]
    raw = dict(
        ego_current_state=np.array([0, 0, 1, 0, ego.velocity, 0, 0, 0, 0, 0], np.float32),
        neighbor_agents_past=past,
        static_objects=np.zeros((5, 10), np.float32),
        lanes=lanes,
        route_lanes=lanes[:25].copy(),
    )
    for name in ("lanes", "route_lanes"):
        n = len(raw[name])
        raw[name + "_speed_limit"] = np.zeros((n, 1), np.float32)
        raw[name + "_has_speed_limit"] = np.zeros((n, 1), bool)
    return {k: v[None] for k, v in raw.items()}


def blend(route, pose, xy):
    """Blend a smooth lateral residual, retaining the stop envelope and route endpoints."""
    xy = np.asarray(xy)
    if xy.shape != (80, 2) or not np.isfinite(xy).all():
        raise ValueError("invalid_prediction")
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    points = xy @ np.array([[c, s], [-s, c]]) + [x, y]
    path = np.array(route.path, float)
    # These fixtures are forward and single-valued in world x.
    if (np.diff(points[:, 0]) < -0.15).any() or (np.diff(path[:, 0]) <= 0).any():
        raise ValueError("reverse_prediction")
    end = min(points[-1, 0], x + 20, path[-1, 0])
    if end - x < 5:
        raise ValueError("short_prediction")
    keep = np.r_[True, np.diff(np.maximum.accumulate(points[:, 0])) > 1.0e-4]
    px, py = points[keep].T
    q = np.linspace(x, end, 17)
    residual = np.interp(q, px, py) - np.interp(q, *path.T)
    if np.max(np.abs(residual)) > 1.8:
        raise ValueError("outside_corridor")
    # Project the predicted offset onto a two-term basis with zero end slopes.
    u = (q - x) / (end - x)
    basis = np.sin(np.pi * u) ** 2
    coef = np.linalg.lstsq(np.c_[basis, basis * (2 * u - 1)], residual, rcond=None)[0]
    t = np.clip((path[:, 0] - x) / (end - x), 0.0, 1.0)
    curve = np.sin(np.pi * t) ** 2 * (coef[0] + coef[1] * (2 * t - 1))
    curve *= min(1.0, 0.35 / max(1.0e-8, np.max(abs(curve))))
    path[:, 1] += curve
    if (
        np.max(abs(curve)) < 1.0e-4
        or np.max(abs(np.gradient(np.gradient(path[:, 1], path[:, 0]), path[:, 0]))) > 0.15
    ):
        raise ValueError("unusable_curvature_or_offset")
    return path, float(np.max(abs(curve)))


class DiffusionBranch:
    """Offer one refinement at standstill. Fall back to the checked reference on rejection."""

    max_age = 0.5

    def __init__(self, policy, fixture, sample, delay, events, make_route):
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("Invalid release delay")
        self.policy, self.f, self.sample = policy, fixture, sample
        self.delay, self.events, self.make_route = delay, events, make_route
        self.pending = None
        self.installed = None
        self.done = False
        self.tree = Selector(
            "Trajectory",
            [
                Sequence(
                    "Refinement",
                    [
                        Condition("StoppedAndAdmitted", self._admitted),
                        Action("DiffusionOrReference", self._refine),
                    ],
                ),
                Action("KeepRuleDecision", self._preserve),
            ],
        )

    def _admitted(self, t):
        a = t.values["decision"].action
        ctx = t.values["context"]
        return (
            not self.done
            and a in (BehaviorAction.FOLLOW, BehaviorAction.BYPASS)
            and t.values["assessments"][a].allowed
            and ctx.fresh()
            and not ctx.yield_required
            and not ctx.parking_requested
            and t.values["committed"] is None
            and self.f.task.stopped(self.f.ex)
            and self.f.skills.active in (None, BehaviorAction.WAIT, BehaviorAction.YIELD)
        )

    def _preserve(self, t):
        if self.pending is not None:
            self.events.append(dict(status="interrupted"))
            self.pending = None
            self.done = True
        return Status.SUCCESS

    def _refine(self, t):
        ctx = t.values["context"]
        action = t.values["decision"].action
        skills = self.f.skills
        route = skills.routes[action]
        if self.pending is None:
            # The fixture supplies a scheduled release delay, not a prediction
            # of GPU runtime. Count the age of the captured observation too.
            input_age = ctx.stamp - ctx.observed_at
            if input_age + self.delay > self.max_age + 1e-8:
                self.events.append(
                    dict(
                        action=action.value,
                        age=input_age,
                        delay=self.delay,
                        status="reference",
                        reason="late_before_sampling",
                    )
                )
                self.done = True
                return Status.SUCCESS
            ego = self.f.ex.pm.ego_vehicle
            try:
                xy = self.sample(route, ego)
            except (TimeoutError, ValueError, OSError, RuntimeError) as error:
                self.events.append(
                    dict(status="reference", reason="sample_error", detail=str(error))
                )
                self.done = True
                return Status.SUCCESS
            self.pending = (ctx.stamp, ctx.observed_at, action, (ego.x, ego.y, ego.theta), xy)
        start, observed, requested, pose, xy = self.pending
        if requested != action:
            return self._preserve(t)
        elapsed = ctx.stamp - start
        age = ctx.stamp - observed
        expired = elapsed < 0 or age > self.max_age + 1e-8
        if not expired and elapsed + 1.0e-8 < self.delay:
            t.values["decision"] = BehaviorDecision(BehaviorAction.WAIT, "await_diffusion")
            return Status.SUCCESS
        self.done = True
        self.pending = None
        event = dict(action=action.value, age=age, status="reference")
        self.events.append(event)
        if expired:
            event["reason"] = "expired"
            return Status.SUCCESS
        try:
            path, offset = blend(route, pose, xy)
        except ValueError as error:
            event["reason"] = str(error)
            return Status.SUCCESS
        old_line = skills.lines[action]
        base = np.asarray(route.path)
        event["attempts"] = []
        for weight in (1.0, 0.5, 0.25):
            candidate = base + weight * (path - base)
            proposal = self.make_route(candidate, max(route.velocity))
            skills.routes[action] = proposal
            skills.lines[action] = LineString(candidate)
            skills._prepared_routes.pop(action, None)
            accepted = False
            try:
                check = skills.assess(self.f.ex, action, ctx)
                event["attempts"].append(check.reason)
                if check.allowed:
                    self.installed = (action, candidate)
                    event.update(status="diffusion", offset=offset * weight, stamp=ctx.stamp)
                    accepted = True
                    break
            finally:
                if not accepted:
                    skills.routes[action] = route
                    skills.lines[action] = old_line
                    skills._prepared_routes.pop(action, None)
        if not self.installed:
            event["reason"] = check.reason
        return Status.SUCCESS

    def choose(self, context, assessments, committed=None):
        if self.installed is not None:
            action, path = self.installed
            active = self.f.skills._active_route
            if (
                self.f.skills.active == action
                and active is not None
                and np.array_equal(active.path, path)
            ):
                self.events[-1]["active_at"] = context.stamp
                self.installed = None
        decision, trace = self.policy.choose(context, assessments, committed)
        t = Tick(
            dict(decision=decision, context=context, assessments=assessments, committed=committed)
        )
        self.tree.tick(t)
        return t.values["decision"], trace + t.trace
