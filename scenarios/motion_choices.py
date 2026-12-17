"""Moving checkpoint trials. Scripts are private to the simulator."""

from dataclasses import dataclass, replace
from math import atan2, cos, sin

import numpy as np
from shapely.geometry import LineString

from ..execution.behavior_task import RuleBehaviorTask
from ..execution.mission_runtime import hold_motion
from ..planning.behavior_policy import BehaviorAction, BehaviorDecision, RuleBehaviorPolicy
from .behavior_dynamics import DynamicBehaviorCase, DynamicBehaviorFixture
from .rule_behavior import route_plan

SPLIT = {
    "train": ("Town01", "Town03", "Town04"),
    "validation": ("Town05",),
    "test": ("Town02", "Town07"),
}
INTENTS = ("wait", "prepare")


@dataclass(frozen=True)
class MotionCase(DynamicBehaviorCase):
    seed: int = 0
    ack: float = 0
    crossing: bool = False
    challenge: bool = False

    @property
    def town(self):
        return self.name.split("-")[0]

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.ack <= 3 or not self.moving_checkpoint:
            raise ValueError("Invalid moving handover")


def cases():
    for index, town in enumerate(t for group in SPLIT.values() for t in group):
        for i in range(6 if town in SPLIT["test"] else 4):
            seed = 73100 + 10 * index + i
            rng = np.random.default_rng(seed)
            crossing = bool(i % 2)
            challenge = i >= 4
            start = (225 if i % 2 == 0 else 235) + rng.uniform(-5, 5)
            departure = (40 if i < 2 or challenge else 13) + rng.uniform(-1, 1)
            for prep, ack in ((0, 0), (10, 0), (0, 1.6), (10, 1.6)):
                yield MotionCase(
                    f"{town}-{seed}-p{prep}-a{round(ack * 10)}",
                    departure,
                    start,
                    prep,
                    speed=3.0,
                    horizon=53,
                    decision_time=1.5,
                    continuous_bypass=True,
                    reactive_bus=True,
                    moving_checkpoint=True,
                    settle_seconds=2,
                    allow_rejoin=True,
                    timed_clearance=True,
                    cancellation_clearance=True,
                    smooth_cancellation=True,
                    admission_guard=True,
                    sustained_gap=True,
                    compact_bypass=True,
                    wide_clearance=True,
                    mission_deadline=44 if index % 2 == 0 else 46,
                    traffic_initial_speed=2.5,
                    traffic_target_speed=5.5 if challenge else 2.5,
                    traffic_change_time=9.0,
                    pedestrian_speed=1.5,
                    seed=seed,
                    ack=ack,
                    crossing=crossing,
                    challenge=challenge,
                )


def segment(path, length=80):
    """Find a near-straight stretch compatible with the two-lane test fixture."""
    from collections import defaultdict

    import carla

    if not isinstance(length, int) or length < 27:
        raise ValueError("Expected at least 27 m of road")
    lanes = defaultdict(list)
    for wp in carla.Map(path.stem, path.read_text()).generate_waypoints(1.0):
        if not wp.is_junction:
            lanes[wp.road_id, wp.lane_id].append(wp)
    candidates = []
    for key, group in sorted(lanes.items()):
        group.sort(key=lambda p: p.s, reverse=key[1] > 0)
        for k in range(0, len(group) - length, 5):
            w = group[k : k + length + 1]
            xy = np.array([(p.transform.location.x, -p.transform.location.y) for p in w])
            vec = np.diff(xy, axis=0)
            bend = np.ptp(np.unwrap(np.arctan2(vec[:, 1], vec[:, 0])))
            if np.max(abs(np.linalg.norm(vec, axis=1) - 1)) > 0.05 or bend > 0.035:
                continue
            h = atan2(*vec[0, ::-1])
            local = (xy - xy[0]) @ np.array([[cos(h), -sin(h)], [sin(h), cos(h)]])
            if np.max(abs(local[:, 1])) > 0.65:
                continue
            candidates.append(
                (
                    bend,
                    dict(town=path.stem, road=key[0], lane=key[1], start=w[0].s, xy=local.tolist()),
                )
            )
    if not candidates:
        raise ValueError(f"No compatible segment in {path}")
    return max(candidates, key=lambda item: item[0])[1]


class TimedTask(RuleBehaviorTask, abstract=True):
    """Hold the stopped car for the first asynchronous cancellation acknowledgement."""

    ack = 0.0
    stopped_at = None

    def before_replan(self, ex, sensors=None):
        if (
            self.state == "CANCELLING"
            and self.stopped(ex)
            and self.pending
            and self.pending.action.name == "follow"
        ):
            if self.stopped_at is None:
                self.stopped_at = ex.elapsed_sim_time
            if ex.elapsed_sim_time < self.stopped_at + self.ack - 1e-8:
                hold_motion(ex, self, "await_cancel_ack")
                return
        super().before_replan(ex, sensors)


class RequestPolicy:
    """Both arms obey mandatory yield, interrupted commitments and live checks."""

    intent = None

    def __init__(self):
        self.baseline = RuleBehaviorPolicy()

    def choose(self, context, assessments, committed=None):
        decision, trace = self.baseline.choose(context, assessments, committed)
        if (
            not context.fresh()
            or context.yield_required
            or committed is not None
            or context.parking_requested
        ):
            return decision, trace
        if self.intent is None and assessments[BehaviorAction.FOLLOW].allowed:
            return BehaviorDecision(BehaviorAction.FOLLOW, "approach"), trace
        if self.intent == "wait" and context.blocked:
            return BehaviorDecision(BehaviorAction.WAIT, "wait_for_bus"), trace
        return decision, trace


class MotionFixture(DynamicBehaviorFixture):
    def __init__(self, spec, lane):
        if lane["town"] != spec.town:
            raise ValueError("Mismatched geometry")
        super().__init__(spec)
        self.center = np.asarray(lane["xy"])
        for action, route in [
            (BehaviorAction.FOLLOW, self._follow_route),
            (BehaviorAction.BYPASS, self.skills.routes[BehaviorAction.BYPASS]),
        ]:
            xy = np.array(route.path)
            xy[:, 1] += np.interp(xy[:, 0], *self.center.T)
            updated = route_plan(xy, spec.speed)
            if action == BehaviorAction.FOLLOW:
                self._follow_route, self._follow_line = updated, LineString(xy)
            else:
                self.skills.routes[action] = updated
                self.skills.lines[action] = LineString(xy)
        self.task = TimedTask(self.skills, action_timeout=150)
        self.task.ack = spec.ack
        self.ex.task_runner.tasks[0] = self.task
        self.task.policy = RequestPolicy()
        self.log = []

    def actors_at(self, now):
        actors = list(super().actors_at(now))
        if self.spec.crossing:
            y = 9.5 - self.spec.pedestrian_speed * now
            if y > -3:
                actors.append(
                    replace(self.pedestrian, x=26.0, y=y, velocity=self.spec.pedestrian_speed)
                )
        return [replace(a, y=a.y + np.interp(a.x, *self.center.T)) for a in actors]

    def features(self):
        ex = self.ex
        pm = ex.pm
        ego = pm.ego_vehicle
        actors = {a.agent_id: a for a in pm.agent_vehicles}
        traffic = actors[100]
        walker = actors.get(2)
        return dict(
            speed=ego.velocity,
            age=ex.elapsed_sim_time - pm.behavior_observed_at,
            bus_gap=actors[1].x - ego.x,
            traffic_gap=traffic.x - ego.x,
            closing=traffic.velocity,
            pedestrian=float(walker is not None),
            cross_y=walker.y if walker else 0.0,
            cross_speed=walker.velocity if walker else 0.0,
            remaining=self.spec.mission_deadline - ex.elapsed_sim_time,
            follow=float(self.task.pending.action.name == "follow"),
            active_age=ex.elapsed_sim_time - self.task.pending.started_at,
            ready=float(self.skills.preparation_delay == 0),
            queue=self.skills.preparation_delay,
            ack=self.task.ack,
        )

    def intervene(self, intent):
        if intent not in INTENTS:
            raise ValueError("Invalid request")
        super().intervene("request_bypass" if intent == "prepare" else "wait_for_bus")
        self.task.policy.intent = intent

    def finish(self):
        r = super().finish()
        history = r["history"]
        r["waiting"] = 0.05 * sum(
            row["speed"] < 0.05 and row["time"] > self.decision_stamp for row in self.records
        )
        r["yielded"] = any(h.get("action") == "yield" and h["state"] == "RUNNING" for h in history)
        r["bypassed"] = any(
            h.get("action") == "bypass" and h["state"] == "RUNNING" for h in history
        )
        for k, state in (("cancel", "SKILL_CANCELLED"), ("start_delay", "RUNNING")):
            r[k] = next(
                (
                    h["time"] - self.decision_stamp
                    for h in history
                    if h["time"] > self.decision_stamp
                    and h["state"] == state
                    and h.get("action") in {"follow", "bypass"}
                ),
                None,
            )
        return r
