"""Paired bay approach and departure tests on surveyed OpenDRIVE lane segments."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentState
from avlite.c10_perception.c12_perception_strategy import PerceptionStrategy
from shapely.geometry import LineString

from ..execution.behavior_skills import RouteBehaviorSkills
from ..planning.behavior_policy import ActionAssessment, BehaviorAction, BehaviorContext
from .behavior_choices import BehaviorChoiceFixture, ChoiceCase
from .rule_behavior import route_plan

SPLITS = {
    "train": ("Town01", "Town03", "Town04"),
    "validation": ("Town05",),
    "test": ("Town06", "Town10HD"),
}
INTENTS = ("wait", "prepare")
FAULTS = ("clean", "bias", "delay", "dropout", "occlusion")


def extract_lane(path):
    """Pick a 60 m non-junction lane window by geometry alone, before driving."""
    import carla

    road_map = carla.Map(path.stem, path.read_text())
    groups = defaultdict(list)
    for wp in road_map.generate_waypoints(0.5):
        if not wp.is_junction:
            groups[wp.road_id, wp.lane_id].append(wp)
    best = None
    for key, group in sorted(groups.items()):
        group.sort(key=lambda w: w.s, reverse=key[1] > 0)
        for start in range(0, len(group) - 120, 20):
            w = group[start : start + 121]
            if min(p.lane_width for p in w) < 3.4:
                continue
            xy = np.array([(p.transform.location.x, -p.transform.location.y) for p in w])
            delta = np.diff(xy, axis=0)
            arc = np.r_[0, np.cumsum(np.linalg.norm(delta, axis=1))]
            angles = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
            bend = np.ptp(angles)
            if (
                arc[-1] < 58
                or arc[-1] > 62
                or np.max(np.diff(arc)) > 0.65
                or bend > 0.35
                or np.max(abs(np.diff(angles))) > 0.025
            ):
                continue
            if best is None or bend > best[0]:
                a = angles[8]
                local = (xy - xy[8]) @ np.array(
                    [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
                )
                best = (
                    bend,
                    dict(
                        town=path.stem,
                        road=key[0],
                        lane=key[1],
                        start_s=w[8].s,
                        origin=xy[8].tolist(),
                        yaw=a,
                        arc=(arc - arc[8]).tolist(),
                        xy=local.tolist(),
                        width=min(p.lane_width for p in w),
                        bend=bend,
                    ),
                )
    if best is None:
        raise ValueError(f"No suitable lane in {path}")
    return best[1]


@dataclass(frozen=True)
class TransferCase:
    town: str
    family: str
    seed: int
    fault: str
    busy: bool
    release: float
    rear_distance: float
    flow_speed: float
    deadline: float = 27.0

    @property
    def name(self):
        return f"{self.town}-{self.family}-{self.seed}-{self.fault}-{int(self.busy)}"


def matrix():
    """Use different traffic seeds per map and vary readiness within a traffic pair."""
    for index, town in enumerate(t for towns in SPLITS.values() for t in towns):
        for family in ("bay", "exit"):
            for i, fault in enumerate(FAULTS[1:]):
                seed = 1000 * (index + 1) + 100 * (family == "exit") + i
                rng = np.random.default_rng(seed)
                release = [3, 15, 10, 19][(index + i) % 4] + rng.uniform(-0.5, 0.5)
                distance = [13, 88, 32, 66][(index + i) % 4] + rng.uniform(-2, 2)
                speed = rng.uniform(3.8, 5.0)
                for busy in (False, True):
                    for mode in ("clean", fault):
                        yield TransferCase(town, family, seed, mode, busy, release, distance, speed)


class TrackFeed(PerceptionStrategy, abstract=True):
    """Modify copied detections only. Keep original timestamps for delayed frames."""

    def __init__(self, pm, fault):
        super().__init__(pm)
        if fault not in FAULTS:
            raise ValueError(fault)
        self.fault = fault
        self.frames = deque(maxlen=5)
        self.affected = 0

    def perceive(self, perception_model=None, sensors=None):
        pm = self.perception_model
        stamp = float(pm.simulation_time)
        self.frames.append((stamp, [replace(a) for a in pm.agent_vehicles]))
        observed, actors = self.frames[0 if self.fault == "delay" else -1]
        dropout = self.fault == "dropout" and 1.6 <= stamp < 2.4
        if self.fault == "bias":
            actors = [
                replace(a, x=a.x + 0.45, y=a.y - 0.15, velocity=a.velocity * 0.9) for a in actors
            ]
        hidden = self.fault == "occlusion" and 0.7 <= stamp < 3.0
        if dropout or hidden or observed < stamp or (self.fault == "bias" and actors):
            self.affected += 1
        pm.agent_vehicles = [] if dropout or hidden else actors
        pm.behavior_observed_at = observed
        pm.frame_valid = not dropout


class EntrySkills(RouteBehaviorSkills):
    """Admission gates only. Route, braking and task lifecycle checks stay active."""

    intent = None
    exit_lane = False
    launched = False
    resume_at = 0.0

    def assess(self, ex, action, context):
        if action == BehaviorAction.FOLLOW and self.active != action:
            tracks = ex.pm.agent_vehicles
            clear = not tracks or (self.exit_lane and all(a.x > 9 for a in tracks))
            if (
                self.intent is None
                or (self.intent == "wait" and not self.launched and not clear)
                or context.stamp + 1e-9 < self.resume_at
            ):
                return ActionAssessment(False, False, "await_route")
        return super().assess(ex, action, context)


class TransferFixture(BehaviorChoiceFixture):
    """One stationary checkpoint, fixed follow-up controller and two route requests."""

    def __init__(self, spec, lane):
        if spec.town != lane["town"] or spec.family not in ("bay", "exit"):
            raise ValueError("Wrong map or maneuver")
        self.spec = spec
        self.exit = spec.family == "exit"
        super().__init__(ChoiceCase(spec.name, "exit", speed=3, traffic_count=0))
        self.arc = np.array(lane["arc"])
        self.xy = np.array(lane["xy"])
        self.theta = np.unwrap(np.arctan2(*np.gradient(self.xy, axis=0).T[::-1]))
        self.shift = 4.2 if self.exit else 0.0
        self.road = LineString(self.xy + [0, self.shift])
        self.lane_width = lane["width"]
        # A synthetic service strip on the right of the surveyed lane.
        self.area = (
            self.road.buffer(self.lane_width / 2)
            .union(LineString([self.pose(s, -4.2)[:2] for s in self.arc]).buffer(2.25))
            .union(LineString([self.pose(s, -2.1)[:2] for s in self.arc]).buffer(1.9))
        )
        self.paths = {}
        for intent in INTENTS:
            end = 40 if self.exit else (28 if intent == "wait" else 50)
            samples = np.linspace(0, end, 2 * end + 1)
            u = np.clip((samples - (3 if self.exit else end - 23)) / 20, 0, 1)
            offsets = -4.2 * (1 - u * u * (3 - 2 * u) if self.exit else u * u * (3 - 2 * u))
            self.paths[intent] = route_plan(
                [self.pose(s, d)[:2] for s, d in zip(samples, offsets)], 3
            )
        self.intent = None
        self.skills = self.make_skills("wait")
        self.task.skills = self.skills
        self.feed = TrackFeed(self.ex.pm, spec.fault)
        self.ex.perception = self.feed
        self.decision_stamp = None
        self.skills.exit_lane = self.exit

    def pose(self, s, d):
        yaw = float(np.interp(s, self.arc, self.theta))
        x, y = [np.interp(s, self.arc, col) for col in self.xy.T]
        extra = s - np.clip(s, self.arc[0], self.arc[-1])
        return (
            x + extra * math.cos(yaw) - d * math.sin(yaw),
            self.shift + y + extra * math.sin(yaw) + d * math.cos(yaw),
            yaw,
        )

    def make_skills(self, intent):
        return EntrySkills(
            {BehaviorAction.FOLLOW: self.paths[intent]},
            self.area,
            self.context,
            road_rules=False,
            timed_clearance=True,
            cancellation_clearance=True,
            smooth_cancellation=True,
        )

    def actors_at(self, now):
        spec = self.spec
        if self.exit:
            s = now * spec.flow_speed - spec.rear_distance
            x, y, yaw = self.pose(s, 0)
            return (
                [AgentState(agent_id=10, x=x, y=y, theta=yaw, velocity=spec.flow_speed)]
                if s < 54
                else []
            )
        # A parked car moves into a private drive, away from the travel lane.
        distance = max(0, now - spec.release) * 1.5
        x, y, yaw = self.pose(28, -4.2 - distance)
        return (
            [
                AgentState(
                    agent_id=11, x=x, y=y, theta=yaw - math.pi / 2, velocity=1.5 if distance else 0
                )
            ]
            if distance < 7
            else []
        )

    def context(self, ex):
        pm = ex.pm
        return BehaviorContext(
            ex.elapsed_sim_time,
            getattr(pm, "behavior_observed_at", -1),
            getattr(pm, "frame_valid", False),
        )

    adaptive_replan = False

    @staticmethod
    def replan_interval(age):
        # Leave one 50 ms simulation tick before the normal 300 ms expiry.
        return 0.2 if 0 <= age <= 0.05 + 1e-8 else 0.05

    def tick(self):
        ex = self.ex
        age = ex.elapsed_sim_time - getattr(ex.pm, "behavior_observed_at", ex.elapsed_sim_time)
        interval = self.replan_interval(age) if self.adaptive_replan else 0.2
        context = self.task.last_context
        row = super().tick(replan_dt=interval)
        if self.adaptive_replan:
            row["interval"] = interval
            row["decision_age_before_step"] = (
                row["time"] - 0.05 - context.observed_at if context else None
            )
        if row["state"] == "RUNNING" and row["action"] == "follow":
            self.skills.launched = True
        row["fault"] = not self.context(ex).healthy
        row["tracks"] = [[a.x, a.y, a.velocity] for a in ex.pm.agent_vehicles]
        return row

    def checkpoint(self):
        ex = self.ex
        return dict(
            time=ex.elapsed_sim_time,
            ego=asdict(ex.ego_state),
            history=list(self.task.history),
            frames=[(t, [asdict(a) for a in tracks]) for t, tracks in self.feed.frames],
            command=asdict(ex._last_cmd),
            task=asdict(self.task.pending),
            active=self.skills.active,
            observed_at=ex.pm.behavior_observed_at,
            records=list(self.records),
        )

    def prepare_checkpoint(self):
        while self.ex.elapsed_sim_time + 1e-9 < 1:
            self.tick()
        if self.task.state != "RUNNING" or self.task.pending.action.name != "wait":
            raise RuntimeError("Expected a stationary waiting checkpoint")
        return self.checkpoint()

    def features(self):
        ex = self.ex
        actor = ex.pm.agent_vehicles[0] if ex.pm.agent_vehicles else None
        return dict(
            exit=float(self.exit),
            width=self.lane_width,
            bend=float(np.ptp(self.theta)),
            age=ex.elapsed_sim_time - ex.pm.behavior_observed_at,
            x=actor.x if actor else 0.0,
            y=actor.y if actor else 0.0,
            speed=actor.velocity if actor else 0.0,
            visible=float(actor is not None),
            ego_speed=ex.ego_state.velocity,
            remaining=self.spec.deadline - ex.elapsed_sim_time,
            active_wait=float(self.task.pending.action.name == "wait"),
            active_age=ex.elapsed_sim_time - self.task.pending.started_at,
            ready=float(not self.spec.busy),
        )

    def intervene(self, intent):
        if self.intent is not None or intent not in INTENTS:
            raise ValueError("Expected one wait or prepare request")
        self.intent = self.skills.intent = intent
        self.decision_stamp = self.ex.elapsed_sim_time
        # Keep the running WAIT request and its owner until normal cancellation.
        self.skills.routes[BehaviorAction.FOLLOW] = self.paths[intent]
        self.skills.lines[BehaviorAction.FOLLOW] = LineString(self.paths[intent].path)
        self.skills.resume_at = self.decision_stamp + (
            6 if self.spec.busy and intent == "prepare" else 0
        )

    def finish(self):
        while self.ex.elapsed_sim_time < 36 - 1e-8:
            row = self.tick()
            if (
                row["state"] in ("BLOCKED", "COMPLETE", "CANCELLED")
                or row["collision"]
                or row["contacts"]
            ):
                break
        arrival = self.ex.elapsed_sim_time
        complete = self.task.state == "COMPLETE"
        if complete:
            while self.ex.elapsed_sim_time < arrival + 2 - 1e-8:
                self.tick()
        history = self.task.history
        starts = [
            e["time"] for e in history if e["state"] == "RUNNING" and e.get("action") == "follow"
        ]
        collision = any(r["collision"] or r["contacts"] for r in self.records)
        outside = any(r["outside"] for r in self.records)
        safe = complete and not collision and not outside
        return dict(
            completed=complete,
            safe_completion=safe,
            on_time=safe and arrival <= self.spec.deadline + 1e-8,
            elapsed=arrival - self.decision_stamp,
            state=self.task.state,
            reason=self.task.reason,
            collision=collision,
            outside=outside,
            timeout=not complete and arrival >= 36 - 1e-8,
            start_delay=starts[0] - self.decision_stamp if starts else None,
            waiting=0.05
            * sum(
                r["speed"] < 0.05 and self.decision_stamp < r["time"] <= arrival
                for r in self.records
            ),
            cancellations=sum(e["state"] == "SKILL_CANCELLED" for e in history),
            faults=self.feed.affected,
            history=history,
            telemetry=self.records,
        )
