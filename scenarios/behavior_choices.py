"""Deterministic behavior-choice episodes; scripts are separate from observations."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from avlite.c10_perception.c11_perception_model import AgentState, AgentType
from shapely.geometry import Polygon

from ..execution.behavior_skills import RouteBehaviorSkills
from ..planning.behavior_policy import ActionAssessment, BehaviorAction, BehaviorContext
from .rule_behavior import RuleBehaviorFixture, route_plan


@dataclass(frozen=True)
class ChoiceCase:
    """Physical parameters and injected faults, in metres and simulation seconds."""

    name: str
    family: str
    speed: float = 2.0
    lane_width: float = 4.2
    traffic_count: int = 1
    traffic_speed: float = 4.0
    traffic_spacing: float = 18.0
    pedestrian_speed: float = 0.8
    fault_duration: float = 0.0
    limit: int = 3200

    def __post_init__(self):
        if self.family not in {"bus", "crossing", "exit", "readiness", "observations"}:
            raise ValueError("Unknown choice scenario family")
        values = (
            self.speed,
            self.lane_width,
            self.traffic_speed,
            self.traffic_spacing,
            self.pedestrian_speed,
            self.fault_duration,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Scenario parameters must be finite")
        if not 0 < self.speed <= 5 or not 4 <= self.lane_width <= 5:
            raise ValueError("Unsupported speed or lane width")
        if self.traffic_count < 0 or self.traffic_speed <= 0 or self.traffic_spacing < 12:
            raise ValueError("Invalid traffic configuration")
        if self.pedestrian_speed <= 0 or self.fault_duration < 0 or self.limit <= 0:
            raise ValueError("Invalid pedestrian, fault or step limit")


def choice_cases() -> list[ChoiceCase]:
    """Fixed matrix declared before running; no success-based episode selection."""
    cases = []
    for index, (speed, width, traffic_speed) in enumerate(
        ((1.5, 4.2, 3), (2, 4.2, 4), (2.5, 4.6, 5))
    ):
        for family in ("bus", "crossing", "exit"):
            cases.append(
                ChoiceCase(
                    f"{family}-{index}",
                    family,
                    speed,
                    width,
                    index + 1,
                    traffic_speed,
                    pedestrian_speed=0.6 + 0.2 * index,
                )
            )
    for family in ("readiness", "observations"):
        for duration in (0.5, 2.0):
            cases.append(
                ChoiceCase(
                    f"{family}-{duration:g}", family, traffic_count=0, fault_duration=duration
                )
            )
    return cases


class ReadinessFaultSkills(RouteBehaviorSkills):
    """Test-only planner-unavailable signal. This is not measured model latency."""

    unavailable = False

    def assess(self, ex, action, context):
        if self.unavailable and action in {BehaviorAction.FOLLOW, BehaviorAction.BYPASS}:
            return ActionAssessment(False, False, "injected_planner_not_ready")
        return super().assess(ex, action, context)


class BehaviorChoiceFixture(RuleBehaviorFixture):
    """Execute a parameterized choice using the normal AVLite task and planners."""

    def __init__(self, case: ChoiceCase):
        self.case = case
        super().__init__(speed=case.speed, lane_width=case.lane_width)
        self.fault_started = None
        self.events = []
        self.previous_bodies = {}
        self.bus.agent_id = 1
        self.pedestrian.agent_id = 2
        if case.family == "exit":
            # A surveyed pull-out from the parallel bay into the adjacent lane.
            x = np.linspace(0, 80, 321)
            u = np.clip((x - 4) / 20, 0, 1)
            routes = {
                BehaviorAction.FOLLOW: route_plan(
                    np.c_[x, case.lane_width * u * u * (3 - 2 * u)], speed=case.speed
                )
            }
        else:
            routes = self.skills.routes
        self.skills = ReadinessFaultSkills(routes, self.area, self.context, road_rules=False)
        self.task.skills = self.skills
        self.traffic = [
            AgentState(
                agent_id=100 + i,
                x=40 + i * case.traffic_spacing,
                y=case.lane_width,
                theta=math.pi,
                velocity=case.traffic_speed,
            )
            for i in range(case.traffic_count)
        ]

    def context(self, ex) -> BehaviorContext:
        pm = ex.pm
        # Only the current actor list and timestamp reach the rule policy.
        if self.case.family == "exit":
            yield_required = any(
                a.velocity > 0.1 and -90 < a.x - ex.ego_state.x < 25 and a.y > 2
                for a in pm.agent_vehicles
            )
            blocked = False
        else:
            yield_required = any(
                a.agent_type == AgentType.PEDESTRIAN
                and a.x > ex.ego_state.x - 1
                and -2 < a.y < self.case.lane_width + 2.2
                for a in pm.agent_vehicles
            )
            blocked = any(
                a.velocity < 0.1 and abs(a.y) < 1 and a.x > ex.ego_state.x
                for a in pm.agent_vehicles
            )
        return BehaviorContext(
            ex.elapsed_sim_time,
            getattr(pm, "behavior_observed_at", -1),
            True,
            blocked,
            yield_required,
        )

    def actors_at(self, now: float) -> list:
        case = self.case
        actors = [] if case.family == "exit" else [self.bus]
        for i, actor in enumerate(self.traffic):
            if case.family == "exit":
                # Passing traffic and the departing ego share the same direction.
                actor.theta = 0.0
                actor.x = -20 - i * case.traffic_spacing + case.traffic_speed * now
                visible = actor.x < 110
            else:
                actor.x = 40 + i * case.traffic_spacing - case.traffic_speed * now
                visible = actor.x > -10
            if visible:
                actors.append(actor)
        if case.family == "crossing":
            if self.crossing_started is None and self.ex.ego_state.x > 22:
                self.crossing_started = now
                self.events.append(dict(time=now, event="crossing_started"))
            if self.crossing_started is not None:
                self.pedestrian.y = (
                    case.lane_width + 2.1 - case.pedestrian_speed * (now - self.crossing_started)
                )
                self.pedestrian.velocity = case.pedestrian_speed
                if self.pedestrian.y > -2:
                    actors.append(self.pedestrian)
        return actors

    def tick(self, *, perceive=True, replan_dt=0.05) -> dict:
        if not math.isfinite(replan_dt) or not 0.05 <= replan_dt <= 0.2:
            raise ValueError("Replanning interval must stay within the observation freshness bound")
        ex, case = self.ex, self.case
        now = float(ex.elapsed_sim_time)
        if case.family in {"readiness", "observations"}:
            if self.fault_started is None and ex.ego_state.x > 12:
                self.fault_started = now
                self.events.append(dict(time=now, event=case.family + "_fault"))
        fault = self.fault_started is not None and now - self.fault_started < case.fault_duration
        self.skills.unavailable = fault and case.family == "readiness"
        actors = self.actors_at(now)
        ex.world.pm.agent_vehicles = actors
        sync = getattr(ex.world, "sync_actors", None)
        if sync is not None:
            sync(actors)
        bodies = {a.agent_id: Polygon(a.get_bb_corners()) for a in actors}
        before = Polygon(ex.ego_state.get_bb_corners())
        ex.step(
            sim_dt=0.05,
            perception_dt=0.05,
            control_dt=0.05,
            replan_dt=replan_dt,
            pace_perception=False,
            pace_replan=replan_dt > 0.05,
            pace_control=False,
            call_perceive=perceive and not (fault and case.family == "observations"),
        )
        ego = ex.ego_state
        swept = before.union(Polygon(ego.get_bb_corners())).convex_hull
        collision = any(
            swept.intersects(body.union(self.previous_bodies.get(key, body)).convex_hull)
            for key, body in bodies.items()
        )
        self.previous_bodies = bodies
        row = dict(
            time=ex.elapsed_sim_time,
            x=ego.x,
            y=ego.y,
            speed=ego.velocity,
            state=self.task.state,
            reason=self.task.reason,
            action=self.task.pending.action.name if self.task.pending else None,
            collision=collision,
            outside=not self.area.covers(swept),
            fault=fault,
            observed_at=getattr(ex.pm, "behavior_observed_at", -1),
            actor_count=len(actors),
            contacts=len(getattr(ex.world, "contacts", ())),
        )
        self.records.append(row)
        return row

    def run(self, limit=None) -> dict:
        try:
            for _ in range(limit or self.case.limit):
                row = self.tick()
                if (
                    self.task.state in {"BLOCKED", "COMPLETE", "CANCELLED"}
                    or row["collision"]
                    or row["contacts"]
                ):
                    break
            actions = [r["action"] for r in self.task.history if r["state"] == "RUNNING"]
            expected = {
                "bus": ["wait", "bypass", "follow"],
                "crossing": ["wait", "bypass", "yield", "bypass", "follow"],
                "exit": ["yield", "follow"],
                "readiness": ["bypass", "wait", "bypass", "follow"],
                "observations": ["bypass", "wait", "bypass", "follow"],
            }[self.case.family]
            checks = dict(
                completed=self.task.state == "COMPLETE",
                action_sequence=actions == expected,
                no_contacts=not any(r["collision"] or r["contacts"] for r in self.records),
                inside_area=not any(r["outside"] for r in self.records),
            )
            if self.case.family in {"readiness", "observations"}:
                checks["fault_exercised"] = bool(self.events)
                # A brief fault can clear during braking. The contract requires
                # an acknowledged stop, not an unnecessary extra WAIT skill.
                checks["action_sequence"] = actions in (expected, ["bypass", "bypass", "follow"])
                cancellations = [
                    h
                    for h in self.task.history
                    if h["state"] == "SKILL_CANCELLED" and h.get("action") == "bypass"
                ]
                fault_stop = [
                    h
                    for h in cancellations
                    if self.fault_started is not None
                    and h["time"] >= self.fault_started
                    and h["time"] < self.fault_started + self.case.fault_duration + 3
                ]
                checks["acknowledged_fault_stop"] = bool(fault_stop) and all(
                    min(self.records, key=lambda r: abs(r["time"] - h["time"]))["speed"] <= 0.02
                    for h in fault_stop
                )
                resumed = [
                    h
                    for h in self.task.history
                    if h["state"] == "RUNNING" and h.get("action") == "bypass"
                ][1:]
                checks["resume_after_recovery"] = bool(resumed) and all(
                    h["time"] >= self.fault_started + self.case.fault_duration for h in resumed
                )
            return dict(
                case=asdict(self.case),
                passed=all(checks.values()),
                checks=checks,
                state=self.task.state,
                reason=self.task.reason,
                actions=actions,
                simulation_seconds=self.ex.elapsed_sim_time,
                events=self.events,
                history=self.task.history,
                telemetry=self.records,
            )
        finally:
            self.ex.stop()
