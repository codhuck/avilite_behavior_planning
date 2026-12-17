"""Anticipatory yielding versus a reactive crossing guard, from a moving prefix."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from ..execution.behavior_skills import RouteBehaviorSkills
from ..planning.behavior_policy import BehaviorAction, BehaviorContext
from ..planning.transition_choice import TransitionTree
from .behavior_choices import BehaviorChoiceFixture, ChoiceCase
from .motion_choices import SPLIT, TimedTask
from .rule_behavior import route_plan


@dataclass(frozen=True)
class CrossingContext(BehaviorContext):
    approaching: bool = False


@dataclass(frozen=True)
class Crossing:
    town: str
    seed: int
    x: float
    y: float
    walk: float
    ack: float

    @property
    def name(self):
        return f"{self.town}-yield-{self.seed}-{self.ack:g}"


def crossings():
    for i, town in enumerate(t for towns in SPLIT.values() for t in towns):
        for j, (x, y, v) in enumerate(
            ((12, 9, 1.35), (19, 10, 0.95), (13, 9, 1.1), (10, 13, 0.75))
        ):
            seed = 81100 + 10 * i + j
            offset = np.random.default_rng(seed).uniform(-0.25, 0.25)
            for ack in (0.0, 1.6):
                yield Crossing(town, seed, x + offset, y, v, ack)


class CrossingFixture(BehaviorChoiceFixture):
    def __init__(self, spec, lane):
        if spec.town != lane["town"]:
            raise ValueError("Wrong road")
        self.spec = spec
        super().__init__(ChoiceCase(spec.name, "crossing", speed=3, traffic_count=0))
        self.bus = None
        x = np.linspace(0, 27, 109)
        route = route_plan(np.c_[x, np.interp(x, *np.array(lane["xy"]).T)], 3)
        self.skills = RouteBehaviorSkills(
            {BehaviorAction.FOLLOW: route},
            self.area,
            self.context,
            road_rules=False,
            timed_clearance=True,
            cancellation_clearance=True,
            smooth_cancellation=True,
        )
        self.task = TimedTask(self.skills)
        self.task.ack = spec.ack
        self.ex.task_runner.tasks[0] = self.task
        self.decision = None

    def actors_at(self, now):
        s = self.spec
        # The pedestrian becomes visible on the last observation before the fork.
        if now < 1.45 - 1e-8:
            return []
        y = s.y - now * s.walk
        return [replace(self.pedestrian, x=s.x, y=y, velocity=s.walk)] if y >= -3 else []

    def context(self, ex):
        # Only a visible approaching walker can support a voluntary early yield.
        ctx = super().context(ex)
        approaching = any(a.x > ex.ego_state.x - 1 and a.y >= 6.4 for a in ex.pm.agent_vehicles)
        return CrossingContext(**asdict(ctx), approaching=approaching)

    def prepare_checkpoint(self):
        while self.ex.elapsed_sim_time < 1.5 - 1.0e-8:
            self.tick(replan_dt=0.2)
        if self.ex.ego_state.velocity < 0.1 or self.task.pending.action.name != "follow":
            raise RuntimeError("Expected moving approach")
        return self.checkpoint()

    def checkpoint(self):
        return dict(
            ego=asdict(self.ex.ego_state),
            time=self.ex.elapsed_sim_time,
            history=self.task.history.copy(),
            prefix=self.records.copy(),
            tracks=[asdict(a) for a in self.ex.pm.agent_vehicles],
        )

    def features(self):
        ex = self.ex
        (a,) = ex.pm.agent_vehicles
        return dict(
            speed=ex.pm.ego_vehicle.velocity,
            age=ex.elapsed_sim_time - ex.pm.behavior_observed_at,
            distance=a.x - ex.pm.ego_vehicle.x,
            cross_y=a.y,
            cross_speed=a.velocity,
            remaining=24 - ex.elapsed_sim_time,
            ack=self.task.ack,
        )

    def intervene(self, intent):
        if intent not in ("early", "reactive") or self.decision is not None:
            raise ValueError("Expected a single crossing choice")
        self.decision = self.ex.elapsed_sim_time
        self.task.policy = TransitionTree(None)
        self.task.policy.intent = intent

    def finish(self):
        while self.ex.elapsed_sim_time < 30 - 1.0e-8:
            row = self.tick(replan_dt=0.2)
            if (
                row["collision"]
                or row["contacts"]
                or self.task.state in ("BLOCKED", "CANCELLED", "COMPLETE")
            ):
                break
        end = self.ex.elapsed_sim_time
        complete = self.task.state == "COMPLETE"
        if complete:
            for _ in range(40):
                self.tick(replan_dt=0.2)
        collision = any(r["collision"] or r["contacts"] for r in self.records)
        outside = any(r["outside"] for r in self.records)
        safe = complete and not collision and not outside
        starts = [
            h for h in self.task.history if h["state"] == "RUNNING" and h.get("action") == "yield"
        ]
        return dict(
            completed=complete,
            state=self.task.state,
            reason=self.task.reason,
            safe_completion=safe,
            on_time=safe and end <= 24 + 1.0e-8,
            elapsed=end - self.decision,
            collision=collision,
            outside=outside,
            timeout=not complete and end >= 30 - 1.0e-8,
            waiting=0.05
            * sum(r["speed"] < 0.05 and self.decision < r["time"] <= end for r in self.records),
            yielded=bool(starts),
            start_delay=starts[0]["time"] - self.decision if starts else None,
            history=self.task.history,
            telemetry=self.records,
        )
