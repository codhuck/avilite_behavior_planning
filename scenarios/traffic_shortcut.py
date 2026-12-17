"""Stopped route selection on the surveyed bend, with identical actor scripts."""

import math
from dataclasses import asdict, dataclass, replace

from shapely.geometry import LineString

from ..planning.route_stopping import cancellation_speed_limit
from ..planning.traffic_shortcut import BendPolicy
from .rule_behavior import route_plan
from .traffic_divergence import DivergenceCase, DivergenceTrial
from .traffic_divergence import cases as prior


@dataclass(frozen=True)
class ShortcutCase(DivergenceCase):
    mode: str = "reference"


def cases():
    pool = {
        c.name[:-4]: ShortcutCase(**asdict(c)) for c in prior() if c.updated and c.layout == "pull"
    }
    for name in ("early", "queue", "restart", "reserve-lead", "waiting", "moving"):
        for mode in ("reference", "route", "pace"):
            if mode == "route" and name in ("waiting", "moving"):
                continue
            yield replace(pool[name], name=f"{name}-{mode}", mode=mode)


class ShortcutTrial(DivergenceTrial):
    def __init__(self, case):
        super().__init__(case)
        self.choice = None
        self.gains = None
        if case.mode != "reference":
            self.sensor.follow = BendPolicy(
                self.nominal, self.sensor.gate, case.side, pace=case.mode == "pace"
            )

    def choose(self, row):
        s = self.sensor
        policy = s.follow
        if (
            self.choice is not None
            or row["action"] != "yield"
            or row["state"] != "RUNNING"
            or s.hold
            or self.committed
            or not self.task.stopped(self.ex)
            or not policy.request(
                s.tracks, s.side, s.u, s.speed, row["time"], getattr(self.spec, "deadline", 24.0)
            )
        ):
            return
        sk = self.skills
        ego = self.ex.pm.ego_vehicle
        path = policy.alternate
        cap = cancellation_speed_limit(path, ego, self.spec.speed, sk.clearance, self.area)
        self.choice = "cancellation"
        if cap != self.spec.speed:
            return
        plan = route_plan(path, self.spec.speed)
        self.choice = sk._route_check(
            self.ex, self.action, proposal=plan, context=self.context(self.ex)
        )
        if self.choice != "clear":
            return
        sk.routes[self.action] = plan
        sk.lines[self.action] = LineString(path)
        policy.select()

    def tick(self, **kwargs):
        s = self.sensor
        # Use a more responsive cruise gain only on the open segment.
        # Restore the normal controller before terminal braking or cancellation.
        controller = self.ex.controller
        car = self.ex.ego_state
        if self.gains is not None:
            owner, gain = self.gains
            owner.valpha = gain
            self.gains = None
        if (
            self.spec.mode == "pace"
            and s.follow.inside
            and s.follow.separated
            and self.skills.active == self.action
            and not self.ex.motion_holds
            and math.dist((car.x, car.y), self.nominal[-1]) > 9
        ):
            self.gains = (controller, controller.valpha)
            controller.valpha = 1.85
            controller.cte_v_sum = max(controller.cte_v_sum, -125.0)
        row = super().tick(**kwargs)
        if self.spec.mode != "reference":
            self.choose(row)
        row.update(choice=self.choice, inside=getattr(s.follow, "inside", False))
        return row
