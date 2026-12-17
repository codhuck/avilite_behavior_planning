"""Matched crossing reversals and bounded approaches to a waiting lead."""

from dataclasses import asdict, dataclass, replace

from ..planning.traffic_reserve import StagedApproach, crossing_ceiling
from .traffic_recovery import (
    FollowingTask,
    RecoveryCase,
    RecoveryObservations,
    RecoveryTrial,
    stability_cases,
)


@dataclass(frozen=True)
class ReserveCase(RecoveryCase):
    reserve: bool = False
    reversal: float = 11.0


def cases():
    def pair(c):
        for enabled in (False, True):
            yield replace(c, name=c.name + ("-new" if enabled else "-old"), reserve=enabled)

    templates = {c.name[:-4]: ReserveCase(**asdict(c)) for c in stability_cases() if c.stable}
    for speed in (2.5, 1.5, 3.5):
        for i, reversal in enumerate((11.0, 11.0, 11.35), 1):
            yield from pair(
                replace(
                    templates["late-return"],
                    name=f"return-{speed}-{i}",
                    crossing_speed=speed,
                    reversal=reversal,
                )
            )
    yield from pair(replace(templates["late-return"], name="no-return", crossing_speed=0.0))
    for name in ("early", "restart", "reserve-lead", "queue"):
        yield from pair(replace(templates[name], name=name))
    yield from pair(replace(templates["early"], name="waiting", departure=60.0))
    yield from pair(replace(templates["early"], name="moving", departure=0.0, cruise=3.0))


class ReserveObservations(RecoveryObservations, abstract=True):
    def perceive(self, perception_model=None, sensors=None):
        super().perceive(perception_model, sensors)
        if not self.longitudinal:
            self.ceiling = self.limit = crossing_ceiling(self.tracks, self.u)


class ReserveTrial(RecoveryTrial):
    def __init__(self, case):
        super().__init__(case)
        if case.reserve:
            s = ReserveObservations(self.ex.pm)
            s.gate, s.guard, s.tracker = self.sensor.gate, self.sensor.guard, self.sensor.tracker
            s.longitudinal, s.side, s.enabled = self.sensor.longitudinal, case.side, True
            s.stable, s.hold, s.limit = True, True, None
            s.memory = self.sensor.memory
            s.follow = StagedApproach()
            self.ex.perception = self.sensor = s
            if not s.longitudinal:
                self.task = FollowingTask(self.skills)
                self.ex.task_runner.tasks[0] = self.task

    def actors_at(self, now):
        cars = super().actors_at(now)
        c = self.spec
        if cars and c.layout == "late":
            v = min(6.0, max(0.0, 2 * (now - 4))) - min(
                15.0, max(0.0, c.crossing_speed * (now - c.reversal))
            )
            g = self.sensor.gate
            x, y = g.center + g.axes @ [0, c.side * v]
            cars[0] = replace(cars[0], x=x, y=y)
        return cars
