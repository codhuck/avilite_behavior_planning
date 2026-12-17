"""Declared acceleration and crossing challenges for cancellation recovery.

Scripts use simulation time, never the selected action. The executor receives
only current actors; event times and future velocities stay in this fixture.
"""

import math
from dataclasses import dataclass, replace

from .behavior_counterfactuals import CounterfactualCase, CounterfactualFixture


@dataclass(frozen=True)
class DynamicBehaviorCase(CounterfactualCase):
    traffic_initial_speed: float = 3.0
    traffic_target_speed: float = 3.0
    traffic_change_time: float = 10.0
    traffic_acceleration: float = 1.0
    pedestrian_start: float = -1.0
    pedestrian_speed: float = 1.2
    pedestrian_x: float = 27.0

    def __post_init__(self):
        super().__post_init__()
        if not (
            0 <= self.traffic_initial_speed <= 8
            and 0 <= self.traffic_target_speed <= 8
            and self.traffic_change_time > self.decision_time
            and 0 < self.traffic_acceleration <= 3
            and (self.pedestrian_start == -1 or self.pedestrian_start > self.decision_time)
            and 0 < self.pedestrian_speed <= 2
            and 20 <= self.pedestrian_x <= 60
        ):
            raise ValueError("Invalid dynamic challenge")


def dynamic_behavior_cases() -> list[DynamicBehaviorCase]:
    """Eight predeclared cases; neither training nor success-selected cases."""
    base = DynamicBehaviorCase(
        "dynamic",
        16,
        180,
        0,
        speed=3,
        horizon=95,
        decision_time=1.5,
        moving_checkpoint=True,
        continuous_bypass=True,
        reactive_bus=True,
        settle_seconds=5,
        allow_rejoin=True,
        timed_clearance=True,
        cancellation_clearance=True,
    )
    cases = [
        replace(
            base,
            name=f"acceleration-{start}",
            traffic_change_time=start,
            traffic_initial_speed=2,
            traffic_target_speed=6,
            traffic_acceleration=1.0,
        )
        for start in (7, 13)
    ]
    cases += [
        replace(
            base,
            name=f"braking-{start}",
            traffic_change_time=start,
            traffic_initial_speed=5,
            traffic_target_speed=1,
            traffic_acceleration=2.0,
        )
        for start in (7, 13)
    ]
    cases += [
        replace(
            base,
            name=f"crossing-{start}-{speed:g}",
            pedestrian_start=start,
            pedestrian_speed=speed,
            traffic_start=220,
        )
        for start in (7, 12)
        for speed in (0.8, 1.6)
    ]
    return cases


def opportunity_cases() -> list[DynamicBehaviorCase]:
    """Long-wait reproducer, viable passes and counterexamples with shared prefixes."""
    base = DynamicBehaviorCase(
        "long-stop",
        65,
        245,
        0,
        horizon=80,
        continuous_bypass=True,
        reactive_bus=True,
        settle_seconds=5,
        allow_rejoin=True,
        timed_clearance=True,
        cancellation_clearance=True,
        smooth_cancellation=True,
        admission_guard=True,
    )
    return [
        base,
        replace(
            base,
            name="slow-opponent",
            traffic_start=200,
            traffic_initial_speed=2,
            traffic_target_speed=2,
        ),
        replace(base, name="short-stop", bus_departure=16),
        replace(base, name="departure-mid-pass", bus_departure=24),
        replace(base, name="small-gap", traffic_start=160, bus_departure=30),
        replace(base, name="late-crossing", pedestrian_start=12, pedestrian_speed=1.6),
        replace(base, name="late-acceleration", traffic_change_time=10, traffic_target_speed=6),
    ]


def changing_motion(now: float, initial: float, target: float, start: float, acceleration: float):
    """Analytic displacement and speed for a bounded acceleration pulse."""
    elapsed = max(0.0, now - start)
    duration = abs(target - initial) / acceleration
    ramp = min(elapsed, duration)
    signed = math.copysign(acceleration, target - initial)
    speed = initial + signed * ramp
    distance = initial * min(now, start) + initial * ramp + signed * ramp**2 / 2
    distance += target * max(0.0, elapsed - duration)
    return distance, speed


class DynamicBehaviorFixture(CounterfactualFixture):
    """Counterfactual execution with independently scripted changing actors."""

    def actors_at(self, now):
        actors = super().actors_at(now)
        case = self.spec
        distance, speed = changing_motion(
            now,
            case.traffic_initial_speed,
            case.traffic_target_speed,
            case.traffic_change_time,
            case.traffic_acceleration,
        )
        traffic = self.traffic[0]
        traffic.x, traffic.velocity = case.traffic_start - distance, speed
        actors = [a for a in actors if a is not traffic]
        if -10 < traffic.x < 250:
            actors.append(traffic)
        if case.pedestrian_start >= 0 and now >= case.pedestrian_start:
            self.pedestrian.x = case.pedestrian_x
            self.pedestrian.y = 6.3 - case.pedestrian_speed * (now - case.pedestrian_start)
            self.pedestrian.velocity = case.pedestrian_speed
            if self.pedestrian.y > -3:
                actors.append(self.pedestrian)
        return actors

    def tick(self, *, perceive=True):
        row = super().tick(perceive=perceive)
        row["actors"] = [
            dict(id=a.agent_id, x=a.x, y=a.y, speed=a.velocity, kind=a.agent_type.name)
            for a in self.ex.pm.agent_vehicles
        ]
        row["yield_required"] = self.context(self.ex).yield_required
        return row

    def finish(self):
        result = super().finish()
        result["dynamic_checks"] = dict(
            speed_change_observed=any(
                abs(a["speed"] - self.spec.traffic_initial_speed) > 0.1
                for r in self.records
                for a in r.get("actors", [])
                if a["id"] == 100
            )
            if self.spec.traffic_target_speed != self.spec.traffic_initial_speed
            else True,
            pedestrian_observed=any(a["id"] == 2 for r in self.records for a in r.get("actors", []))
            if self.spec.pedestrian_start >= 0
            else True,
            pedestrian_yield_observed=any(r.get("yield_required", False) for r in self.records)
            if self.spec.pedestrian_start >= 0
            else True,
        )
        result["safe_completion"] &= all(result["dynamic_checks"].values())
        return result
