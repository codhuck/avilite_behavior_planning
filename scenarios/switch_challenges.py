"""Holdout scripts for requests made while approaching a crossing or a stopped bus."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .behavior_dynamics import changing_motion
from .motion_choices import cases
from .motion_yield import Crossing, CrossingFixture

LENGTHS = {"Town06": 80, "Town10HD": 30}


@dataclass(frozen=True)
class WalkerScript(Crossing):
    target: float
    change: float
    acceleration: float

    @property
    def name(self):
        return f"{super().name}-v{self.target:g}"

    def __post_init__(self):
        if not all(
            isfinite(v)
            for v in (
                self.x,
                self.y,
                self.walk,
                self.ack,
                self.target,
                self.change,
                self.acceleration,
            )
        ) or not (
            0 < self.walk <= self.target <= 4
            and self.change > 1.5
            and 0 < self.acceleration <= 3
            and 0 <= self.ack <= 3
        ):
            raise ValueError("Invalid pedestrian schedule")


class WalkerFixture(CrossingFixture):
    def actors_at(self, now):
        if now < 1.45 - 1e-8:
            return []
        s = self.spec
        distance, speed = changing_motion(now, s.walk, s.target, s.change, s.acceleration)
        y = s.y - distance
        if y < -3:
            return []
        return [replace(self.pedestrian, x=s.x, y=y, velocity=speed)]


def walkers():
    """Each hidden acceleration has a matched constant-speed alternative."""
    for i, town in enumerate(LENGTHS):
        for j, (x, y, speed, change, target) in enumerate(
            (
                (8.7, 9.1, 0.55, 2.45, 3.35),
                (10.0, 9.7, 0.6, 2.35, 3.65),
                (11.8, 9.0, 0.5, 2.05, 3.8),
            )
        ):
            seed = 93100 + 10 * i + j
            offset = float(np.random.default_rng(seed).uniform(-0.18, 0.18))
            for v in (speed, target):
                for ack in (0.0, 3.0):
                    yield WalkerScript(town, seed, x + offset, y, speed, ack, v, change, 2.5)


def buses():
    """Keep the route and object scripts fixed across the four service conditions."""
    base = next(cases())
    for j, (departure, start, initial, target, change) in enumerate(
        (
            (12.8, 223, 2.4, 2.4, 8.0),
            (37.5, 223, 2.4, 2.4, 8.0),
            (15.5, 196, 2.0, 4.8, 11.5),
            (39.0, 204, 3.8, 1.4, 8.5),
        )
    ):
        seed = 93200 + j
        for prep in (0.0, 6.0):
            for ack in (0.0, 1.6):
                yield replace(
                    base,
                    name=f"Town06-bus-{seed}-p{prep:g}-a{ack:g}",
                    seed=seed,
                    bus_departure=departure,
                    traffic_start=start,
                    traffic_initial_speed=initial,
                    traffic_target_speed=target,
                    traffic_change_time=change,
                    preparation_delay=prep,
                    ack=ack,
                    mission_deadline=45.0,
                    horizon=52.0,
                )
