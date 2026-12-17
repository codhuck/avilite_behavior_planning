"""Adversarial straight-road trials, explicitly outside the installed speed envelope.

Environment policies belong here, not in planner observations. Speeds are road
speeds, but this synthetic course does not establish road-driving competence.
"""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import box

from ..planning.moving_handover import ActorTrack, HandoverLimits

CASES = ("clear", "dense_flow", "lead_brakes", "cut_in", "pedestrian_group", "stale_sensor")


@dataclass(frozen=True)
class StressCourse:
    speed: float

    def __post_init__(self):
        if not 13 <= self.speed <= 34:
            raise ValueError("Stress speed must be 13–34 m/s")

    @property
    def finish(self):
        return self.speed * 11

    @property
    def commit(self):
        return self.speed * 8.5

    @property
    def horizon(self):
        return 26.0

    @property
    def drivable(self):
        return box(-20, -2, self.finish + self.speed**2 / 8 + 50, 12)

    @property
    def limits(self):
        # Explicit test override only. Keep all continuity/dynamics thresholds.
        return HandoverLimits(maximum_speed=36)

    def poses(self, case, stamp, seed):
        """Return environment targets; physical CARLA vehicles track these targets."""
        if case not in CASES:
            raise ValueError(case)
        v = self.speed
        jitter = float(np.random.default_rng(seed).uniform(-2, 2))
        if case == "clear":
            return []
        result = []
        # Ten surrounding cars: nearby-lane traffic, a faster rear car and platoons.
        for i in range(5):
            result.append(
                dict(
                    id=f"outer_{i}",
                    kind="vehicle",
                    x=18 + i * 90 + v * 0.85 * stamp,
                    y=7.0,
                    vx=v * 0.85,
                    vy=0.0,
                )
            )
        for i in range(3):
            result.append(
                dict(
                    id=f"far_{i}",
                    kind="vehicle",
                    x=30 + i * 50 + v * 0.7 * stamp,
                    y=10.5,
                    vx=v * 0.7,
                    vy=0.0,
                )
            )
        result.append(
            dict(id="rear", kind="vehicle", x=-65 + v * 1.05 * stamp, y=3.5, vx=v * 1.05, vy=0.0)
        )
        lead_v = v * 0.65
        lead_x = v * 3.5 + jitter + lead_v * stamp
        if case == "lead_brakes":
            elapsed = min(max(stamp - 2, 0), lead_v / 7)
            lead_x -= 3.5 * elapsed**2 + lead_v * max(0, stamp - 2 - lead_v / 7)
            lead_v = max(0, lead_v - 7 * max(0, stamp - 2))
        result.append(dict(id="lead", kind="vehicle", x=lead_x, y=0.0, vx=lead_v, vy=0.0))
        if case == "cut_in":
            # Modify one existing car; no teleport or appearance of a new body.
            car = result[0]
            u = float(np.clip((stamp - 2) / 2, 0, 1))
            car.update(
                x=v * 2.7 + jitter + v * 0.45 * stamp,
                y=7 - 3.5 * (3 * u * u - 2 * u * u * u),
                vx=v * 0.45,
                vy=-3.5 * (6 * u - 6 * u * u) / 2,
            )
        if case == "pedestrian_group":
            for i in range(4):
                start = 2 + i * 0.4
                result.append(
                    dict(
                        id=f"walker_{i}",
                        kind="walker",
                        x=v * 5 + i * 1.3 + jitter,
                        y=11.5 - 1.7 * max(0, stamp - start),
                        vx=0.0,
                        vy=-1.7 if stamp >= start else 0.0,
                    )
                )
        return result

    def observations(self, case, stamp, speed, seed):
        tracks = []
        for p in self.poses(case, stamp, seed):
            length, width = (4.5, 1.8) if p["kind"] == "vehicle" else (0.6, 0.6)
            tracks.append(
                ActorTrack(
                    p["id"],
                    box(
                        p["x"] - length / 2,
                        p["y"] - width / 2,
                        p["x"] + length / 2,
                        p["y"] + width / 2,
                    ),
                    p["vx"],
                    p["vy"],
                )
            )
        return tuple(tracks)
