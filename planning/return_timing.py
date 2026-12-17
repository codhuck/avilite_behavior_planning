"""Observed return time for the CARLA Audi A2 two-lane experiment."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .recovery_feasibility import CHANGE

FEATURES = (
    "bias",
    "return_speed",
    "slow_return",
    "initial_speed",
    "lead_speed",
    "lead_gap",
    "remaining_distance",
    "start_time",
    "initial_acceleration",
)


def features(scene, plan, forecast):
    """Only measurements at proposal time and the nominal projection."""
    if forecast is None or forecast.reason != "feasible" or forecast.crossing is None:
        return None
    lead = next(t for t in scene.tracks if t.key == forecast.lead)
    crossing = next(t for t in scene.tracks if t.key == forecast.crossing)
    gap = lead.x - scene.x
    v = forecast.return_speed
    return (
        1.0,
        v,
        max(0.0, 5.0 - v),
        scene.v,
        lead.vx,
        gap,
        crossing.x - scene.x,
        forecast.return_start_s,
        plan.acceleration,
    )


@dataclass(frozen=True)
class ReturnTiming:
    eta_s: float
    lower_s: float
    upper_s: float
    deadline_margin_s: float


@dataclass(frozen=True)
class ReturnEstimator:
    weights: tuple[float, ...]
    radius: float

    def __post_init__(self):
        if (
            len(self.weights) != len(FEATURES)
            or not all(map(isfinite, self.weights))
            or not isfinite(self.radius)
            or self.radius < 0
        ):
            raise ValueError("Invalid return calibration")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if tuple(data["features"]) != FEATURES:
            raise ValueError("Incompatible return features")
        return cls(tuple(data["weights"]), data["radius"])

    def estimate(self, scene, plan, forecast):
        x = features(scene, plan, forecast)
        if x is None:
            return None
        # Statistical time of physical lane recovery. Keep nominal geometry
        # and the braking reserve computed on it separate from this clock.
        correction = sum(a * b for a, b in zip(self.weights, x, strict=True))
        eta = max(CHANGE, forecast.return_s + correction)
        return ReturnTiming(
            eta,
            max(CHANGE, eta - self.radius),
            eta + self.radius,
            forecast.deadline_margin_s + forecast.return_s - eta,
        )
