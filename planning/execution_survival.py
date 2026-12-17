"""Landmark remaining-time forecasts with right-censored lognormal likelihoods.

Forecasts are conditional estimates, not motion safety certificates. The runtime
uses observed prefixes only; fitting is provided by the separate training tool.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

FEATURES = (
    "initial_distance_log",
    "goal_forward",
    "goal_lateral",
    "full_search",
    "elapsed",
    "remaining_distance_log",
    "distance_progress",
    "recent_speed",
    "speed",
    "heading_error",
)


def landmark_features(entry, goal, effort, pose, elapsed, recent_speed, speed):
    values = [*entry, *goal, *pose, elapsed, recent_speed, speed]
    if not np.isfinite(values).all() or min(elapsed, recent_speed, speed) < 0:
        raise ValueError("Finite nonnegative execution observations required")
    if effort not in {"coarse", "full"}:
        raise ValueError("Unsupported search effort")
    dx, dy = goal[0] - entry[0], goal[1] - entry[1]
    c, s = math.cos(entry[2]), math.sin(entry[2])
    initial = math.hypot(dx, dy)
    if initial < 0.1:
        raise ValueError("Degenerate maneuver")
    distance = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    heading = abs(math.atan2(math.sin(goal[2] - pose[2]), math.cos(goal[2] - pose[2])))
    return np.array(
        [
            math.log1p(initial),
            (c * dx + s * dy) / 20,
            (-s * dx + c * dy) / 20,
            float(effort == "full"),
            elapsed / 100,
            math.log1p(distance),
            (initial - distance) / initial,
            recent_speed,
            speed,
            heading / math.pi,
        ],
        dtype=float,
    )


class ExecutionSurvivalModel:
    """Small landmark AFT model, exported without pickle or training dependencies."""

    def __init__(self, metadata, center, scale, coefficients, sigma):
        if metadata.get("schema") != 1 or tuple(metadata.get("features", ())) != FEATURES:
            raise ValueError("Incompatible execution forecast schema")
        self.center, self.scale = np.asarray(center, float), np.asarray(scale, float)
        self.coefficients = np.asarray(coefficients, float)
        self.sigma = float(sigma)
        if (
            self.center.shape != (len(FEATURES),)
            or self.scale.shape != self.center.shape
            or self.coefficients.shape != (len(FEATURES) + 1,)
            or not np.isfinite(np.r_[self.center, self.scale, self.coefficients, self.sigma]).all()
            or np.any(self.scale < 0.01)
            or not 0.02 <= self.sigma <= 10
        ):
            raise ValueError("Invalid survival parameters")
        self.metadata = dict(metadata)
        self.digest = None

    def parameters(self, features):
        x = np.asarray(features, float)
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Invalid landmark feature matrix")
        z = (x - self.center) / self.scale
        return self.coefficients[0] + z @ self.coefficients[1:]

    def cdf(self, features, horizon):
        mu = self.parameters(features)
        h = np.broadcast_to(np.asarray(horizon, float), mu.shape)
        if not np.isfinite(h).all():
            raise ValueError("Finite prediction horizon required")
        z = (np.log(np.maximum(h, 1e-12)) - mu) / self.sigma
        values = np.fromiter((0.5 * math.erfc(-v / math.sqrt(2)) for v in z), float)
        return np.where(h > 0, values, 0.0)

    def quantile(self, features, probability=0.5):
        from statistics import NormalDist

        if not 0 < probability < 1:
            raise ValueError("Quantile probability must be in (0, 1)")
        log_value = self.parameters(features) + self.sigma * NormalDist().inv_cdf(probability)
        return np.exp(np.clip(log_value, -20, 20))

    def forecast(self, features, horizon):
        x = np.asarray(features).reshape(1, -1)
        return dict(
            median_seconds=float(self.quantile(x)[0]),
            p90_seconds=float(self.quantile(x, 0.9)[0]),
            deadline_probability=float(self.cdf(x, horizon)[0]),
            horizon=float(horizon),
            model_sha256=self.digest,
        )

    def save(self, path):
        data = dict(
            metadata=self.metadata,
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            coefficients=self.coefficients.tolist(),
            sigma=self.sigma,
        )
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 100_000:
            raise ValueError("Survival model exceeds size limit")
        model = cls(**json.loads(path.read_text()))
        model.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return model


class ExecutionClock:
    """Causal time-dilation estimate from the decline of frozen time-to-go.

    The median pairwise slope over a recent window reduces sensitivity to one
    abrupt geometric prediction. This is an explicit heuristic ablation, not a
    learned or distribution-free calibration guarantee. It never controls motion.
    """

    def __init__(self, window=20.0, warmup=10.0, minimum_rate=0.2, maximum_rate=2.0):
        if not np.isfinite([window, warmup, minimum_rate, maximum_rate]).all() or not (
            0 < warmup <= window and 0 < minimum_rate <= 1 <= maximum_rate
        ):
            raise ValueError("Invalid execution clock bounds")
        self.window, self.warmup = window, warmup
        self.minimum_rate, self.maximum_rate = minimum_rate, maximum_rate
        self.history = []

    def update(self, stamp, median):
        if not np.isfinite([stamp, median]).all() or stamp < 0 or median <= 0:
            raise ValueError("Finite observed time and positive time-to-go required")
        if self.history and stamp <= self.history[-1][0]:
            raise ValueError("Execution clock requires increasing observation times")
        self.history.append((stamp, median))
        self.history = [p for p in self.history if p[0] >= stamp - self.window - 1e-8]
        ready = len(self.history) >= 3 and stamp - self.history[0][0] >= self.warmup - 1e-8
        slopes = [
            (a[1] - b[1]) / (b[0] - a[0])
            for i, a in enumerate(self.history)
            for b in self.history[i + 1 :]
            if b[0] - a[0] >= self.warmup / 2 - 1e-8
        ]
        raw = float(np.median(slopes)) if ready and slopes else 1.0
        rate = float(np.clip(raw, self.minimum_rate, self.maximum_rate))
        return dict(rate=rate, raw_rate=raw, ready=ready, clipped=rate != raw)

    def forecast(self, model, features, horizon, stamp):
        baseline = model.forecast(features, horizon)
        clock = self.update(stamp, baseline["median_seconds"])
        rate = clock["rate"]
        adjusted = model.forecast(features, horizon * rate)
        adjusted["median_seconds"] /= rate
        adjusted["p90_seconds"] /= rate
        adjusted["horizon"] = horizon
        return dict(adjusted, execution_clock=clock)
