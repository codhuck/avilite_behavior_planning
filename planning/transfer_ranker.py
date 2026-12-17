"""Experimental ranking of two mission requests at a stationary checkpoint.

This module has no simulator dependencies. A request must still be admitted
by the live skill and may wait, be interrupted, or fail to start.
"""

from __future__ import annotations

import math

import numpy as np

SCENE = ("exit", "width", "bend", "age", "visible", "x", "y", "speed", "ego_speed", "remaining")
STATUS = ("ready", "active_wait", "active_age")
REQUESTS = ("wait", "prepare")


def _vector(observation, scene_only):
    keys = SCENE if scene_only else SCENE + STATUS
    values = [float(observation[k]) for k in keys]
    if not all(map(math.isfinite, values)) or observation["remaining"] <= 0:
        raise ValueError("Invalid decision observation")
    # Current headway, not the actual time of the next gap.
    headway = (
        max(0.0, -observation["x"]) / max(0.5, observation["speed"]) if observation["exit"] else 0.0
    )
    values.append(headway)
    if not scene_only:
        values.append(observation["ready"] * observation["exit"])
    return values


def utility(result):
    if result["collision"] or result["outside"]:
        return -1.0
    if not result["on_time"]:
        return 0.0
    return 1.0 + 0.25 * (1.0 - result["elapsed"] / result["features"]["remaining"])


def _fit_head(x, y, penalty, binary=False):
    """Regularized logistic or least squares fit with an unpenalized intercept."""
    if not len(x):
        return None
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 0.0
    if not binary:
        return np.linalg.solve(x.T @ x + reg, x.T @ y).tolist()
    w = np.zeros(x.shape[1])
    if np.all(y == y[0]):
        # Finite even for a training fold without a single observed failure.
        w[0] = math.log((sum(y) + 0.5) / (len(y) - sum(y) + 0.5))
        return w.tolist()
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ ((p * (1 - p))[:, None] * x) + reg
        step = np.linalg.solve(h, x.T @ (p - y) + reg @ w)
        w -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return w.tolist()


def fit(rows, mode, penalty):
    """Fit action-specific heads on one observation per checkpoint."""
    if mode not in ("scene", "direct", "transition") or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Unsupported model configuration")
    if not rows or any(not row["valid"] for row in rows):
        raise ValueError("Expected verified pairs")
    x = np.array([_vector(r["outcomes"][0]["features"], mode == "scene") for r in rows])
    mu, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1
    x = np.c_[np.ones(len(x)), (x - mu) / scale]
    heads = {}
    for i, action in enumerate(REQUESTS):
        data = [r["outcomes"][i] for r in rows]
        if any(
            o["intent"] != action or o["features"] != r["outcomes"][0]["features"]
            for o, r in zip(data, rows)
        ):
            raise ValueError("Unmatched alternatives")
        start = np.array([o["start_delay"] is not None for o in data])
        success = np.array([o["on_time"] for o in data])
        danger = np.array([o["collision"] or o["outside"] for o in data])
        duration = np.array([o["elapsed"] for o in data])
        delay = np.array([o["start_delay"] or 0.0 for o in data])
        if not start.any() or not success.any() or (success & ~start).any():
            raise ValueError("No support for conditional estimates")
        if mode == "direct":
            heads[action] = dict(
                value=_fit_head(x, np.array([utility(o) for o in data]), penalty),
                success=_fit_head(x, success, penalty, True),
            )
        else:
            # No start contributes to the first head, never a fake zero delay.
            heads[action] = dict(
                start=_fit_head(x, start, penalty, True),
                delay=_fit_head(x[start], delay[start], penalty),
                finish=_fit_head(x[start], success[start], penalty, True),
                travel=_fit_head(x[success], (duration - delay)[success], penalty),
                adverse=_fit_head(x, danger, penalty, True),
            )
    return dict(mode=mode, penalty=penalty, mean=mu.tolist(), scale=scale.tolist(), heads=heads)


def predict(model, observation):
    """Return both estimates. No scenario identifiers or future events are read."""
    raw = np.array(_vector(observation, model["mode"] == "scene"))
    x = np.r_[1.0, (raw - model["mean"]) / model["scale"]]
    result = {}
    for action, head in model["heads"].items():

        def probability(key):
            return 1 / (1 + math.exp(-float(np.clip(x @ head[key], -30, 30))))

        if model["mode"] == "direct":
            result[action] = dict(score=float(x @ head["value"]), success=probability("success"))
        else:
            p = probability("start")
            delay = max(0.0, float(x @ head["delay"]))
            travel = max(0.0, float(x @ head["travel"]))
            success = p * probability("finish")
            risk = probability("adverse")
            score = (
                success * (1 + 0.25 * max(0.0, 1 - (delay + travel) / observation["remaining"]))
                - risk
            )
            result[action] = dict(
                score=score, success=success, start=p, delay=delay, travel=travel, adverse=risk
            )
    return result


def choose(predictions):
    """Prefer the waiting request on an exact tie."""
    return max(REQUESTS, key=lambda k: predictions[k]["score"])
