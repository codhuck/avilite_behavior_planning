"""Offline counterfactual credit and a small learned decision-risk estimator."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CreditAudit:
    last_recoverable_decision: int | None
    alternatives: tuple


def find_last_recoverable(chosen, alternatives, replay, *, original_failed):
    """Replay each permitted alternative with its original preceding prefix.

    replay(prefix, alternative, index) must restore the simulator and complete the
    remaining contract. This is an offline labelling API, not online privileged
    feedback. The result is relative to the supplied finite alternative set.
    """
    if len(chosen) != len(alternatives):
        raise ValueError("Each decision needs its permitted alternatives")
    if original_failed is not True:
        raise ValueError("Credit analysis requires an observed failed mission")
    records = []
    last = None
    for index in reversed(range(len(chosen))):
        for alternative in alternatives[index]:
            result = replay(tuple(chosen[:index]), alternative, index)
            records.append(dict(index=index, alternative=alternative, result=result))
            if result["success"] and alternative != chosen[index] and last is None:
                last = index
    return CreditAudit(last, tuple(records))


def decision_features(layout, drop, park, remaining):
    if not np.isfinite(remaining) or remaining <= 0:
        raise ValueError("Decision features require positive remaining time")
    dx = (layout.approaches[park][0] - layout.sites[drop][0]) * layout.stretch
    dy = abs(layout.approaches[park][1] - layout.sites[drop][1]) * layout.lateral
    return (dx / 30, dy / 10, remaining / 100)


class DecisionRiskModel:
    """Logistic model trained on replay-labelled early decisions, not cause IDs."""

    def __init__(self, coefficients, mean, scale, metadata):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.mean, self.scale = np.asarray(mean, dtype=float), np.asarray(scale, dtype=float)
        self.metadata = metadata
        if (
            self.coefficients.shape != (4,)
            or self.mean.shape != (3,)
            or self.scale.shape != (3,)
            or not np.isfinite(np.r_[self.coefficients, self.mean, self.scale]).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Invalid decision-risk model")

    @classmethod
    def fit(cls, rows):
        if not rows or {r["loses_reachability"] for r in rows} != {False, True}:
            raise ValueError("Need physically verified rescuable and noncritical decisions")
        x = np.array([r["features"] for r in rows], dtype=float)
        y = np.array([r["loses_reachability"] for r in rows], dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Invalid replay features")
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.1)
        design = np.c_[np.ones(len(x)), (x - mean) / scale]
        w = np.zeros(4)
        for _ in range(2000):
            probability = 1 / (1 + np.exp(-np.clip(design @ w, -30, 30)))
            gradient = design.T @ (probability - y) / len(y) + 0.02 * np.r_[0, w[1:]]
            w -= 0.1 * gradient
        return cls(
            w,
            mean,
            scale,
            dict(
                training_maps=sorted({r["map"] for r in rows}),
                examples=len(rows),
                source="physical_prefix_replays",
            ),
        )

    def predict(self, features):
        features = np.asarray(features, dtype=float)
        if features.shape != (3,) or not np.isfinite(features).all():
            raise ValueError("Invalid decision features")
        score = np.r_[1, (features - self.mean) / self.scale] @ self.coefficients
        return float(1 / (1 + np.exp(-np.clip(score, -30, 30))))

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                dict(
                    version=1,
                    coefficients=self.coefficients.tolist(),
                    mean=self.mean.tolist(),
                    scale=self.scale.tolist(),
                    metadata=self.metadata,
                ),
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.pop("version", None) != 1:
            raise ValueError("Unsupported decision model version")
        return cls(**data)
