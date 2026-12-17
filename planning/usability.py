"""A measured full-mission completion predictor; never an execution guard."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .discrete_diffusion import FEATURES


class UsabilityModel:
    def __init__(self, weights, metadata):
        if (
            metadata.get("schema") not in {1, 2}
            or tuple(metadata.get("features", ())) != FEATURES
            or metadata.get("label") != "forced_action_mission_complete"
        ):
            raise ValueError("Incompatible usability checkpoint")
        bounds = metadata.get("deadline_bounds", [])
        if len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 < bounds[0] <= bounds[1]:
            raise ValueError("Invalid completion deadline support")
        width = metadata.get("width")
        if not isinstance(width, int) or not 4 <= width <= 64:
            raise ValueError("Invalid usability width")
        self.temperature = float(metadata.get("temperature", 1))
        if not np.isfinite(self.temperature) or not 0.1 <= self.temperature <= 10:
            raise ValueError("Invalid probability calibration")
        shapes = dict(
            hidden_weight=(len(FEATURES), width),
            hidden_bias=(width,),
            output_weight=(width, 1),
            output_bias=(1,),
        )
        self.members = 1
        self.center = np.zeros(len(FEATURES), dtype=np.float32)
        self.scale = np.ones(len(FEATURES), dtype=np.float32)
        if metadata["schema"] == 2:
            seeds = metadata.get("ensemble_seeds", [])
            if not 2 <= len(seeds) <= 8 or len(set(seeds)) != len(seeds):
                raise ValueError("Invalid completion ensemble")
            self.members = len(seeds)
            shapes = {k: (self.members, *shape) for k, shape in shapes.items()}
            self.center = np.asarray(metadata.get("feature_center"), dtype=np.float32)
            self.scale = np.asarray(metadata.get("feature_scale"), dtype=np.float32)
            if (
                self.center.shape != (len(FEATURES),)
                or self.scale.shape != (len(FEATURES),)
                or not np.isfinite(self.center).all()
                or not np.isfinite(self.scale).all()
                or np.any(self.scale < 0.05)
            ):
                raise ValueError("Invalid training-only normalization")
        if set(weights) != set(shapes):
            raise ValueError("Invalid usability tensors")
        self.weights = {}
        for name, shape in shapes.items():
            v = np.asarray(weights[name], dtype=np.float32)
            if v.shape != shape or not np.isfinite(v).all() or np.max(abs(v)) > 100:
                raise ValueError("Invalid usability tensor: " + name)
            v = v.copy()
            v.flags.writeable = False
            self.weights[name] = v
        self.metadata = metadata
        self.digest = None

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 1_000_000:
            raise ValueError("Usability checkpoint too large")
        with np.load(path, allow_pickle=False) as z:
            m = cls(
                {k: z[k] for k in z.files if k != "metadata"}, json.loads(str(z["metadata"].item()))
            )
        m.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return m

    def predict_members(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
            raise ValueError("Invalid usability input")
        w = self.weights
        x = (x - self.center) / self.scale
        if self.members == 1:
            h = np.tanh(x @ w["hidden_weight"] + w["hidden_bias"])
            logits = ((h @ w["output_weight"] + w["output_bias"])[..., 0])[None, :]
        else:
            h = np.tanh(
                np.einsum("nf,sfh->snh", x, w["hidden_weight"]) + w["hidden_bias"][:, None, :]
            )
            logits = (
                np.einsum("snh,sho->sno", h, w["output_weight"]) + w["output_bias"][:, None, :]
            )[..., 0]
        logits = logits / self.temperature
        return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))

    def predict(self, x):
        return self.predict_members(x).mean(axis=0)


def completion_features(x, overhead):
    """Charge generator delay once; recompute max(arrival, readiness) for movement.

    This predicts nominal timing only. It does not advance physical state or
    model a frozen simulator as an actual hardware-in-the-loop experiment.
    """
    if not np.isfinite(overhead) or overhead < 0:
        raise ValueError("Invalid generator overhead")
    result = np.array(x, dtype=np.float32, copy=True)
    ready = result[:, 4] * 10 + overhead
    arrival = result[:, 20] * 60
    result[:, 4] = ready / 10
    finish = np.where(result[:, 7] > 0.5, arrival + ready, np.maximum(arrival, ready))
    result[:, 21] = (finish + result[:, 3] * 60) / 120
    return result
