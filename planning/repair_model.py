"""Small masked sequence D3PM and matched autoregressive repair proposals.

NPZ inference is independent of PyTorch. Neither network bypasses physical
validation. The model is specific to the finite surveyed maneuver vocabulary.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .discrete_diffusion import probabilities, reverse_posterior, sample_categorical, schedule


class RepairModel:
    def __init__(self, weights, metadata):
        if metadata.get("schema") != 1 or metadata.get("kind") not in {"diffusion", "ar"}:
            raise ValueError("Unsupported repair model")
        self.metadata, self.kind = dict(metadata), metadata["kind"]
        self.steps = int(metadata["steps"])
        self.alpha, self.beta = schedule(self.steps)
        f, w = int(metadata["features"]), int(metadata["width"])
        if f != 43 or not 8 <= w <= 128:
            raise ValueError("Incompatible feature schema")
        shapes = dict(
            center=(f,),
            scale=(f,),
            encoder_weight=(f, w),
            encoder_bias=(w,),
            decoder_weight=(w + 32, w),
            decoder_bias=(w,),
            output_weight=(w, 12),
            output_bias=(12,),
            scope_weight=(w, 3),
            scope_bias=(3,),
        )
        if set(weights) != set(shapes):
            raise ValueError("Unexpected model tensors")
        self.weights = {}
        for key, shape in shapes.items():
            a = np.array(weights[key], dtype=np.float32, copy=True)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid tensor " + key)
            a.flags.writeable = False
            self.weights[key] = a
        if np.any(self.weights["scale"] <= 0):
            raise ValueError("Invalid feature normalization")
        self.digest = None

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError("Oversized repair checkpoint")
        with np.load(path, allow_pickle=False) as data:
            result = cls(
                {k: data[k] for k in data.files if k != "metadata"},
                json.loads(str(data["metadata"].item())),
            )
        result.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    def encode(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 43 or not np.isfinite(x).all():
            raise ValueError("Invalid repair features")
        w = self.weights
        return np.tanh(((x - w["center"]) / w["scale"]) @ w["encoder_weight"] + w["encoder_bias"])

    def scopes(self, features):
        w = self.weights
        return self.encode(np.asarray(features)[None]) @ w["scope_weight"] + w["scope_bias"]

    def logits(self, encoded, noisy, old, mask, time):
        def hot(a):
            h = np.eye(3, dtype=np.float32)[np.maximum(a, 0)]
            h[a < 0] = 0
            return h.reshape(len(a), -1)

        tt = np.asarray(time, dtype=np.float32).reshape(-1, 1)
        timing = np.concatenate((tt, tt**2, np.sin(np.pi * tt), np.cos(np.pi * tt)), axis=1)
        x = np.concatenate((encoded, hot(noisy), hot(old), mask.astype(np.float32), timing), 1)
        w = self.weights
        h = np.tanh(x @ w["decoder_weight"] + w["decoder_bias"])
        return (h @ w["output_weight"] + w["output_bias"]).reshape(-1, 4, 3)

    def sample(self, features, old, mask, *, count=24, seed=0, steps=None, cancelled=lambda: False):
        if not 1 <= count <= 128:
            raise ValueError("Invalid proposal count")
        old = np.broadcast_to(np.asarray(old, dtype=int), (count, 4))
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), (count, 4))
        if np.any((old < 0) | (old > 2)):
            raise ValueError("Invalid original tokens")
        h = self.encode(np.broadcast_to(features, (count, 43)))
        rng = np.random.default_rng(seed)
        noisy = np.where(mask, rng.integers(0, 3, (count, 4)), old)
        if self.kind == "ar":
            noisy = np.where(mask, -1, old)
            for position in range(4):
                if cancelled():
                    raise TimeoutError("Repair generation expired")
                logits = self.logits(h, noisy, old, mask, np.full(count, position / 4))
                token = sample_categorical(
                    probabilities(logits[:, position], np.ones((count, 3), bool)), rng
                )
                noisy[:, position] = np.where(mask[:, position], token, old[:, position])
        else:
            steps = self.steps if steps is None else steps
            if not 1 <= steps <= self.steps:
                raise ValueError("Invalid reverse schedule")
            indices = np.rint(np.linspace(self.steps, 0, steps + 1)).astype(int)
            for t, previous in zip(indices, indices[1:]):
                if cancelled():
                    raise TimeoutError("Repair generation expired")
                logits = self.logits(h, noisy, old, mask, np.full(count, t / self.steps))
                valid = np.ones((count * 4, 3), dtype=bool)
                clean = probabilities(logits.reshape(-1, 3), valid)
                beta = 1 - self.alpha[t] / self.alpha[previous]
                posterior = reverse_posterior(
                    clean, noisy.reshape(-1), valid, self.alpha[previous], self.alpha[t], beta
                )
                sampled = sample_categorical(posterior, rng).reshape(count, 4)
                noisy = np.where(mask, sampled, old)
        return [tuple(int(v) for v in row) for row in noisy]
