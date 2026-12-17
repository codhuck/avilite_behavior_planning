"""Small conditional D3PM with uniform categorical corruption and NumPy inference.

The network predicts clean actions; sampling uses the exact mixture of categorical
reverse posteriors, not repeated classifier calls relabeled as diffusion.
Training lives in the optional PyTorch tool. Loading a checkpoint never unpickles.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

FEATURES = (
    "distance",
    "velocity",
    "deadline",
    "maneuver_estimate",
    "runtime",
    "full_search",
    "speed",
    "wait",
    "goal_forward",
    "goal_lateral",
    "goal_sin",
    "goal_cos",
    "bay_width",
    "bay_length",
    "bay_occupied",
    "obstacle_distance",
    "vehicle_length",
    "vehicle_width",
    "reverse",
    "parallel",
    "arrival",
    "estimated_finish",
)
SCHEMA = 1


def schedule(steps):
    if not isinstance(steps, int) or not 2 <= steps <= 64:
        raise ValueError("Diffusion steps must be in [2, 64]")
    cumulative = np.cos(np.linspace(0, math.pi / 2, steps + 1)) ** 2
    cumulative[-1] = 0.0
    beta = 1 - cumulative[1:] / cumulative[:-1]
    return cumulative, beta


def probabilities(logits, mask):
    logits = np.asarray(logits, dtype=np.float64)
    mask = np.broadcast_to(mask, logits.shape)
    if not mask.any(axis=-1).all() or not np.isfinite(logits[mask]).all():
        raise ValueError("Invalid masked logits")
    values = np.where(mask, logits, -np.inf)
    values = np.exp(values - values.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def reverse_posterior(clean, noisy, mask, cumulative_previous, cumulative_now, beta):
    """Sum_i p_theta(x0=i|xt,c) q(x[t-1]|xt,x0=i), exactly for uniform Q."""
    clean = np.asarray(clean, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if clean.ndim != 2 or mask.shape != clean.shape:
        raise ValueError("Expected batched action distributions")
    noisy = np.asarray(noisy, dtype=np.int64)
    if (
        noisy.shape != (len(clean),)
        or np.any(noisy < 0)
        or np.any(noisy >= clean.shape[1])
        or not mask[np.arange(len(clean)), noisy].all()
    ):
        raise ValueError("Invalid noisy token")
    if (
        not 0 <= cumulative_now <= cumulative_previous <= 1
        or not 0 < beta <= 1
        or not math.isclose(cumulative_now, cumulative_previous * (1 - beta), abs_tol=1e-8)
        or not mask.any(axis=1).all()
        or not np.isfinite(clean).all()
        or np.any(clean < 0)
        or np.any(clean[~mask] != 0)
        or not np.allclose(clean.sum(axis=1), 1)
    ):
        raise ValueError("Invalid diffusion probabilities")
    uniform = mask / mask.sum(axis=1, keepdims=True)
    token = np.zeros_like(clean)
    token[np.arange(len(clean)), noisy] = 1
    denominator = cumulative_now * token + (1 - cumulative_now) * uniform
    weights = np.divide(clean, denominator, out=np.zeros_like(clean), where=mask)
    previous = cumulative_previous * weights + (1 - cumulative_previous) * uniform * weights.sum(
        axis=1, keepdims=True
    )
    result = ((1 - beta) * token + beta * uniform) * previous
    return result / result.sum(axis=1, keepdims=True)


def sample_categorical(prob, rng):
    values = (np.cumsum(prob, axis=1) < rng.random((len(prob), 1))).sum(axis=1)
    return np.minimum(values, prob.shape[1] - 1)


def time_features(t):
    t = np.asarray(t, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([t, t * t, np.sin(math.pi * t), np.cos(math.pi * t)], axis=1)


class CategoricalDenoiser:
    """Permutation-equivariant action scoring with pooled scene context."""

    feature_names = FEATURES

    def __init__(self, weights, metadata):
        self.metadata = dict(metadata)
        if (
            metadata.get("schema") != SCHEMA
            or tuple(metadata.get("features", ())) != self.feature_names
            or metadata.get("kind") not in {"d3pm", "classifier"}
        ):
            raise ValueError("Incompatible behavior model schema")
        self.estimator = metadata.get("selection_estimator", "sample_frequency")
        if self.estimator not in {"sample_frequency", "posterior_mean"}:
            raise ValueError("Unknown diffusion selection estimator")
        self.steps = int(metadata["steps"])
        self.cumulative, self.beta = schedule(self.steps)
        width = int(metadata["width"])
        if not 8 <= width <= 128:
            raise ValueError("Unsupported network width")
        shapes = {
            "encoder_weight": (len(self.feature_names), width),
            "encoder_bias": (width,),
            "hidden_weight": (width * 3 + 4, width),
            "hidden_bias": (width,),
            "output_weight": (width, 1),
            "output_bias": (1,),
        }
        if set(weights) != set(shapes):
            raise ValueError("Wrong network tensors")
        self.weights = {}
        for name, shape in shapes.items():
            array = np.asarray(weights[name], dtype=np.float32)
            if array.shape != shape or not np.isfinite(array).all() or np.max(abs(array)) > 100:
                raise ValueError("Invalid network tensor: " + name)
            array = array.copy()
            array.flags.writeable = False
            self.weights[name] = array
        self.digest = None

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 2_000_000:
            raise ValueError("Behavior checkpoint exceeds size limit")
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            model = cls({k: archive[k] for k in archive.files if k != "metadata"}, metadata)
        model.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return model

    def encode(self, features, mask):
        x = np.asarray(features, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if (
            x.ndim != 3
            or x.shape[-1] != len(self.feature_names)
            or mask.shape != x.shape[:2]
            or x.shape[1] > 96
            or x.shape[0] > 256
            or not np.isfinite(x).all()
            or not mask.any(axis=1).all()
        ):
            raise ValueError("Invalid behavior inputs")
        w = self.weights
        h = np.tanh(x @ w["encoder_weight"] + w["encoder_bias"])
        pooled = (h * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return h, pooled.astype(np.float32)

    def logits_encoded(self, encoded, mask, noisy, t):
        h, pooled = encoded
        batch, actions, _ = h.shape
        selected = h[np.arange(batch), noisy]
        context = np.concatenate([pooled, selected, time_features(t)], axis=1)
        z = np.concatenate(
            [h, np.broadcast_to(context[:, None, :], (batch, actions, context.shape[1]))], axis=-1
        )
        w = self.weights
        hidden = np.tanh(z @ w["hidden_weight"] + w["hidden_bias"])
        return (hidden @ w["output_weight"] + w["output_bias"])[..., 0]

    def generate(
        self,
        features,
        mask,
        *,
        rng,
        draws=16,
        check_budget=None,
        transitions=None,
        log_guidance=None,
    ):
        if not 1 <= draws <= 256:
            raise ValueError("Invalid proposal count")
        transitions = self.steps if transitions is None else transitions
        if not isinstance(transitions, int) or not 1 <= transitions <= self.steps:
            raise ValueError("Invalid reverse transition count")
        guidance = np.zeros(len(mask)) if log_guidance is None else np.asarray(log_guidance)
        if guidance.shape != (len(mask),) or not np.isfinite(guidance).all():
            raise ValueError("Invalid clean-action guidance")
        encoded_one = self.encode(np.asarray(features)[None, ...], np.asarray(mask)[None, ...])
        if self.metadata["kind"] == "classifier":
            # Identical repeated rows do not make a stronger direct baseline.
            clean = probabilities(
                self._classifier_logits(encoded_one) + guidance, np.asarray(mask)[None, :]
            )
            return clean[0], {"denoising_steps": 0, "chains": []}
        m = np.broadcast_to(mask, (draws, len(mask)))
        encoded = tuple(np.broadcast_to(value, (draws, *value.shape[1:])) for value in encoded_one)
        uniform = m / m.sum(axis=1, keepdims=True)
        noisy = sample_categorical(uniform, rng)
        history = [noisy.copy()]
        indices = np.linspace(self.steps, 0, transitions + 1, dtype=int)
        for t, previous in zip(indices[:-1], indices[1:]):
            if check_budget is not None:
                check_budget()
            clean = probabilities(
                self.logits_encoded(encoded, m, noisy, np.full(draws, t / self.steps)) + guidance, m
            )
            reverse = reverse_posterior(
                clean,
                noisy,
                m,
                self.cumulative[previous],
                self.cumulative[t],
                1 - self.cumulative[t] / self.cumulative[previous],
            )
            noisy = sample_categorical(reverse, rng)
            history.append(noisy.copy())
        # Integrating out only the final categorical draw is a conditional
        # expectation of the same reverse-chain estimator, not a heuristic score.
        frequencies = np.bincount(noisy, minlength=len(mask)).astype(float) / draws
        votes = reverse.mean(axis=0) if self.estimator == "posterior_mean" else frequencies
        return votes, {
            "selection_estimator": self.estimator,
            "sample_frequencies": frequencies.tolist(),
            "final_posterior_mean": reverse.mean(axis=0).tolist(),
            "denoising_steps": transitions,
            "chains": np.stack(history, axis=1).tolist(),
            "diffusion_times": indices.tolist(),
        }

    def _classifier_logits(self, encoded):
        h, pooled = encoded
        batch, actions, width = h.shape
        context = np.concatenate([pooled, np.zeros((batch, width + 4), dtype=np.float32)], axis=1)
        z = np.concatenate(
            [h, np.broadcast_to(context[:, None, :], (batch, actions, context.shape[1]))], axis=-1
        )
        w = self.weights
        return (
            np.tanh(z @ w["hidden_weight"] + w["hidden_bias"]) @ w["output_weight"]
            + w["output_bias"]
        )[..., 0]
