"""Learn joint continuation outcomes from matched physical replay branches.

No episode cause labels are used. A particle is an observed vector of alternative
mission outcomes at one checkpoint. The topology reference fits independent
resource availability to those same outcomes, using the public incidence graph.
"""

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PLAN_KEYS = tuple(
    f"{d}:{p}:{t}" for t in ("early", "late") for d, p in (("B", "N"), ("B", "F"), ("C", "F"))
)
DROP_KEYS = tuple(f"drop:{d}:{t}" for t in ("early", "late") for d in ("B", "C"))
EVIDENCE_KEYS = PLAN_KEYS + DROP_KEYS + ("gate:early", "gate:late")


@dataclass(frozen=True)
class Continuation:
    key: str
    drop: str
    park: str
    wait: float
    features: tuple


def validate_batches(batches):
    if not batches:
        raise ValueError("At least one physical checkpoint batch is required")
    seen = set()
    for batch in batches:
        identity = batch["checkpoint"]
        if identity in seen:
            raise ValueError("Duplicate training checkpoint")
        seen.add(identity)
        if batch.get("backend") != "avlite_basicsim_physics":
            raise ValueError("Expected physical AVLite rollout evidence")
        rows = batch["branches"]
        if set(rows) != set(PLAN_KEYS):
            raise ValueError("Counterfactual batch is incomplete")
        if any(row["checkpoint"] != identity for row in rows.values()):
            raise ValueError("Branches did not restore the same checkpoint")
        if any(row["collisions"] or row["boundary_violations"] for row in rows.values()):
            raise ValueError("Do not train from a failed physical safety audit")
        if set(batch["outcomes"]) != set(EVIDENCE_KEYS):
            raise ValueError("Missing observable continuation outcomes")
        if any(type(v) is not bool for v in batch["outcomes"].values()):
            raise ValueError("Outcome labels must be booleans")
        for key, row in rows.items():
            features = np.asarray(row["executed_features"], dtype=float)
            if (
                type(row["success"]) is not bool
                or batch["outcomes"][key] != row["success"]
                or features.shape != (4,)
                or not np.isfinite(features).all()
                or np.any(features < 0)
                or not math.isfinite(row["elapsed"])
                or not math.isfinite(row["wait"])
                or row["wait"] < 0
                or row["elapsed"] < row["wait"]
            ):
                raise ValueError("Invalid physical branch label or cost")


class CompletionModel:
    """Empirical joint outcomes and transferable geometric duration estimates."""

    def __init__(
        self, patterns, counts, coefficients, residuals, topology_rates, metadata, joint_weight=1.0
    ):
        self.patterns = np.asarray(patterns, dtype=float)
        self.counts = np.asarray(counts, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.residuals = np.asarray(residuals, dtype=float)
        self.topology_rates = np.asarray(topology_rates, dtype=float)
        self.metadata = metadata
        self.joint_weight = float(joint_weight)
        if not math.isfinite(self.joint_weight) or not 0 <= self.joint_weight <= 1:
            raise ValueError("Invalid joint-model mixture weight")
        if (
            self.patterns.ndim != 2
            or self.counts.ndim != 1
            or self.residuals.ndim != 1
            or self.patterns.shape[1] != len(EVIDENCE_KEYS)
            or len(self.patterns) != len(self.counts)
            or not len(self.counts)
            or not np.isin(self.patterns, (0, 1)).all()
            or not np.isfinite(self.counts).all()
            or np.any(self.counts <= 0)
            or self.coefficients.shape != (4,)
            or not np.isfinite(self.coefficients).all()
            or np.any(self.coefficients < 0)
            or not len(self.residuals)
            or not np.isfinite(self.residuals).all()
            or self.topology_rates.shape != (6,)
            or not np.isfinite(self.topology_rates).all()
            or np.any(self.topology_rates <= 0)
            or np.any(self.topology_rates >= 1)
        ):
            raise ValueError("Malformed completion model")

    @staticmethod
    def topology_patterns():
        # G at early/late times, B, C, N, F. A is the already-failed primary stop.
        resources = np.array(list(itertools.product((0, 1), repeat=6)), dtype=float)
        # A gate may open; it cannot close again in this declared scenario family.
        resources = resources[resources[:, 0] <= resources[:, 1]]
        rows = []
        for row in resources:
            values = {}
            for t, gate in (("early", row[0]), ("late", row[1])):
                b, c, n, f = row[2:]
                values.update(
                    {
                        f"B:N:{t}": gate * b * n,
                        f"B:F:{t}": gate * b * f,
                        f"C:F:{t}": c * f,
                        f"drop:B:{t}": gate * b,
                        f"drop:C:{t}": c,
                        f"gate:{t}": gate,
                    }
                )
            rows.append([values[k] for k in EVIDENCE_KEYS])
        return resources, np.array(rows)

    @classmethod
    def fit(cls, batches, *, calibrate=True):
        validate_batches(batches)
        evidence = np.array(
            [[b["outcomes"][k] for k in EVIDENCE_KEYS] for b in batches], dtype=float
        )
        patterns, counts = np.unique(evidence, axis=0, return_counts=True)
        rows = [r for b in batches for r in b["branches"].values()]
        if sum(r["success"] for r in rows) < 8:
            raise ValueError("Need at least eight completed physical branches for duration fitting")
        x = np.array([r["executed_features"] for r in rows])
        y = np.array([r["elapsed"] - r["wait"] for r in rows])
        # Nonnegative coordinate descent: completion cost cannot fall as route
        # length or the number of required stops increases.
        coeff = np.zeros(4)
        for _ in range(500):
            for j in range(4):
                error = y - x @ coeff + x[:, j] * coeff[j]
                coeff[j] = max(0, float(x[:, j] @ error / (x[:, j] @ x[:, j] + 0.01)))
        residuals = y - x @ coeff
        resources, expected = cls.topology_patterns()
        rates = np.full(6, 0.5)
        # Same training labels as the joint model. Hidden simulator resources
        # are never read: this EM reference assumes independent resource priors.
        likelihood = np.exp(
            np.sum(
                np.where(
                    evidence[:, None, :] == expected[None, :, :], math.log(0.98), math.log(0.02)
                ),
                axis=2,
            )
        )
        for _ in range(100):
            prior = np.prod(np.where(resources, rates, 1 - rates), axis=1)
            posterior = likelihood * prior
            posterior /= posterior.sum(axis=1, keepdims=True)
            rates = np.clip((posterior @ resources).sum(axis=0) + 0.5, 0, len(evidence) + 1) / (
                len(evidence) + 1
            )
        digest = hashlib.sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest()
        model = cls(
            patterns,
            counts,
            coeff,
            residuals,
            rates,
            dict(
                training_checkpoints=len(batches),
                training_maps=sorted({b["map"] for b in batches}),
                training_sha256=digest,
                labels="physical_counterfactual_outcomes_no_cause_labels",
            ),
        )
        if calibrate:
            maps = model.metadata["training_maps"]
            if len(maps) < 2:
                raise ValueError("Map-held-out regularization needs at least two training layouts")
            scores = {w: [] for w in (0.0, 0.25, 0.5, 0.75, 1.0)}
            for held in maps:
                training = [b for b in batches if b["map"] != held]
                validation = [b for b in batches if b["map"] == held]
                fold = cls.fit(training, calibrate=False)
                for batch in validation:
                    values = batch["outcomes"]
                    histories = (
                        {},
                        {"gate:early": values["gate:early"]},
                        {k: values[k] for k in ("gate:early", "drop:B:early", "B:N:early")},
                    )
                    for history in histories:
                        for key in PLAN_KEYS:
                            if key in history:
                                continue
                            joint = fold.predict(key, history, "joint_raw")
                            structural = fold.predict(key, history, "topology")
                            for weight in scores:
                                prediction = weight * joint + (1 - weight) * structural
                                scores[weight].append((prediction - int(values[key])) ** 2)
            means = {weight: float(np.mean(losses)) for weight, losses in scores.items()}
            model.joint_weight = min(means, key=lambda weight: (means[weight], weight))
            model.metadata["regularization"] = dict(
                method="leave_one_training_map_out_brier",
                losses=means,
                selected_weight=model.joint_weight,
            )
        return model

    def predict(self, key, history, method="joint"):
        if method == "joint":
            return self.joint_weight * self._predict(key, history, "joint_raw") + (
                1 - self.joint_weight
            ) * self._predict(key, history, "topology")
        return self._predict(key, history, method)

    def _predict(self, key, history, method):
        if key not in EVIDENCE_KEYS or any(
            k not in EVIDENCE_KEYS or type(v) is not bool for k, v in history.items()
        ):
            raise ValueError("Unknown observable evidence")
        if method in {"joint_raw", "topology"} and key in history:
            # Direct observations must not disappear when a small training set
            # contains no matching particle. Keep the declared observation noise.
            return 0.98 if history[key] else 0.02
        if method == "topology":
            resources, patterns = self.topology_patterns()
            weights = np.prod(
                np.where(resources, self.topology_rates, 1 - self.topology_rates), axis=1
            )
        elif method in {"joint_raw", "independent", "fixed"}:
            patterns, weights = self.patterns, self.counts.copy()
        else:
            raise ValueError("Unknown comparison method")
        if method in {"joint_raw", "topology"}:
            for name, value in history.items():
                weights *= np.where(patterns[:, EVIDENCE_KEYS.index(name)] == value, 0.98, 0.02)
        weights /= weights.sum()
        # Small observation noise avoids declaring impossibility from a finite dataset.
        return float(weights @ (0.02 + 0.96 * patterns[:, EVIDENCE_KEYS.index(key)]))

    def duration(self, candidate):
        values = np.asarray(candidate.features)
        if (
            values.shape != (4,)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or not math.isfinite(candidate.wait)
            or candidate.wait < 0
        ):
            raise ValueError("Invalid grounded continuation cost")
        return float(values @ self.coefficients + candidate.wait)

    def time_probability(self, candidate, remaining):
        if not math.isfinite(remaining) or remaining < 0:
            raise ValueError("Invalid mission time budget")
        return float(np.mean(self.duration(candidate) + self.residuals + 0.5 <= remaining))

    def rank(self, candidates, history, remaining, method="joint"):
        rows = [
            dict(
                candidate=c,
                probability=self.predict(c.key, history, method)
                * self.time_probability(c, remaining),
                estimated_seconds=self.duration(c),
            )
            for c in candidates
        ]
        if method == "fixed":
            return [r for r in rows if self.time_probability(r["candidate"], remaining) > 0]
        return sorted(
            rows, key=lambda r: (-r["probability"], r["estimated_seconds"], r["candidate"].key)
        )

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                dict(
                    version=1,
                    patterns=self.patterns.tolist(),
                    counts=self.counts.tolist(),
                    coefficients=self.coefficients.tolist(),
                    residuals=self.residuals.tolist(),
                    topology_rates=self.topology_rates.tolist(),
                    metadata=self.metadata,
                    joint_weight=self.joint_weight,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.pop("version", None) != 1:
            raise ValueError("Unsupported completion model version")
        return cls(**data)
