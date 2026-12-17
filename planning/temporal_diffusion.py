"""Usability-guided diffusion with validation-calibrated finite inference budgets.

The budget table is empirical, not a learned optimal metareasoning policy. Its
quality labels are measured forced-action mission outcomes. Actual
sampling and usability prediction overhead are included in the runtime budget.
"""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .diffusion_scheduler import DiffusionComputeScheduler
from .discrete_diffusion import probabilities
from .usability import UsabilityModel, completion_features

TEMPORAL_POLICIES = {"guided_diffusion", "adaptive_diffusion", "guided_classifier"}


def select_budget(table, bucket, slack, available):
    """Choose predicted utility minus measured latency/deadline cost within caps."""
    if not np.isfinite([slack, available]).all() or min(slack, available) <= 0:
        raise TimeoutError("no_inference_slack")
    candidates = [r for r in table if r["bucket"] == bucket and r["p95_seconds"] <= available]
    if not candidates:
        raise TimeoutError("calibrated_budget_exceeds_limit")
    return max(
        candidates,
        key=lambda r: (r["expected_utility"] - r["p95_seconds"] / slack, -r["p95_seconds"]),
    )


class TemporalDiffusionScheduler(DiffusionComputeScheduler):
    def __init__(
        self,
        runtime,
        checkpoint,
        usability,
        budgets=None,
        *,
        seed=0,
        overhead_budget=0.05,
        guidance_strength=2.0,
    ):
        super().__init__(runtime, checkpoint, seed=seed, overhead_budget=overhead_budget)
        if not math.isfinite(guidance_strength) or not 0 <= guidance_strength <= 10:
            raise ValueError("Invalid guidance strength")
        self.usability = UsabilityModel.load(usability)
        self.strength = guidance_strength
        self.budget_digest = None
        self.budgets = None
        self.entropy_edges = [0.5, 0.8]
        if budgets is not None:
            self.budget_digest = hashlib.sha256(Path(budgets).read_bytes()).hexdigest()
            data = json.loads(Path(budgets).read_text())
            if (
                data.get("schema") != 1
                or data.get("split") != "validation"
                or data.get("actor_sha256") != self.model.digest
                or data.get("usability_sha256") != self.usability.digest
                or data.get("guidance_strength") != guidance_strength
            ):
                raise ValueError("Budget calibration does not match model pair")
            edges = data.get("entropy_edges", [])
            if len(edges) != 2 or not np.isfinite(edges).all() or not 0 < edges[0] < edges[1] < 1:
                raise ValueError("Invalid budget entropy bins")
            self.entropy_edges = edges
            seen = set()
            for r in data["table"]:
                key = (r["bucket"], r["steps"], r["draws"])
                if (
                    key in seen
                    or r["bucket"] not in range(3)
                    or not isinstance(r["steps"], int)
                    or not 1 <= r["steps"] <= self.model.steps
                    or not isinstance(r["draws"], int)
                    or not 1 <= r["draws"] <= 128
                    or not np.isfinite([r["expected_utility"], r["p95_seconds"]]).all()
                    or not 0 <= r["expected_utility"] <= 1
                    or r["p95_seconds"] <= 0
                ):
                    raise ValueError("Invalid budget calibration row")
                seen.add(key)
            if {r["bucket"] for r in data["table"]} != {0, 1, 2}:
                raise ValueError("Incomplete budget calibration")
            self.budgets = data["table"]

    def choose(self, *args, policy="guided_diffusion", **kwargs):
        if policy not in TEMPORAL_POLICIES:
            raise ValueError("Temporal scheduler requires its own policy mode")
        if policy == "adaptive_diffusion" and self.budgets is None:
            raise ValueError("Adaptive diffusion requires matching budget calibration")
        self._mode, self._started = policy, time.perf_counter()
        self._temporal = {}
        result = super().choose(
            *args, policy=("classifier" if policy == "guided_classifier" else "diffusion"), **kwargs
        )
        if self.last_selection["source"] in {"classifier", "diffusion"}:
            self.last_selection["source"] = (
                ("unguided_classifier" if policy == "guided_classifier" else "unguided_diffusion")
                if self._temporal.get("outside_deadline_support")
                else policy
            )
        if self.last_selection.get("fallback_reason") in {
            "inference_budget",
            "no_action_after_inference_cost",
            "selected_action_expired_during_sampling",
            "no_inference_slack",
            "calibrated_budget_exceeds_limit",
        }:
            # Reusing the pre-inference deadline in a rule fallback would undo
            # the admission decision. Ask the execution layer to hold instead.
            self.last_selection["source"] = "stop"
            result = None
        self.last_selection["temporal"] = dict(
            self._temporal,
            usability_sha256=self.usability.digest,
            budget_sha256=self.budget_digest,
            estimator="full forced-action completion; nominal future timing",
        )
        return result

    def _generate(self, x, mask, check_budget):
        check_budget()
        lower, upper = self.usability.metadata["deadline_bounds"]
        remaining = float(x[0, 2] * 120)
        outside = remaining < lower - 1e-4 or remaining > upper + 1e-4
        strength = 0 if outside else self.strength
        preliminary = self.usability.predict(
            completion_features(x, time.perf_counter() - self._started)
        )
        proposal = probabilities(strength * np.log(np.clip(preliminary, 1e-5, 1)), mask)
        entropy = float(
            -(proposal[mask] * np.log(proposal[mask] + 1e-12)).sum() / np.log(max(2, mask.sum()))
        )
        bucket = int(np.searchsorted(self.entropy_edges, entropy))
        steps = 0 if self._mode == "guided_classifier" else self.model.steps
        draws, anticipated = 24, 0.0
        elapsed = time.perf_counter() - self._started
        if self._mode == "adaptive_diffusion" and not outside:
            # Slack is measured relative to the best nominally feasible action.
            slack = float(np.max(x[mask, 2] * 120 - x[mask, 21] * 120))
            choice = select_budget(
                self.budgets, bucket, max(slack, 1e-6), self.overhead_budget - elapsed
            )
            steps, draws, anticipated = choice["steps"], choice["draws"], choice["p95_seconds"]
        members = self.usability.predict_members(completion_features(x, elapsed + anticipated))
        usability = members.mean(axis=0)
        adjusted = completion_features(x, elapsed + anticipated)
        current_mask = mask & (adjusted[:, 21] <= adjusted[:, 2])
        if not current_mask.any():
            raise TimeoutError("no_action_after_inference_cost")
        self._temporal = dict(
            entropy=entropy,
            budget_bucket=bucket,
            steps=steps,
            draws=draws,
            anticipated_sampling_seconds=anticipated,
            guidance_strength=strength,
            outside_deadline_support=outside,
            completion_probabilities=None if outside else usability.tolist(),
            completion_disagreement=None if outside else members.std(axis=0).tolist(),
            completion_members=self.usability.members,
        )
        self.draws = draws
        votes, trace = self.model.generate(
            x,
            current_mask,
            rng=self.rng,
            draws=draws,
            transitions=steps or None,
            log_guidance=strength * np.log(np.clip(usability, 1e-5, 1)),
            check_budget=check_budget,
        )
        # A slow call must not dispatch a choice that its actual cost has expired.
        actual = completion_features(x, time.perf_counter() - self._started)
        if actual[int(np.argmax(votes)), 21] > actual[int(np.argmax(votes)), 2]:
            raise TimeoutError("selected_action_expired_during_sampling")
        return votes, trace
