"""Use the same censored-duration forecast in diffusion, classification and a rule."""

import time

import numpy as np

from .diffusion_scheduler import DiffusionComputeScheduler
from .execution_survival import ExecutionSurvivalModel, landmark_features


class SurvivalGuidedScheduler(DiffusionComputeScheduler):
    def __init__(
        self,
        runtime,
        checkpoint,
        survival,
        *,
        rule=False,
        reserve_seconds=0.0,
        strength=2.0,
        seed=0,
        overhead_budget=0.05,
    ):
        super().__init__(runtime, checkpoint, seed=seed, overhead_budget=overhead_budget)
        self.survival = ExecutionSurvivalModel.load(survival)
        if self.survival.metadata.get("backend") != "CARLA":
            raise ValueError("This forecast was validated only for the named CARLA domain")
        if (
            not np.isfinite([reserve_seconds, strength]).all()
            or reserve_seconds < 0
            or not 0 <= strength <= 10
        ):
            raise ValueError("Invalid continuation reserve or guidance strength")
        self.rule, self.reserve, self.strength = bool(rule), reserve_seconds, strength

    def choose(
        self,
        options,
        position,
        velocity,
        remaining,
        sim_per_wall=1.0,
        policy="diffusion",
        excluded=(),
    ):
        self._started = time.perf_counter()
        self._sim_per_wall = sim_per_wall
        self._risk = {}
        result = super().choose(
            options, position, velocity, remaining, sim_per_wall, policy, excluded
        )
        source = self.last_selection.get("source")
        if source in {"diffusion", "classifier"}:
            self.last_selection["source"] = "survival_rule" if self.rule else "survival_" + source
        if self.last_selection.get("fallback_reason") == "no_remaining_continuation_budget":
            self.last_selection["source"] = "stop"
            result = None
        if result is not None and source == "rule_fallback":
            spent = (time.perf_counter() - self._started) * sim_per_wall
            if result.estimated_finish + self.reserve + spent > remaining:
                self.last_selection.update(
                    source="stop",
                    rejected_fallback_reason=self.last_selection.get("fallback_reason"),
                    fallback_reason="reserved_suffix_unavailable"
                    if self.reserve
                    else "continuation_budget_expired",
                )
                result = None
        if result is not None and "winner" in self.last_selection and self._risk:
            winner = self.last_selection["winner"]
            spent = (time.perf_counter() - self._started) * self._sim_per_wall
            if self._risk["horizon_seconds"][winner] <= spent:
                self.last_selection.update(
                    source="stop", fallback_reason="continuation_budget_expired"
                )
                result = None
        self.last_selection["survival"] = dict(
            self._risk, model_sha256=self.survival.digest, reserve_seconds=self.reserve
        )
        self.last_overhead = time.perf_counter() - self._started
        return result

    def _generate(self, x, mask, check_budget):
        features = np.array(
            [
                landmark_features(
                    (0, 0, 0),
                    (r[8] * 20, r[9] * 20, np.arctan2(r[10], r[11])),
                    "full" if r[5] > 0.5 else "coarse",
                    (0, 0, 0),
                    0,
                    0,
                    0,
                )
                for r in x
            ]
        )
        # Arrival and worker times are in simulation seconds, as is the reserve.
        arrival, ready = x[:, 20] * 60, x[:, 4] * 10
        prefix = np.where(x[:, 7] > 0.5, arrival + ready, np.maximum(arrival, ready))
        horizon = x[:, 2] * 120 - prefix - self.reserve
        overhead = (time.perf_counter() - self._started) * self._sim_per_wall
        valid = mask & (horizon > overhead)
        if not valid.any():
            raise ValueError("no_remaining_continuation_budget")
        p = self.survival.cdf(features, horizon - overhead)
        median = self.survival.quantile(features)
        self._risk = dict(
            probabilities=p.tolist(),
            median_parking_seconds=median.tolist(),
            horizon_seconds=horizon.tolist(),
            strength=self.strength,
            semantics="remaining maneuver before mission deadline minus reserved suffix",
        )
        check_budget()
        if self.rule:
            indexes = np.flatnonzero(valid)
            best = min(indexes, key=lambda i: (-p[i], prefix[i] + median[i]))
            votes = np.zeros(len(x))
            votes[best] = 1
            return votes, dict(
                denoising_steps=0, chains=[], selection_estimator="exact_risk_enumeration"
            )
        return self.model.generate(
            x,
            valid,
            rng=self.rng,
            draws=self.draws,
            log_guidance=self.strength * np.log(np.clip(p, 1e-8, 1)),
            check_budget=check_budget,
        )
