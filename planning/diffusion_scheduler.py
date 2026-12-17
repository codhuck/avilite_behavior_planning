"""Learned categorical behavior proposals, followed by ordinary AVLite guards."""

import math
import time
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point

from .computation import ComputeDecision, JointComputeScheduler, approach_time
from .discrete_diffusion import CategoricalDenoiser


@dataclass(frozen=True)
class BehaviorAction:
    option: str
    effort: str
    speed: float
    motion_mode: str


def action_inputs(
    options,
    geometry,
    obstacles,
    runtime,
    position,
    velocity,
    remaining,
    sim_per_wall=1.0,
    excluded=(),
    length=4.5,
    width=1.8,
    speeds=(0.6, 1.2, 2.0),
):
    """Encode only available observations; no solver outcomes or scenario IDs."""
    if (
        not 1 <= len(options) <= 8
        or len({o.name for o in options}) != len(options)
        or not np.isfinite([position, velocity, remaining, sim_per_wall, length, width]).all()
        or velocity < 0
        or remaining <= 0
        or sim_per_wall <= 0
        or min(length, width) <= 0
    ):
        raise ValueError("Invalid behavior context")
    if obstacles is None or any(p.is_empty or not p.is_valid for p in obstacles):
        raise ValueError("Behavior selection requires observed geometry")
    actions, features, valid, decisions = [], [], [], []
    for option in options:
        item = geometry[option.name]
        request = item.request
        ex, ey, yaw = item.entry_pose
        dx, dy = request.goal[0] - ex, request.goal[1] - ey
        c, s = math.cos(yaw), math.sin(yaw)
        forward, lateral = c * dx + s * dy, -s * dx + c * dy
        angle = request.goal[2] - yaw
        occupied = any(request.bay.intersects(o) for o in obstacles)
        nearest = min((o.distance(Point(ex, ey)) for o in obstacles), default=20.0)
        coords = np.asarray(request.bay.exterior.coords)[:, :2] - request.goal[:2]
        gc, gs = math.cos(request.goal[2]), math.sin(request.goal[2])
        longitudinal = coords @ np.array([gc, gs])
        transverse = coords @ np.array([-gs, gc])
        bay_length, bay_width = np.ptp(longitudinal), np.ptp(transverse)
        for effort in option.efforts:
            ready, identified = runtime.estimate(effort)
            ready *= sim_per_wall
            for speed in speeds:
                for mode in ("approach", "wait"):
                    distance = option.entry - position
                    arrival = approach_time(distance, velocity, speed)
                    finish = (
                        max(arrival, ready) if mode == "approach" else arrival + ready
                    ) + option.maneuver_seconds
                    safe = (
                        (option.name, effort) not in excluded
                        and math.isfinite(arrival)
                        and finish <= remaining
                    )
                    a = BehaviorAction(option.name, effort, speed, mode)
                    actions.append(a)
                    features.append(
                        [
                            distance / 20,
                            velocity / 3,
                            remaining / 120,
                            option.maneuver_seconds / 60,
                            ready / 10,
                            float(effort == "full"),
                            speed / 2,
                            float(mode == "wait"),
                            forward / 20,
                            lateral / 20,
                            math.sin(angle),
                            math.cos(angle),
                            bay_width / 5,
                            bay_length / 8,
                            float(occupied),
                            min(nearest, 20) / 20,
                            length / 5,
                            width / 2,
                            float(request.parking_type.value == "perpendicular_reverse"),
                            float(request.parking_type.value == "parallel"),
                            min(arrival, 120) / 60,
                            min(finish, 240) / 120,
                        ]
                    )
                    valid.append(safe)
                    decisions.append(
                        ComputeDecision(
                            option.name,
                            effort,
                            speed,
                            ready,
                            arrival,
                            finish,
                            identified,
                            finish,
                            mode,
                        )
                    )
    return actions, np.asarray(features, dtype=np.float32), np.asarray(valid), decisions


class DiffusionComputeScheduler:
    """Select actual reverse-chain proposals, not the rule scheduler's winner.

    The checkpoint is required. Unsupported inputs and inference-budget failures
    use an explicitly logged rule fallback, or return None when no action is safe.
    """

    def __init__(self, runtime, checkpoint, *, seed=0, draws=24, overhead_budget=0.05):
        self.runtime = runtime
        self.model = CategoricalDenoiser.load(checkpoint)
        if not 1 <= draws <= 128 or not math.isfinite(overhead_budget) or overhead_budget <= 0:
            raise ValueError("Invalid diffusion inference limits")
        self.draws, self.overhead_budget = draws, overhead_budget
        self.rng = np.random.default_rng(seed)
        self.fallback = JointComputeScheduler(runtime)
        self.geometry = self.obstacles = None
        self.last_overhead = 0.0
        self.last_selection = {}

    def observe_options(self, options, obstacles, *, length, width):
        self.geometry = {o.option.name: o for o in options}
        self.obstacles = None if obstacles is None else tuple(obstacles)
        self.length, self.width = length, width

    def _generate(self, x, mask, check_budget):
        return self.model.generate(
            x, mask, rng=self.rng, draws=self.draws, check_budget=check_budget
        )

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
        started = time.perf_counter()
        self.last_selection = {
            "source": "none",
            "model_sha256": self.model.digest,
            "denoising_steps": 0,
            "fallback_reason": None,
        }

        def check_budget():
            if time.perf_counter() - started > self.overhead_budget:
                raise TimeoutError("inference_budget")

        def fallback(reason):
            self.last_selection.update(source="rule_fallback", fallback_reason=reason)
            result = self.fallback.choose(
                options,
                position,
                velocity,
                remaining,
                sim_per_wall,
                policy="joint",
                excluded=excluded,
            )
            self.last_overhead = time.perf_counter() - started
            return result

        if policy not in {"diffusion", "classifier"}:
            raise ValueError("Learned scheduler requires a learned policy mode")
        expected = "d3pm" if policy == "diffusion" else "classifier"
        if self.model.metadata["kind"] != expected:
            raise ValueError("Policy mode does not match checkpoint kind")
        if self.geometry is None or self.obstacles is None:
            # An unknown environment is not permission to drive using another policy.
            self.last_selection.update(source="stop", fallback_reason="unknown_geometry")
            return None
        if len(options) > 8:
            return fallback("too_many_options")
        actions, x, mask, decisions = action_inputs(
            options,
            self.geometry,
            self.obstacles,
            self.runtime,
            position,
            velocity,
            remaining,
            sim_per_wall,
            excluded,
            self.length,
            self.width,
        )
        if not mask.any():
            self.last_selection.update(source="stop", fallback_reason="no_feasible_action")
            self.last_overhead = time.perf_counter() - started
            return None
        # Deliberately restrict the first model to its measured forward-parking domain.
        if (
            np.any(x[:, 18:20] != 0)
            or abs(self.length - 4.5) > 0.05
            or abs(self.width - 1.8) > 0.05
            or np.any(abs(x[:, 8:10]) > 0.8)
            or np.any(x[mask, 4] > 1.5)
            or np.any(x[mask, 0] > 1.5)
        ):
            return fallback("outside_training_domain")
        try:
            votes, trace = self._generate(x, mask, check_budget)
            check_budget()
            if not np.isfinite(votes).all() or np.any(votes[~mask] != 0):
                return fallback("invalid_model_proposal")
            winner = int(np.argmax(votes))
        except (TimeoutError, FloatingPointError, ValueError) as error:
            return fallback(str(error))
        self.last_overhead = time.perf_counter() - started
        self.last_selection.update(
            source=policy,
            selection_estimator=trace.get("selection_estimator", "direct_probability"),
            sample_frequencies=trace.get("sample_frequencies"),
            denoising_steps=trace["denoising_steps"],
            draws=self.draws,
            winner=winner,
            winner_vote=float(votes[winner]),
            chains=trace["chains"],
            action_count=len(actions),
            proposal_votes=votes.tolist(),
            diffusion_times=trace.get("diffusion_times", []),
        )
        return decisions[winner]
