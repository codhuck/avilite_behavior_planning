"""Bounded urban task proposals from immutable, observation-only snapshots.

The actor selects a route continuation or a bounded wait, never steering or
permission to cross a red light. The existing road pipeline executes the choice.
Budget adaptation is a margin heuristic, not a learned value-of-computation claim.
"""

import math
import time
from dataclasses import dataclass

import numpy as np

from .discrete_diffusion import CategoricalDenoiser

URBAN_FEATURES = (
    "route_length",
    "travel_time",
    "blocked",
    "traffic_density",
    "clearance",
    "remaining_time",
    "wait_action",
    "observation_age",
    "ego_speed",
    "turn_cost",
)


class UrbanRouteDenoiser(CategoricalDenoiser):
    """Separate feature vocabulary: parking checkpoints cannot be loaded here."""

    feature_names = URBAN_FEATURES


@dataclass(frozen=True)
class RouteChoice:
    name: str
    length: float
    travel_seconds: float
    blocked: bool
    density: float = 0.0
    clearance: float = 30.0
    turn_cost: float = 0.0
    wait: bool = False


@dataclass(frozen=True)
class UrbanSnapshot:
    generation: int
    map_token: str
    time: float
    observation_time: float
    remaining: float
    speed: float
    fresh: bool
    choices: tuple[RouteChoice, ...]

    def __post_init__(self):
        if (
            not isinstance(self.choices, tuple)
            or not 1 <= len(self.choices) <= 16
            or len({c.name for c in self.choices}) != len(self.choices)
            or not self.map_token
            or self.generation < 0
            or not np.isfinite([self.time, self.observation_time, self.remaining, self.speed]).all()
            or min(self.time, self.remaining, self.speed) < 0
        ):
            raise ValueError("Invalid urban snapshot")
        for c in self.choices:
            values = (c.length, c.travel_seconds, c.density, c.clearance, c.turn_cost)
            if not c.name or not np.isfinite(values).all() or min(values) < 0:
                raise ValueError("Invalid route choice")


def route_inputs(snapshot):
    age = snapshot.time - snapshot.observation_time
    known = snapshot.fresh and 0 <= age <= 0.3
    x = np.array(
        [
            [
                c.length / 500,
                c.travel_seconds / 150,
                float(c.blocked),
                c.density / 10,
                min(c.clearance, 30) / 30,
                snapshot.remaining / 180,
                float(c.wait),
                max(0, age),
                snapshot.speed / 10,
                c.turn_cost / 10,
            ]
            for c in snapshot.choices
        ],
        dtype=np.float32,
    )
    mask = np.array(
        [
            known and not c.blocked and c.travel_seconds <= snapshot.remaining
            for c in snapshot.choices
        ]
    )
    return x, mask


def route_cost(choice):
    """Observable routing teacher, not measured success or privileged future labels."""
    return choice.travel_seconds + 2 * choice.density + choice.turn_cost + 180 * choice.wait


def fallback_choice(snapshot):
    _, mask = route_inputs(snapshot)
    enabled = [c for c, allowed in zip(snapshot.choices, mask) if allowed]
    return min(enabled, key=lambda c: (route_cost(c), c.name), default=None)


@dataclass(frozen=True)
class RouteProposal:
    generation: int
    map_token: str
    snapshot_time: float
    option: str | None
    source: str
    seconds: float
    trace: dict


def validate_proposal(proposal, current, *, max_age=2.0):
    """Re-evaluate current admissibility, including after a model timeout."""
    if proposal.generation != current.generation or proposal.map_token != current.map_token:
        return "stale_context"
    if not 0 <= current.time - proposal.snapshot_time <= max_age:
        return "expired_proposal"
    _, mask = route_inputs(current)
    if not current.fresh or not 0 <= current.time - current.observation_time <= 0.3:
        return "unknown_observation"
    for c, allowed in zip(current.choices, mask):
        if c.name == proposal.option:
            return None if allowed else "no_longer_feasible"
    return "unknown_option"


class UrbanRecourseSelector:
    def __init__(self, actor=None, *, policy="adaptive_diffusion", budget=0.04, seed=0):
        if policy not in {"rule", "classifier", "diffusion", "adaptive_diffusion"}:
            raise ValueError("Unknown urban selector")
        if not math.isfinite(budget) or not 0 < budget <= 1:
            raise ValueError("Urban inference budget must be in (0, 1] seconds")
        if policy != "rule" and (
            not isinstance(actor, UrbanRouteDenoiser)
            or actor.metadata["kind"] != ("classifier" if policy == "classifier" else "d3pm")
        ):
            raise ValueError("Matching urban checkpoint required")
        self.actor, self.policy, self.budget, self.seed = actor, policy, budget, seed

    def choose(self, snapshot, cancelled=lambda: False):
        started = time.perf_counter()
        trace = dict(budget_seconds=self.budget, denoising_steps=0, fallback_reason=None)

        def result(option, source):
            return RouteProposal(
                snapshot.generation,
                snapshot.map_token,
                snapshot.time,
                option,
                source,
                time.perf_counter() - started,
                trace,
            )

        def check():
            if cancelled():
                raise TimeoutError("cancelled")
            if time.perf_counter() - started > self.budget:
                raise TimeoutError("inference_budget")

        x, mask = route_inputs(snapshot)
        if not mask.any():
            return result(None, "hold")
        fallback = fallback_choice(snapshot)
        if self.policy == "rule":
            return result(fallback.name, "rule")
        costs = sorted(route_cost(c) for c, enabled in zip(snapshot.choices, mask) if enabled)
        margin = costs[1] - costs[0] if len(costs) > 1 else 180
        transitions, draws = self.actor.steps, 32
        if self.policy == "adaptive_diffusion":
            # Cheap clear decisions; more samples for competing admissible routes.
            transitions, draws = (2, 8) if margin > 15 else (self.actor.steps, 32)
            transitions = min(transitions, self.actor.steps)
        trace.update(
            model_sha256=self.actor.digest,
            policy=self.policy,
            margin=margin,
            requested_transitions=transitions,
            draws=draws,
        )
        if (
            snapshot.remaining > 180
            or snapshot.speed > 10
            or len(snapshot.choices) > 4
            or any(c.length > 600 or c.density > 5 or c.turn_cost > 10 for c in snapshot.choices)
        ):
            trace["fallback_reason"] = "outside_training_domain"
            return result(fallback.name, "rule_fallback")
        try:
            check()
            votes, chain = self.actor.generate(
                x,
                mask,
                rng=np.random.default_rng(self.seed + snapshot.generation),
                draws=draws,
                transitions=transitions,
                check_budget=check,
            )
            check()
            if (
                votes.shape != mask.shape
                or not np.isfinite(votes).all()
                or np.any(votes < 0)
                or np.any(votes[~mask] != 0)
                or not np.isclose(votes.sum(), 1)
            ):
                raise ValueError("invalid_votes")
            trace.update(chain)
            trace["votes"] = votes.tolist()
            return result(snapshot.choices[int(np.argmax(votes))].name, self.policy)
        except (TimeoutError, ValueError, FloatingPointError) as error:
            trace["fallback_reason"] = str(error)
            # This is only a proposal: the executor must validate fresh observations.
            return result(fallback.name, "rule_fallback")
