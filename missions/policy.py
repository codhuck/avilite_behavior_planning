"""Bounded contingent selection of complete driving mission continuations."""

from dataclasses import dataclass
from functools import lru_cache

from .evidence import Continuation
from .grounding import MissionState, failure_prefix, ground_continuations


class RecoverySearchLimit(RuntimeError):
    pass


def observe_result(history, candidate, result):
    """Update only from observed availability/completion, never timeout causes."""
    for event in result["events"]:
        if (
            event["event"] == "inspection"
            and event["resources"] == ["G"]
            and event["result"] in {"free", "occupied"}
        ):
            history[f"gate:{candidate.key.split(':')[-1]}"] = event["result"] == "free"
    if result["drop"] == candidate.drop:
        history[f"drop:{candidate.drop}:{candidate.key.split(':')[-1]}"] = True
    elif result["reason"] == "unavailable":
        history[f"drop:{candidate.drop}:{candidate.key.split(':')[-1]}"] = False
    if result["success"] or result["reason"] == "unavailable":
        history[candidate.key] = bool(result["success"])


@dataclass(frozen=True)
class RecoveryDecision:
    candidate: Continuation | None
    completion_probability: float
    estimated_seconds: float
    states_evaluated: int


class RecoveryPlanner:
    """Anticipate observable failures and reachable fallback routes.

    The only world argument is the surveyed layout. Hidden schedules, simulator
    episodes and evaluation branch outcomes are not accepted by this interface.
    """

    def __init__(self, model, method="joint", depth=3, max_nodes=2000):
        if method not in {"joint", "joint_raw", "topology", "independent", "fixed"}:
            raise ValueError("Unknown recovery method")
        if type(depth) is not int or depth < 1 or type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("Search limits must be positive integers")
        self.model, self.method, self.depth, self.max_nodes = model, method, depth, max_nodes

    def choose(self, layout, state, contract, history=None, attempted=()):
        history = dict(history or {})
        model = self.model
        visited = 0

        @lru_cache(None)
        def probability(key, observations):
            return model.predict(key, dict(observations), self.method)

        @lru_cache(None)
        def solve(current, observations, used, depth):
            nonlocal visited
            visited += 1
            if visited > self.max_nodes:
                raise RecoverySearchLimit("Contingent mission search budget exhausted")
            remaining = max(0, contract.deadline - current.now)
            observed = dict(observations)

            def known_blocked(candidate):
                period = candidate.key.split(":")[-1]
                return observed.get(candidate.key) is False or (
                    not current.drop
                    and (
                        observed.get(f"drop:{candidate.drop}:{period}") is False
                        or (candidate.drop == "B" and observed.get(f"gate:{period}") is False)
                    )
                )

            candidates = [
                c
                for c in ground_continuations(layout, current, contract)
                if c.key not in used and not known_blocked(c)
            ]
            if self.method == "fixed":
                candidates = [c for c in candidates if model.time_probability(c, remaining) > 0][:1]
            best = RecoveryDecision(None, 0, 0, 0)
            for candidate in candidates:
                period = candidate.key.split(":")[-1]
                dk = f"drop:{candidate.drop}:{period}"
                gk = f"gate:{period}"
                drop_p = probability(dk, observations)
                gate_p = (
                    max(drop_p, probability(gk, observations)) if candidate.drop == "B" else 1.0
                )
                full_p = min(drop_p, probability(candidate.key, observations))
                if current.drop:
                    full_p = min(1.0, full_p / max(drop_p, 1e-12))
                    drop_p = gate_p = 1.0
                score = full_p * model.time_probability(candidate, remaining)
                if depth > 1 and self.method != "fixed":
                    failures = [(candidate.park, drop_p - full_p)]
                    if not current.drop:
                        failures += [(candidate.drop, gate_p - drop_p)]
                        if candidate.drop == "B":
                            failures += [("G", 1 - gate_p)]
                    for resource, mass in failures:
                        if mass <= 1e-12:
                            continue
                        features, pose = failure_prefix(layout, current, candidate, resource)
                        prefix = Continuation(
                            candidate.key, candidate.drop, candidate.park, candidate.wait, features
                        )
                        elapsed = max(
                            0.1, model.duration(prefix) + max(0, float(model.residuals.max()))
                        )
                        if elapsed >= remaining:
                            continue
                        next_history = dict(observations)
                        next_history[candidate.key] = False
                        next_history[dk] = resource == candidate.park
                        if candidate.drop == "B":
                            next_history[gk] = resource != "G"
                        next_state = MissionState(
                            tuple(pose),
                            current.now + elapsed,
                            current.checkpoint_time,
                            candidate.drop if resource == candidate.park else current.drop,
                            None,
                            period,
                        )
                        fallback = solve(
                            next_state,
                            tuple(sorted(next_history.items())),
                            used | {candidate.key},
                            depth - 1,
                        )
                        score += mass * fallback.completion_probability
                duration = model.duration(candidate)
                if score > best.completion_probability + 1e-10 or (
                    score > 0
                    and abs(score - best.completion_probability) <= 1e-10
                    and duration < best.estimated_seconds
                ):
                    best = RecoveryDecision(candidate, score, duration, 0)
            return best

        selected = solve(state, tuple(sorted(history.items())), frozenset(attempted), self.depth)
        return RecoveryDecision(
            selected.candidate, selected.completion_probability, selected.estimated_seconds, visited
        )
