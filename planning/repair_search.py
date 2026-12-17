"""Budgeted full, incremental and learned plan repair with shared verification."""

import time
from dataclasses import dataclass, replace

import numpy as np

from .moving_handover import MovingPlan
from .plan_repair import (
    BehaviorPlan,
    CheckStatus,
    CompilationConflict,
    RepairConflict,
    RepairRequest,
    enumerate_repairs,
    repair_mask,
    request_features,
)
from .repair_motion import compile_repair, geometric_check

POLICIES = ("full", "incremental", "current", "dependency", "diffusion", "ar", "adaptive")
SCOPES = ("current", "dependency", "full")


@dataclass(frozen=True)
class RepairResult:
    status: CheckStatus
    behavior: BehaviorPlan | None
    motion: MovingPlan | None
    mask: tuple[bool, ...]
    diagnostics: dict


def repair_score(request: RepairRequest, behavior: BehaviorPlan, motion: MovingPlan) -> float:
    edits = sum(a != b for a, b in zip(request.behavior.tokens, behavior.tokens))
    return float(motion.samples[-1, 0] - request.state.stamp + 0.5 * edits)


def solve_repair(
    request,
    drivable,
    *,
    policy="dependency",
    model=None,
    samples=24,
    seed=0,
    cancelled=lambda: False,
    calibration=None,
    feedback_rounds=2,
    scope_override=None,
):
    if policy not in POLICIES:
        raise ValueError("Unknown repair policy")
    if not 0 <= feedback_rounds <= 4:
        raise ValueError("Feedback rounds must be in [0, 4]")
    if scope_override is not None and scope_override not in SCOPES:
        raise ValueError("Unknown supplied repair scope")
    started = time.perf_counter()
    deadline = started + min(request.budget, request.lead - 0.05)

    def expired():
        return cancelled() or time.perf_counter() >= deadline

    def result(status, best=None):
        diagnostics.update(
            wall_seconds=time.perf_counter() - started,
            budget_seconds=deadline - started,
            scope=scope,
            model_digest=None if model is None else model.digest,
        )
        return RepairResult(
            status,
            None if best is None else best[1],
            None if best is None else best[2],
            mask,
            diagnostics.copy(),
        )

    scope = policy if policy in SCOPES else "full"
    mask = repair_mask(request, scope)
    diagnostics = dict(
        policy=policy,
        evaluated=0,
        generated=0,
        unique=0,
        rejected={},
        search_complete=False,
        selected_score=None,
        feedback=[],
        scope_override=scope_override,
        feedback_rounds=feedback_rounds,
    )
    if request.observation is None:
        return result(CheckStatus.UNKNOWN)
    if not -1e-8 <= request.state.stamp - request.observation.stamp <= 0.15:
        return result(CheckStatus.UNKNOWN)
    if request.conflict.status == CheckStatus.UNKNOWN:
        return result(CheckStatus.UNKNOWN)
    if policy in {"diffusion", "ar", "adaptive"}:
        if model is None or model.kind != ("ar" if policy == "ar" else "diffusion"):
            raise ValueError("This policy requires a matching trained checkpoint")
        features = request_features(request)
        scope = scope_override or SCOPES[int(np.argmax(model.scopes(features)))]
        mask = repair_mask(request, scope)
        steps = model.steps
        if policy == "adaptive":
            if calibration is None or calibration.get("model_digest") != model.digest:
                raise ValueError("Adaptive policy requires calibration for this checkpoint")
            available = deadline - time.perf_counter()
            options = [
                r
                for r in calibration["options"]
                if r["p95_seconds"] < available and r["samples"] <= samples
            ]
            if not options:
                return result(CheckStatus.TIMEOUT)
            selected = max(options, key=lambda r: (r["valid_fraction"], -r["p95_seconds"]))
            steps, samples = selected["steps"], selected["samples"]
            diagnostics["calibrated_choice"] = selected
        try:
            candidates = model.sample(
                features,
                request.behavior.tokens,
                mask,
                count=samples,
                seed=seed,
                steps=steps,
                cancelled=expired,
            )
        except TimeoutError:
            return result(CheckStatus.TIMEOUT)
    else:
        scope = scope_override or scope
        mask, candidates = enumerate_repairs(request, scope, incremental=policy != "full")
    diagnostics["generated"] = len(candidates)
    candidates = list(dict.fromkeys(candidates))
    diagnostics["unique"] = len(candidates)
    best = None
    longest_check = 0.05
    feedback_seen = set()
    for tokens in candidates:
        # Reserve time for returning/serializing the selected result. A timeout
        # does not silently authorize an unchecked or late candidate.
        if expired():
            return result(CheckStatus.TIMEOUT)
        if deadline - time.perf_counter() < max(0.015, 1.5 * longest_check):
            return result(CheckStatus.ACCEPTED if best else CheckStatus.TIMEOUT, best)
        check_started = time.perf_counter()
        try:
            behavior = request.behavior.patch(tokens, mask, request.anchor)
            motion = compile_repair(request, behavior)
            check = geometric_check(motion, behavior, request.observation, drivable)
            reason = check.reason
        except ValueError as error:
            check = (
                RepairConflict(CheckStatus.CONFLICT, str(error), error.action)
                if isinstance(error, CompilationConflict)
                else None
            )
            reason = str(error)
        diagnostics["evaluated"] += 1
        longest_check = max(longest_check, time.perf_counter() - check_started)
        if expired():
            return result(CheckStatus.TIMEOUT)
        if check is None or check.status != CheckStatus.ACCEPTED:
            rejected = diagnostics["rejected"]
            rejected[reason] = rejected.get(reason, 0) + 1
            # Repair a failed continuation while retaining the other candidate
            # edits. Scope expands through explicit conflict dependencies; no
            # actor schedule or future simulator state enters this feedback.
            if (
                policy in {"diffusion", "ar", "adaptive"}
                and model is not None
                and check is not None
                and check.action is not None
                and len(feedback_seen) < feedback_rounds
                and check.action not in feedback_seen
                and deadline - time.perf_counter() > 2 * longest_check
            ):
                feedback_seen.add(check.action)
                feedback = replace(request, behavior=behavior, conflict=check)
                local_mask = repair_mask(feedback, "dependency")
                mask = tuple(a or b for a, b in zip(mask, local_mask))
                try:
                    extra = model.sample(
                        request_features(feedback),
                        behavior.tokens,
                        local_mask,
                        count=min(samples, 12),
                        seed=seed + 1000 + len(feedback_seen),
                        steps=steps,
                        cancelled=expired,
                    )
                except TimeoutError:
                    return result(CheckStatus.TIMEOUT)
                additions = [t for t in dict.fromkeys(extra) if t not in candidates]
                candidates.extend(additions)
                diagnostics["generated"] += len(extra)
                diagnostics["unique"] = len(candidates)
                diagnostics["feedback"].append(
                    dict(
                        action=check.action,
                        reason=check.reason,
                        source_tokens=behavior.tokens,
                        mask=local_mask,
                        added=len(additions),
                    )
                )
            continue
        score = repair_score(request, behavior, motion)
        if best is None or score < best[0]:
            best = (score, behavior, motion)
            diagnostics["selected_score"] = score
    diagnostics["search_complete"] = True
    return result(CheckStatus.ACCEPTED if best else CheckStatus.EXHAUSTED, best)
