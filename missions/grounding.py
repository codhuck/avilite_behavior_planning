"""Ground complete continuations using public surveyed geometry and task state."""

import math
from dataclasses import dataclass

import numpy as np

from .evidence import PLAN_KEYS, Continuation


@dataclass(frozen=True)
class MissionContract:
    drops: tuple
    parks: tuple
    deadline: float

    def __post_init__(self):
        if (
            not self.drops
            or not set(self.drops) <= {"B", "C"}
            or not self.parks
            or not set(self.parks) <= {"N", "F"}
        ):
            raise ValueError("Contract needs supported destination sets")
        if not math.isfinite(self.deadline) or self.deadline <= 0:
            raise ValueError("Contract deadline must be finite and positive")


@dataclass(frozen=True)
class MissionState:
    pose: tuple
    now: float
    checkpoint_time: float
    drop: str | None = None
    park: str | None = None
    drop_period: str = "early"

    def __post_init__(self):
        if (
            len(self.pose) != 2
            or not np.isfinite([*self.pose, self.now, self.checkpoint_time]).all()
        ):
            raise ValueError("Mission state needs finite position and clocks")
        if self.checkpoint_time < 0 or self.now < self.checkpoint_time:
            raise ValueError("Mission clock precedes its checkpoint")
        if self.drop not in {None, "A", "B", "C"} or self.park not in {None, "N", "F"}:
            raise ValueError("Unknown completed service")
        if self.park is not None and self.drop is None:
            raise ValueError("Parking cannot complete before drop-off")
        if self.drop_period not in {"early", "late"}:
            raise ValueError("Unknown drop-off period")


def route_operations(layout, completed_drop, drop, park, wait=0.0):
    ops = [("wait", wait)] if wait > 0 else []
    if completed_drop is None:
        ops += [("drive", [layout.approaches[drop]])]
        if drop in {"A", "B"}:
            ops += [("inspect", ("G",)), ("drive", [layout.sites["G"]])]
        ops += [("inspect", (drop,)), ("drive", [layout.sites[drop]]), ("service", drop)]
    elif completed_drop != drop:
        raise ValueError("Cannot change an already completed drop-off")
    ops += [
        ("drive", [layout.approaches[park]]),
        ("inspect", (park,)),
        ("drive", [layout.sites[park]]),
        ("service", park),
    ]
    return ops


def operation_features(layout, pose, operations):
    distance = lateral = stops = 0.0
    cursor = pose
    for kind, value in operations:
        if kind != "drive":
            continue
        for end in value:
            dx, dy = end[0] - cursor[0], end[1] - cursor[1]
            if abs(dx) < 0.25 and abs(dy) < 0.25:
                cursor = end
                continue
            if dx < 4:
                raise ValueError("One-way approach already passed")
            t = np.linspace(0, 1, 41)
            x = (cursor[0] + dx * t) * layout.stretch
            y = (cursor[1] + dy * (3 * t * t - 2 * t * t * t)) * layout.lateral
            slope = dy * 6 * t * (1 - t) * layout.lateral / (dx * layout.stretch)
            curvature = (
                np.abs(dy * (6 - 12 * t) * layout.lateral / (dx * layout.stretch) ** 2)
                / (1 + slope * slope) ** 1.5
            )
            if np.max(curvature) > math.tan(0.55) / 2.5:
                raise ValueError("Infeasible surveyed turn")
            distance += float(np.hypot(np.diff(x), np.diff(y)).sum())
            lateral += abs(dy) * layout.lateral
            stops += 1
            cursor = end
    return (1.0, distance, lateral, stops)


def route_features(layout, pose, completed_drop, drop, park):
    return operation_features(layout, pose, route_operations(layout, completed_drop, drop, park))


def failure_prefix(layout, state, candidate, resource):
    """Public route prefix ending at the named inspection, without hidden truth."""
    prefix = []
    pose = state.pose
    for operation in route_operations(layout, state.drop, candidate.drop, candidate.park):
        prefix.append(operation)
        if operation[0] == "drive":
            pose = operation[1][-1]
        if operation[0] == "inspect" and resource in operation[1]:
            return operation_features(layout, state.pose, prefix), pose
    raise ValueError("Inspection not present in this continuation")


def ground_continuations(layout, state, contract):
    if state.park is not None or state.now >= contract.deadline:
        return []
    result, seen = [], set()
    for key in PLAN_KEYS:
        drop, park, period = key.split(":")
        if (
            drop not in contract.drops
            or park not in contract.parks
            or state.drop not in (None, drop)
        ):
            continue
        wait = max(0.0, state.checkpoint_time + 20 - state.now) if period == "late" else 0.0
        effective_period = (
            state.drop_period
            if state.drop
            else ("late" if state.now + wait >= state.checkpoint_time + 20 - 1e-8 else "early")
        )
        key = f"{drop}:{park}:{effective_period}"
        if key in seen:
            continue
        if state.drop:
            wait = 0.0  # Waiting for an already traversed gate has no purpose.
        try:
            features = route_features(layout, state.pose, state.drop, drop, park)
        except ValueError:
            continue
        seen.add(key)
        result.append(Continuation(key, drop, park, wait, features))
    return result
