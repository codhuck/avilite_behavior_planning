"""Immutable behavior repair requests and explicit verification outcomes.

The finite maneuver vocabulary belongs to the surveyed evaluation domain. A
search failure is never promoted to a proof that no driving solution exists.
"""

import itertools
import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from shapely.geometry import Point

from .moving_handover import MotionObservation, MotionState, MovingPlan


class CheckStatus(str, Enum):
    ACCEPTED = "accepted"
    CONFLICT = "conflict"
    UNKNOWN = "unknown"
    EXHAUSTED = "search_exhausted"
    TIMEOUT = "timeout"


class CompilationConflict(ValueError):
    """A known primitive constraint identifies the affected maneuver."""

    def __init__(self, reason: str, action: int):
        super().__init__(reason)
        self.action = action


@dataclass(frozen=True)
class RepairConflict:
    status: CheckStatus
    reason: str
    action: int | None = None
    actor: str | None = None
    stamp: float | None = None


@dataclass(frozen=True)
class Maneuver:
    name: str
    kind: str
    value: int
    dependencies: tuple[int, ...]
    start_x: float
    end_x: float
    interruptible: bool = False


@dataclass(frozen=True)
class BehaviorPlan:
    """Four finite skills: leave lane, pass, return, select a downstream exit.

    All exits connect to the SAME destination. A token changes a geometric
    parameter or cruise speed; it is not an unverified motor command.
    """

    version: int
    tokens: tuple[int, ...] = (1, 2, 0, 0)
    bus_x: float = 75.0

    def __post_init__(self):
        object.__setattr__(self, "tokens", tuple(self.tokens))
        if (
            len(self.tokens) != 4
            or any(type(t) is not int or not 0 <= t < 3 for t in self.tokens)
            or type(self.version) is not int
            or self.version < 0
            or not math.isfinite(self.bus_x)
            or not 65 <= self.bus_x <= 140
        ):
            raise ValueError("Invalid finite behavior plan")

    @property
    def departure(self):
        return self.bus_x - 50 + 10 * self.tokens[0]

    @property
    def speed(self):
        return (4.0, 6.0, 8.0)[self.tokens[1]]

    @property
    def return_end(self):
        return self.bus_x + 40 + 20 * self.tokens[2]

    @property
    def exit_x(self):
        return self.bus_x + 100 + 60 * self.tokens[3]

    @property
    def goal(self):
        return self.bus_x + 250, -70.0

    @property
    def actions(self):
        return (
            Maneuver(
                "leave", "lane_change", self.tokens[0], (), self.departure, self.departure + 25
            ),
            Maneuver(
                "pass",
                "follow",
                self.tokens[1],
                (0,),
                self.departure + 25,
                self.return_end - 30,
                True,
            ),
            Maneuver(
                "return", "lane_change", self.tokens[2], (1,), self.return_end - 30, self.return_end
            ),
            Maneuver("exit", "route", self.tokens[3], (2,), self.exit_x - 18, self.goal[0]),
        )

    def frozen(self, anchor: MotionState) -> tuple[bool, ...]:
        # Geometry of an already entered primitive cannot be rewritten. Cruise
        # speed is adjustable through a bounded acceleration profile.
        return (
            anchor.x >= self.departure,
            anchor.x >= self.exit_x - 18,
            anchor.x >= self.return_end - 30,
            anchor.x >= self.exit_x - 18,
        )

    def patch(
        self, tokens: tuple[int, ...], mask: tuple[bool, ...], anchor: MotionState
    ) -> "BehaviorPlan":
        tokens, mask = tuple(tokens), tuple(mask)
        if len(tokens) != 4 or len(mask) != 4:
            raise ValueError("Wrong repair dimensions")
        fixed = self.frozen(anchor)
        if any(a != b and (not m or f) for a, b, m, f in zip(self.tokens, tokens, mask, fixed)):
            raise ValueError("Repair changes a retained or committed action")
        return replace(self, version=self.version + 1, tokens=tokens)


@dataclass(frozen=True)
class RepairRequest:
    request_id: str
    generation: int
    behavior: BehaviorPlan
    active: MovingPlan
    state: MotionState
    observation: MotionObservation | None
    conflict: RepairConflict
    lead: float = 1.0
    budget: float = 0.4

    def __post_init__(self):
        if (
            not self.request_id
            or self.generation < 1
            or not np.isfinite((self.lead, self.budget)).all()
            or not 0.15 <= self.lead <= 3
            or not 0.01 <= self.budget <= 5
        ):
            raise ValueError("Invalid repair request")
        if not self.active.samples[0, 0] <= self.state.stamp:
            raise ValueError("Request precedes active reference")
        if self.state.stamp + self.lead >= self.active.samples[-1, 0]:
            raise ValueError("Insufficient committed reference")

    @property
    def anchor(self):
        return self.active.at(self.state.stamp + self.lead)


def repair_mask(request: RepairRequest, scope: str) -> tuple[bool, ...]:
    """Deterministic baselines; learned selection chooses among the same scopes."""
    root = request.conflict.action
    root = 0 if root is None else root
    if not 0 <= root < 4:
        raise ValueError("Invalid failed action")
    if scope == "current":
        selected = {root}
    elif scope == "dependency":
        # Include the pace that determines reachability of the remaining chain.
        selected = {1, *range(root, 4)}
    elif scope == "full":
        selected = set(range(4))
    else:
        raise ValueError("Unknown repair scope")
    return tuple(
        i in selected and not fixed
        for i, fixed in enumerate(request.behavior.frozen(request.anchor))
    )


def enumerate_repairs(
    request: RepairRequest, scope: str, *, incremental: bool = True
) -> tuple[tuple[bool, ...], list[tuple[int, ...]]]:
    mask = repair_mask(request, scope)
    domains = [range(3) if m else (t,) for m, t in zip(mask, request.behavior.tokens)]
    tokens = list(itertools.product(*domains))
    if incremental:
        tokens.sort(
            key=lambda row: (sum(a != b for a, b in zip(row, request.behavior.tokens)), row)
        )
    return mask, tokens


def request_features(request: RepairRequest) -> np.ndarray:
    """Only observed state, previous plan and verifier feedback; no schedules."""
    s, p, c = request.state, request.behavior, request.conflict
    values = [
        s.x / 200,
        s.y / 10,
        s.yaw,
        s.speed / 10,
        p.bus_x / 100,
        request.lead,
        request.budget,
        *[t / 2 for t in p.tokens],
        *[float(c.action == i) for i in range(4)],
    ]
    tracks = () if request.observation is None else request.observation.tracks
    tracks = sorted(tracks, key=lambda t: (t.polygon.distance(Point(s.x, s.y)), t.identity))[:4]
    for i in range(4):
        if i >= len(tracks):
            values.extend([0.0] * 7)
        else:
            t = tracks[i]
            x0, y0, x1, y1 = t.polygon.bounds
            values.extend(
                [
                    1.0,
                    ((x0 + x1) / 2 - s.x) / 100,
                    ((y0 + y1) / 2 - s.y) / 10,
                    (x1 - x0) / 10,
                    (y1 - y0) / 5,
                    t.vx / 10,
                    t.vy / 5,
                ]
            )
    return np.asarray(values, dtype=np.float32)
