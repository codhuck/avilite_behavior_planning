"""Paired time estimates for the two roads on the 3 m/s fork fixture."""

import math
from dataclasses import dataclass
from statistics import median

import numpy as np

from .traffic_fork import choose_road


@dataclass(frozen=True)
class ForkView:
    """Seconds from the stopped request. No episode identifiers or future tracks."""

    budget: float
    main: float
    branch: float
    moving: bool
    clearance: float

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.budget, self.main, self.branch, self.clearance)):
            raise ValueError("Non-finite observation")
        if min(self.main, self.branch) <= 0 or self.clearance < 0:
            raise ValueError("Invalid travel time")

    def features(self):
        # Centre travel behind a moving lead at the approximate free-flow time.
        return [1.0, float(self.moving), (min(self.clearance, 30) - 11) / 5 if self.moving else 0.0]


def view(tracks, side, streak, matches, now, remaining, duration, deadline):
    """Only score a pair when the unmodified fixed detour policy admits a request."""
    check = choose_road(
        tracks, side, streak >= 6, matches >= 6, now, remaining, duration, deadline, mode="branch"
    )
    if check.road != "branch" or deadline is None:
        return None
    lead = next(t for t in tracks if t["lane"] * side > 0)
    moving = check.main_eta is not None
    crossing = max(0.0, 22 - lead["position"]) / lead["speed"] if moving else 0.0
    return ForkView(deadline - now, remaining / 3 + 3.4, duration, moving, crossing)


@dataclass(frozen=True)
class Pair:
    scene: ForkView
    main_s: float
    branch_s: float
    preparation_s: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.main_s, self.branch_s)):
            raise ValueError("Invalid paired cost")
        if not 0 <= self.preparation_s < self.branch_s:
            raise ValueError("Invalid preparation cost")


@dataclass(frozen=True)
class Ranking:
    road: str
    main_s: float
    branch_s: float
    wait_s: float


@dataclass(frozen=True)
class ForkSelector:
    main_weights: tuple[float, ...]
    branch_offset: float
    pending_s: float

    def __post_init__(self):
        if (
            len(self.main_weights) != 3
            or not all(math.isfinite(x) for x in (*self.main_weights, self.branch_offset))
            or not 0 <= self.pending_s <= 1
        ):
            raise ValueError("Invalid fork selector")

    @classmethod
    def fit(cls, pairs, delays):
        """Robust ridge regression on the paired costs, with a common detour offset.

        A moving lead affects the main route only. Both observations come from
        one script. Elapsed time waiting for construction is charged separately.
        """
        pairs, delays = list(pairs), list(delays)
        if {p.scene.moving for p in pairs} != {True, False}:
            raise ValueError("Need moving and stopped leaders")
        if not delays or not all(0 <= d <= 1 for d in delays):
            raise ValueError("Missing or invalid measured waits")
        x = np.array([p.scene.features() for p in pairs])
        y = np.array([p.main_s - p.scene.main for p in pairs])
        # Huber transition at one second. Reduce the leverage of long,
        # unobservable future stops without dropping censored pairs.
        weights = np.ones(len(pairs))
        for _ in range(30):
            lhs = x.T * weights
            beta = np.linalg.solve(lhs @ x + np.diag([0.0, 0.1, 0.1]), lhs @ y)
            weights = 1 / np.maximum(1.0, abs(y - x @ beta))
        offset = median(p.branch_s - p.preparation_s - p.scene.branch for p in pairs)
        return cls(tuple(map(float, beta)), float(offset), float(median(delays)))

    def rank(self, scene, *, wait_s):
        if not math.isfinite(wait_s) or wait_s < 0:
            raise ValueError("Invalid remaining wait")
        main = max(scene.main, scene.main + float(np.dot(scene.features(), self.main_weights)))
        branch = max(0.0, scene.branch + self.branch_offset) + wait_s
        # Prefer not to switch when on time. Keep the original hysteresis
        # unless the smaller saving is enough to cross the deadline.
        turn = main > scene.budget and (branch <= scene.budget or branch + 0.25 < main)
        return Ranking("branch" if turn else "main", main, branch, wait_s)

    def select(self, scene, state):
        if scene is None or state not in ("ready", "idle", "pending"):
            return None
        return self.rank(scene, wait_s=0.0 if state == "ready" else self.pending_s)
