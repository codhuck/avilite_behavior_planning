"""Early inside turn for the shallow, surveyed CARLA bend."""

import math

import numpy as np

from .traffic_divergence import RouteFollowing
from .traffic_follow import Decision


def inside_line(path, side):
    """Shift along normals, retaining the common approach and terminal pose."""
    p = np.asarray(path, dtype=float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if (
        side not in (-1, 1)
        or not np.isfinite(p).all()
        or not np.allclose(np.diff(s), 0.25)
        or len(p) != 217
    ):
        raise ValueError("Expected the surveyed 54 m approach")

    def ramp(a, b):
        x = np.clip((s - a) / (b - a), 0, 1)
        return x**3 * (10 + x * (-15 + 6 * x))

    d = np.gradient(p, axis=0)
    normal = np.column_stack((-d[:, 1], d[:, 0])) / np.linalg.norm(d, axis=1)[:, None]
    return p + normal * (side * 2.2 * (ramp(4, 30) - ramp(31, 53)))[:, None]


class BendPolicy(RouteFollowing):
    """Make one stopped choice, then keep the identity and clearance checks."""

    def __init__(self, path, gate, side, *, pace):
        super().__init__(path, gate)
        self.alternate = inside_line(path, side)
        candidate = RouteFollowing(self.alternate, gate)
        self.candidate = candidate.uv, candidate.padding
        self.inside = False
        self.pace = pace

    def request(self, tracks, side, u, speed, elapsed, deadline):
        # A stopped leader gives no finite ETA. For a moving one, forecast
        # passage at constant observed speed for scheduling only.
        lane = [t for t in tracks if t["lane"] * side > 0]
        if self.inside or len(lane) != 1 or not (-12.5 <= u < -9 and abs(speed) < 0.05):
            return False
        t = lane[0]
        if not (
            t["age"] == 0
            and t["hits"] >= 6
            and 0 <= t["sigma"] <= 0.2
            and -0.12 <= t["speed"] <= 3.2
            and 0 < t["length"] <= 4.5
            and t["position"] > u + 8
            and math.isfinite(t["position"])
            and t["id"] in self.pending
        ):
            return False
        # The bend still occupies the lead lane near u=18. Allow five metres
        # of centre spacing before taking the final chord at the speed cap.
        point = self.uv[np.argmin(abs(self.uv[:, 0] - 18))]
        remaining = np.linalg.norm(self.uv[-1] - point) / 3
        arrival = elapsed + max(0, point[0] + 5 - t["position"]) / max(0.1, t["speed"]) + remaining
        return bool(arrival > deadline)

    def select(self):
        self.uv, self.padding = self.candidate
        self.streak = 0
        self.inside = True

    def step(self, tracks, ego_u, speed, side):
        decision = super().step(tracks, ego_u, speed, side)
        if not (
            self.pace
            and self.inside
            and not decision.veto
            and decision.limit is not None
            and len(self.admitted) == 1
            and self.admitted == self.pending
        ):
            return decision
        lane = [t for t in tracks if side * t["lane"] > 0]
        if len(lane) != 1 or lane[0]["id"] not in self.admitted:
            return decision
        t = lane[0]
        # Never exceed the stop-in-place envelope. Back off before the
        # original hard veto so a short queue pause need not cancel the skill.
        gap = t["position"] - ego_u - 3 - t["length"] / 2 - 2 * t["sigma"]
        room = max(0.0, gap - 0.45)
        cap = math.sqrt(1.44 + 6 * room) - 1.2
        # Ease off before a stopped queue triggers the original veto.
        if t["speed"] < 1.4:
            cap = min(cap, max(0.0, t["speed"] + 0.48 * (gap - 1.2 * speed - 1.55) + 0.52))
        return Decision((), min(3.0, cap), cap)
