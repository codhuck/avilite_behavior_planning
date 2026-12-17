"""Route separation on a surveyed pad with non-reversing tangent traffic."""

import math

import numpy as np

from .traffic_follow import Decision
from .traffic_reserve import StagedApproach


class RouteFollowing(StagedApproach):
    """Recheck the entire path against a forward lane ray on every fresh scan."""

    def __init__(self, path, gate):
        super().__init__()
        self.uv = (np.asarray(path) - gate.center) @ gate.axes
        if len(self.uv) < 2 or not np.isfinite(self.uv).all():
            raise ValueError("Expected a finite route")
        # Cover both ends of every segment, including its unsampled interior.
        self.padding = float(np.max(np.linalg.norm(np.diff(self.uv, axis=0), axis=1))) / 2
        self.separated = False
        self.streak = 0
        self.ego_v = None

    def clear(self, t, ego_u):
        if self.ego_v is None or self.padding > 0.25:
            return False
        distances = np.hypot(self.uv[:, 0] - ego_u, self.uv[:, 1] - self.ego_v)
        if not np.min(distances) <= 0.5:
            return False
        # Distance to the swept rectangle if the lead stops now or proceeds
        # along its lane. The ego disc covers all headings of a 4 x 2 m car.
        rear = t["position"] - t["length"] / 2 - 2 * t["sigma"]
        longitudinal = np.maximum(0, rear - self.uv[:, 0])
        lateral = np.maximum(0, abs(self.uv[:, 1] - t["lane"]) - 1.1)
        return bool(
            np.min(np.hypot(longitudinal, lateral)) > math.hypot(2, 1) + 0.5 + self.padding + 1.0
        )

    def step(self, tracks, ego_u, speed, side):
        leaders = [t for t in tracks if side * t["lane"] > 0]
        # Before admission, never bypass the usual fresh-track, visibility
        # or stopping checks. After separation, a projected longitudinal
        # gap no longer measures distance to the lead's lane.
        if len(leaders) == 1:
            t = leaders[0]
            trusted = (
                self.admitted == self.pending == {t["id"]}
                and t["age"] == 0
                and t["hits"] >= 6
                and 0 <= t["sigma"] <= 0.2
                and math.isfinite(t["speed"])
                and t["speed"] >= -0.12
                and math.isfinite(t["position"])
                and 0 < t["length"] <= 4.5
            )
            if trusted and self.clear(t, ego_u):
                self.streak += 1
                if self.streak >= 6:
                    self.separated = True
                    return Decision((), None, None)
            else:
                self.streak = 0
        else:
            self.streak = 0
        self.separated = False
        decision = super().step(tracks, ego_u, speed, side)
        if decision.veto:
            self.streak = 0
        if len(leaders) == 1 and (
            leaders[0]["speed"] < -0.12 or not math.isfinite(leaders[0]["speed"])
        ):
            self.admitted.discard(leaders[0]["id"])
            self.streak = 0
            return Decision(tuple(sorted(set(decision.veto) | {leaders[0]["id"]})), 0.0, 0.0)
        return decision
