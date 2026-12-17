"""Following constraints for the simulated inside tangent at up to 3 m/s."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    veto: tuple
    limit: float | None
    # Before clipping to cruise speed, for a continuous throttle constraint.
    ceiling: float | None = None


class GapPolicy:
    """Keep a stopping reserve, then regulate speed against the observed lead."""

    def __init__(self):
        self.admitted = set()
        self.pending = set()

    def step(self, tracks, ego_u, speed, side):
        veto = set()
        ceiling = None
        current = set()
        for t in tracks:
            if side * t["lane"] <= 0 or t["position"] < ego_u - 6:
                continue
            key = t["id"]
            current.add(key)
            # Centre separation less the two half lengths, an uncertainty
            # allowance and one metre of standstill clearance.
            gap = t["position"] - ego_u - 2.0 - 0.5 * t["length"] - 2 * t["sigma"] - 1.0
            lead = max(0.0, min(3.0, t["speed"] - 0.12))
            # Allow 0.4 s for sensing and actuation, then brake at 3 m/s²
            # even if the vehicle in front has already stopped.
            if t["age"] > 0 or gap <= 0.4 * speed + speed**2 / 6 or not math.isfinite(gap):
                self.admitted.discard(key)
                veto.add(key)
                continue
            if key not in self.admitted:
                if t["hits"] < 6 or lead < 0.45 or gap < 3.5:
                    veto.add(key)
                    continue
                self.admitted.add(key)
            stopping_limit = math.sqrt(1.2**2 + 6 * gap) - 1.2
            following_limit = lead + 0.45 * (gap - 1.2 * speed - 1.0)
            allowed = max(0.0, min(stopping_limit, following_limit))
            if allowed < 0.25:
                veto.add(key)
                self.admitted.discard(key)
            ceiling = allowed if ceiling is None else min(ceiling, allowed)
        # Losing a known lead, even past track expiry, never grants permission.
        self.pending.update(current)
        self.admitted.intersection_update(current)
        veto.update(self.pending - current)
        if veto:
            return Decision(tuple(sorted(veto)), 0.0, 0.0)
        return Decision((), min(3.0, ceiling) if ceiling is not None else None, ceiling)
