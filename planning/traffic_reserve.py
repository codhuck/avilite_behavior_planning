"""Optional low-speed approach constraints for the surveyed CARLA crossing."""

import math

from .traffic_follow import Decision, GapPolicy


def crossing_ceiling(tracks, ego_u):
    """Slow before a crossing when a vehicle lingers just outside its conflict strip."""
    for t in tracks:
        if ego_u >= t["lane"] - 3.0:
            continue
        edge = abs(t["position"]) - t["length"] / 2 - 2 * t["sigma"]
        receding = math.copysign(1, t["position"]) * t["speed"]
        if edge <= 4.5 and (t["age"] > 0 or receding < 0.5):
            return 1.8
    return None


class StagedApproach(GapPolicy):
    """Allow a short observation approach without admitting the lead for following."""

    def step(self, tracks, ego_u, speed, side):
        previous = set(self.admitted)
        decision = super().step(tracks, ego_u, speed, side)
        if previous or not decision.veto or len(self.pending) != 1:
            return decision
        candidates = [t for t in tracks if t["id"] in self.pending]
        if len(candidates) != 1:
            return decision
        t = candidates[0]
        if not (
            side * t["lane"] > 0
            and t["age"] == 0
            and t["hits"] >= 6
            and -0.12 <= t["speed"] < 0.57
            and 0 <= speed <= 3.0
            and 0 <= t["sigma"] <= 0.2
            and math.isfinite(t["position"])
        ):
            return decision
        # Stay upstream of the commitment point (-5.8 m). Keep the full
        # admission gap even after stopping. Only the parent can admit.
        gap = t["position"] - ego_u - 3.0 - t["length"] / 2 - 2 * t["sigma"]
        room = min(-8.7 - ego_u, gap - 3.5)
        if not math.isfinite(room) or room <= 0.4 * speed + speed**2 / 6:
            return decision
        cap = min(1.6, math.sqrt(1.2**2 + 6 * room) - 1.2)
        return Decision((), cap, cap) if cap >= 0.5 else decision
