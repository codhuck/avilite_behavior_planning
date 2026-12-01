"""Independent stop-line monitor; no planner state or settings are imported."""

import math


class StopDwellAudit:
    """Accumulate continuous stopped intervals in the approach zone.

    Credit survives departure toward the line, but not retreat out of the zone.
    Each forward passage consumes it. Both endpoint speeds and measured movement
    must satisfy the contract; an initial stopped frame earns no elapsed time.
    This is a sampled trajectory check, not a legal interpretation of STOP rules.
    """

    def __init__(self, requirements, positions):
        if {r.id for r in requirements} != set(positions):
            raise ValueError("STOP requirements must match mapped stop lines")
        self.requirements = requirements
        self.positions = positions
        self.dwell = {r.id: 0.0 for r in requirements}
        self.longest = dict(self.dwell)
        self.qualified = set()
        self.previous = None

    def update(self, time, ego, front):
        previous, self.previous = self.previous, (time, dict(ego), front)
        if previous is None:
            return []
        old_time, old_ego, old_front = previous
        dt = time - old_time
        if dt <= 0:
            raise ValueError("STOP audit requires increasing timestamps")
        measured_speed = math.hypot(ego["x"] - old_ego["x"], ego["y"] - old_ego["y"]) / dt
        events = []
        for rule in self.requirements:
            identifier, line = rule.id, self.positions[rule.id]
            start = line - rule.approach_distance
            if old_front < line <= front:
                crossing_time = old_time + dt * (line - old_front) / (front - old_front)
                events.append(
                    dict(
                        kind="stop_sign_passage",
                        time=crossing_time,
                        object_id=identifier,
                        passed=identifier in self.qualified,
                        dwell_seconds=self.longest[identifier],
                        required_seconds=rule.hold_seconds,
                        line_s=line,
                    )
                )
                self.dwell[identifier] = 0.0
                self.longest[identifier] = 0.0
                self.qualified.discard(identifier)
                continue
            in_zone = start <= old_front < line and start <= front < line
            stopped = (
                max(abs(ego["speed"]), abs(old_ego["speed"]), measured_speed)
                <= rule.max_speed + 1e-9
            )
            if front < start or front >= line:
                self.dwell[identifier] = 0.0
                self.longest[identifier] = 0.0
                self.qualified.discard(identifier)
            elif in_zone and stopped:
                self.dwell[identifier] += dt
                self.longest[identifier] = max(self.longest[identifier], self.dwell[identifier])
                if self.dwell[identifier] + 1e-9 >= rule.hold_seconds:
                    self.qualified.add(identifier)
            else:
                self.dwell[identifier] = 0.0
        return events
