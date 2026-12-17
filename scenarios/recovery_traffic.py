"""Causal longitudinal drivers for the mixed two-lane benchmark."""

from collections import deque
from dataclasses import replace
from hashlib import sha256
from math import sqrt

from .recovery_study import DT, Track

PROFILES = ("script", "responsive", "following")


def clearance(a, b, old_a, old_b):
    """Swept rectangle clearance for a background pair."""
    x0, x1 = old_a.x - old_b.x, a.x - b.x
    y0, y1 = old_a.y - old_b.y, a.y - b.y
    ped = a.pedestrian or b.pedestrian
    return max(
        min(x0, x1) - (2.65 if ped else 4.5),
        -max(x0, x1) - (2.65 if ped else 4.5),
        min(y0, y1) - (1.25 if ped else 1.84),
        -max(y0, y1) - (1.25 if ped else 1.84),
    )


class Traffic:
    """Advance all agents from one snapshot. Positions never depend on the selected mode."""

    def __init__(self, trial, profile):
        if profile not in PROFILES[1:] or trial.family != "mixed":
            raise ValueError("Reactive traffic requires the mixed scenario")
        self.trial = trial
        self.family, self.seed = trial.family, trial.seed
        self.profile = profile
        self.speed = trial.speed
        self.current = trial.traffic(0.0)
        if profile == "following":
            self.current += (Track("follower", -24.0 - trial.lag * 0.25, 0.0, trial.speed + 1.0),)
        self.desired = {o.key: o.vx for o in self.current}
        self.delay = 6 + trial.seed % 7
        self.history = deque(maxlen=self.delay + 1)
        self.inputs = []
        self.tick = 0
        self.reactions = 0
        self.max_brake = 0.0
        self.min_gap = 1000.0
        self.digest = sha256()
        self.digest.update(repr(self.current).encode())

    def traffic(self, t):
        if abs(t - self.tick * DT) > 1e-6:
            raise ValueError("Traffic may only be read at its current tick")
        return self.current

    def respond(self, current, observed, ego):
        # All distances and relative speeds use the same delayed frame.
        car = next(o for o in observed if o.key == current.key)
        target = self.desired[car.key]
        limit = target
        cause = None
        for other in (*observed, ego):
            dx = other.x - car.x
            if dx <= 0:
                continue
            if other.pedestrian:
                # Only an observed crossing can change a driver's speed.
                if not other.vy or other.y > car.y + 1.7 or other.y + 3.0 * other.vy < car.y - 1.7:
                    continue
                if other.y < car.y - 1.7 and dx + 4 < car.vx * ((car.y - 1.7 - other.y) / other.vy):
                    continue
            elif abs(car.y - other.y) > 2.0 and abs(car.y - other.y - 0.65 * other.vy) > 2.0:
                continue
            distance = max(0.0, dx - 6.5)
            # Maintain time headway and enough room to brake behind a slower car.
            cap = min(
                sqrt(other.vx**2 + 8.0 * distance), other.vx + 0.58 * (distance - 1.5 * car.vx)
            )
            if cap < limit:
                limit = max(0.0, cap)
                cause = other.key
        # A driver approaching a slowing vehicle near a queue can ease off
        # before lateral overlap. No planned maneuver or future position is used.
        if car.key == "rear" and 0 < ego.x - car.x < 45 and abs(ego.y - car.y) > 2.0:
            if (
                any(
                    not o.pedestrian
                    and abs(o.y - ego.y) < 1.8
                    and 0 < o.x - ego.x < 32
                    and o.vx < ego.vx - 2.0
                    for o in observed
                )
                and ego.vx < self.speed - 0.8
            ):
                if limit > target - 2.5:
                    limit = target - 2.5
                    cause = "ego"
        accel = max(-6.0, min(2.0, 1.4 * (limit - car.vx)))
        if cause == "ego" and accel < 0:
            self.reactions += 1
        self.max_brake = max(self.max_brake, -accel)
        v = max(0.0, current.vx + DT * accel)
        return replace(current, x=current.x + DT * (current.vx + v) / 2, vx=v)

    def advance(self, scene):
        if scene.tracks != self.traffic(scene.stamp):
            raise ValueError("Inconsistent input tracks")
        self.inputs.append((scene.x, scene.y, scene.v, scene.vy))
        self.history.append((self.current, Track("ego", *self.inputs[-1])))
        self.tick += 1
        nominal = self.trial.traffic(self.tick * DT)
        old = self.current
        # The braking lead and crossing walker remain the same external events.
        self.current = tuple(
            self.respond(o, *self.history[0]) if o.key in ("rear", "follower") else nominal[i]
            for i, o in enumerate(old)
        )
        for i, a in enumerate(self.current):
            for j in range(i):
                self.min_gap = min(self.min_gap, clearance(a, self.current[j], old[i], old[j]))
        self.digest.update(repr(self.current).encode())

    def metrics(self):
        return dict(
            response_updates=self.reactions,
            background_brake=self.max_brake,
            background_gap=self.min_gap,
            realized_sha=self.digest.hexdigest(),
        )
