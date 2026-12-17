"""Control-rate stopping reserve for a single straight BasicSim crossing."""

from dataclasses import replace
from math import isfinite, sin

from .crossing_reserve import needs_reserve


class CrossingProbe:
    """Keep braking until the track clears the crossing or retreats consistently."""

    def __init__(self):
        self.last = self.retreat = self.track = None
        self.hold = False
        self.risk = False
        self.events = []

    def observe(self, ego, walker, now, observed):
        age = now - observed
        if (
            not all(
                isfinite(v)
                for v in (
                    age,
                    walker.velocity,
                    walker.x,
                    walker.y,
                    walker.theta,
                    ego.velocity,
                    ego.x,
                    ego.y,
                )
            )
            or not 0 <= age <= 0.1
            or (self.last is not None and observed < self.last)
            or (self.track is not None and walker.agent_id != self.track)
        ):
            self.hold = True
            self.retreat = None
            return
        self.track = walker.agent_id
        if self.last is not None and observed - self.last > 0.1 + 1e-8:
            self.retreat = None
        self.last = observed
        if walker.y <= -2 or walker.x < ego.x - 1:
            self.track = None
            self.hold = False
            self.retreat = None
            return
        # Only a sustained outward track outside the priority region can cancel
        # a voluntary hold. The tree independently enforces right of way.
        if walker.y >= 6.4 and walker.velocity * sin(walker.theta) > 0.2:
            if self.retreat is None:
                self.retreat = observed
            if observed - self.retreat >= 0.5 - 1e-8:
                self.hold = self.risk = False
                return
        else:
            self.retreat = None
        if walker.y < 6.4 or self.hold:
            return
        # Control runs every 50 ms. The extra 50 ms covers integration and
        # command handoff. Keep the same braking and clearance assumptions.
        v = max(0.0, ego.velocity)
        gap = walker.x - ego.x - (ego.length + walker.width) / 2
        self.risk = self.risk or needs_reserve(ego, walker, age)
        self.hold = bool(self.risk and gap <= v * (0.1 + age) + v**2 / 6 + 0.5)

    def filter(self, ex, command):
        pm = ex.pm
        tracks = [a for a in pm.agent_vehicles if a.agent_type.name == "PEDESTRIAN"]
        if len(tracks) == 1:
            self.observe(pm.ego_vehicle, tracks[0], ex.elapsed_sim_time, pm.behavior_observed_at)
        elif self.track is not None or tracks:
            self.hold = True
            self.retreat = None
        if not self.events or self.events[-1]["hold"] != self.hold:
            self.events.append(dict(hold=self.hold, time=ex.elapsed_sim_time, x=pm.ego_vehicle.x))
        if self.hold and command is not None and not ex.motion_holds:
            return replace(command, acceleration=min(command.acceleration, -3.0))
        return command
