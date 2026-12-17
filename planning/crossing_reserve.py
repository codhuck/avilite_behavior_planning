"""Experimental stopping reserve on a straight approach to a single crosswalk."""

from dataclasses import replace
from math import isfinite


def needs_reserve(ego, walker, age):
    """Check whether one more decision interval could use up the braking distance.

    Coordinates are in the crossing fixture's road frame. The walker approaches
    from positive y. Use a possible acceleration, not the scripted future.
    """
    distance = walker.x - ego.x
    lateral = walker.y - ego.y - (ego.width + walker.length) / 2
    if (
        not all(isfinite(v) for v in (age, distance, lateral, ego.velocity, walker.velocity))
        or age < 0
    ):
        return True
    footprint = (ego.length + walker.width) / 2
    if distance < -footprint:
        return False
    speed = max(0.0, ego.velocity)
    # At most five 50 ms ticks between decisions. Leave a 0.5 m buffer
    # in addition to braking under the fixture's 3 m/s^2 deceleration.
    stop = speed * (0.25 + age) + speed**2 / 6 + 0.5
    if distance - footprint > stop:
        return False
    clear_time = (distance + footprint) / max(0.1, speed) + age
    v = max(0.0, walker.velocity)
    ramp = min(clear_time, max(0.0, 4 - v) / 3.0)
    reach = v * clear_time + 3 * ramp * (clear_time - 0.5 * ramp)
    return reach >= lateral


class CrossingReserve:
    """Supervise one frozen request until a visible approaching walker enters the lane."""

    def __init__(self, policy, perception):
        self.policy = policy
        self.pm = perception
        self.protected = set()
        self.first_hold = None

    def choose(self, context, assessments, committed=None):
        if (
            context.fresh()
            and context.approaching
            and not (
                context.yield_required
                or context.blocked
                or context.parking_requested
                or committed is not None
            )
        ):
            for actor in self.pm.agent_vehicles:
                if actor.agent_type.name != "PEDESTRIAN" or actor.y < 6.4:
                    continue
                if actor.agent_id in self.protected or needs_reserve(
                    self.pm.ego_vehicle, actor, context.stamp - context.observed_at
                ):
                    self.protected.add(actor.agent_id)
                    if self.first_hold is None:
                        self.first_hold = context.stamp
                    context = replace(context, yield_required=True)
                    break
        return self.policy.choose(context, assessments, committed)
