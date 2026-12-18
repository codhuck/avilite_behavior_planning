"""Acceleration tracking for a forward-driving physical vehicle.

Pedal gains are vehicle-specific. Feedback corrects model error; it does not
turn acceleration limits into a guarantee on measured motion or contacts.
"""

import math
from dataclasses import dataclass


def clip(value, lower, upper):
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class Pedals:
    throttle: float
    brake: float
    requested_acceleration: float
    measured_acceleration: float


class AccelerationTracker:
    """Feedforward plus bounded feedback, without simultaneous gas and brake.

    Default gains are for the CARLA Audi A2. A stop request clears stored
    throttle. Emergency requests bypass the positive-acceleration slew limit.
    The caller retains the responsibility for selecting a safe speed profile.
    """

    def __init__(self):
        self.previous_speed = None
        self.integral = 0.0
        self.request = 0.0

    def update(self, requested, speed, dt):
        if not all(math.isfinite(x) for x in (requested, speed, dt)) or not 0 < dt <= 0.2:
            raise ValueError("Finite acceleration/speed and a timestep in (0, 0.2] required")
        if speed < 0:
            raise ValueError("Forward speed magnitude required")
        measured = 0.0 if self.previous_speed is None else (speed - self.previous_speed) / dt
        self.previous_speed = speed
        # Release braking immediately when a new positive request arrives, but
        # do not jump from standstill to full throttle.
        desired = min(requested, max(0.0, self.request) + 1.5 * dt) if requested > 0 else requested
        if desired * self.request <= 0:
            self.integral = 0.0
        self.request = desired
        if speed < 0.08 and desired <= 0:
            self.integral = 0.0
            return Pedals(0.0, 0.15, desired, measured)
        error = desired - measured
        integral_gain = 0.10 if desired > 0 else 0.008
        proportional_gain = 0.025 if desired > 0 else 0.005
        candidate = clip(self.integral + integral_gain * error * dt, -0.2, 0.65)
        feedforward = 0.06 + 0.075 * desired if desired > 0 else desired / 45.0
        effort = feedforward + proportional_gain * error + candidate
        # Limit driveline breakaway torque while barely moving. Calibration
        # uses physical Audi A2 launches, not a change to simulator friction.
        launch_limit = 0.35 if speed < 0.3 else 1.0
        lower, upper = (0.0, launch_limit) if desired > 0 else (-1.0, 0.0)
        limited = clip(effort, lower, upper)
        if limited == effort or (effort > upper and error < 0) or (effort < lower and error > 0):
            self.integral = candidate
        # In the Audi A2 low-speed regime, tiny service-brake pulses can
        # trigger wheel locking. Coast for gentle deceleration instead;
        # keep urgent braking and the standstill hold above unchanged.
        if speed < 2.0 and -2.0 < desired <= 0:
            self.integral = 0.0
            return Pedals(0.0, 0.0, desired, measured)
        return Pedals(max(0.0, limited), max(0.0, -limited), desired, measured)


class TownAudiTracker:
    """Pedals for the Town10 Audi A2 with explicit gear selection at 10 Hz."""

    # Approximate deceleration over the 100 ms shift with the brake engaged.
    # The engine term scales with road speed, the pedal term with brake input.
    _SHIFT_DRAG_PER_MPS = 1.25
    _SHIFT_BRAKE_GAIN = 4.0
    _TOWN_BRAKING_LIMIT = 4.0

    def __init__(self):
        self.previous_speed = None
        self.gear = 3

    def update(self, requested, speed, dt):
        if (
            not all(math.isfinite(x) for x in (requested, speed, dt))
            or speed < 0
            or not 0 < dt <= 0.2
        ):
            raise ValueError("Invalid town actuation sample")
        measured = 0 if self.previous_speed is None else (speed - self.previous_speed) / dt
        self.previous_speed = speed
        # Automatic downshifts trigger large engine braking at the approach.
        # Stage the changes at low speed and use engine drag for the final roll.
        if requested <= 0:
            previous_gear = self.gear
            if speed < 1.3:
                self.gear = 1
            elif speed < 2.5:
                self.gear = 2
            if speed < 0.36:
                brake = 0.15
            elif speed < 1.7 and requested > -3.9:
                brake = 0
            else:
                brake = clip((-requested - 0.34 * speed) / 9.0, 0, 1)
                if previous_gear == 3 and self.gear == 2 and math.isclose(dt, 0.1):
                    # Reserve room for engine braking only on the shift tick.
                    # Keep the planner request intact and never add pedal input.
                    budget = max(self._TOWN_BRAKING_LIMIT, -requested)
                    headroom = budget - self._SHIFT_DRAG_PER_MPS * speed
                    brake = min(brake, max(0.0, headroom / self._SHIFT_BRAKE_GAIN))
            return Pedals(0, brake, requested, measured)
        if speed < 0.12 or speed >= 2.8:
            self.gear = 3
        elif self.gear == 1:
            # Unload the drivetrain during the low-speed upshift.
            self.gear = 2
            return Pedals(0, 0, requested, measured)
        effort = 0.13 + 0.05 * speed + 0.22 * requested + 0.045 * (requested - measured)
        return Pedals(clip(effort, 0, 0.72), 0, requested, measured)
