"""Time-indexed contracts for accepting a computed maneuver without stopping.

The checks are a conservative constant-velocity geometric model, not a guarantee
for unobserved or arbitrarily accelerating actors. No simulator API is used here.
"""

import math
from dataclasses import dataclass

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon


def angle_difference(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def body_polygon(x: float, y: float, yaw: float, length: float, width: float) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    return Polygon(
        [
            (x + c * dx - s * dy, y + s * dx + c * dy)
            for dx, dy in (
                (length / 2, width / 2),
                (length / 2, -width / 2),
                (-length / 2, -width / 2),
                (-length / 2, width / 2),
            )
        ]
    )


@dataclass(frozen=True)
class MotionState:
    stamp: float
    x: float
    y: float
    yaw: float
    speed: float

    def __post_init__(self):
        if not np.isfinite((self.stamp, self.x, self.y, self.yaw, self.speed)).all():
            raise ValueError("Nonfinite motion state")
        if self.stamp < 0 or self.speed < 0:
            raise ValueError("Negative time or speed")


@dataclass(frozen=True)
class ActorTrack:
    identity: str
    polygon: Polygon
    vx: float
    vy: float

    def __post_init__(self):
        if (
            not self.identity
            or not isinstance(self.polygon, Polygon)
            or self.polygon.is_empty
            or not self.polygon.is_valid
            or not np.isfinite((*self.polygon.bounds, self.vx, self.vy)).all()
        ):
            raise ValueError("Invalid actor track")


@dataclass(frozen=True)
class MotionObservation:
    stamp: float
    world: str
    frame: str
    tracks: tuple[ActorTrack, ...]

    def __post_init__(self):
        object.__setattr__(self, "tracks", tuple(self.tracks))
        if (
            not math.isfinite(self.stamp)
            or self.stamp < 0
            or not self.world
            or not self.frame
            or len({t.identity for t in self.tracks}) != len(self.tracks)
        ):
            raise ValueError("Invalid observation identity or timestamp")


@dataclass(frozen=True)
class MovingPlan:
    request_id: str
    generation: int
    world: str
    frame: str
    task: str
    created: float
    accept_until: float
    samples: np.ndarray  # absolute seconds, x, y, heading, speed

    def __post_init__(self):
        a = np.array(self.samples, dtype=float, copy=True)
        if (
            a.ndim != 2
            or a.shape[1] != 5
            or not 3 <= len(a) <= 4000
            or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[:, 4] < 0)
            or not self.request_id
            or self.generation < 1
            or not self.world
            or not self.frame
            or not self.task
            or not np.isfinite((self.created, self.accept_until)).all()
            or self.created < 0
            or self.created > a[0, 0]
            or not a[0, 0] <= self.accept_until < a[-1, 0]
        ):
            raise ValueError("Invalid timed maneuver")
        a.flags.writeable = False
        object.__setattr__(self, "samples", a)

    def at(self, stamp: float) -> MotionState:
        if not self.samples[0, 0] <= stamp <= self.samples[-1, 0]:
            raise ValueError("No extrapolation of timed maneuver")
        a = self.samples
        return MotionState(
            stamp,
            *[
                float(np.interp(stamp, a[:, 0], values))
                for values in (a[:, 1], a[:, 2], np.unwrap(a[:, 3]), a[:, 4])
            ],
        )

    def tail(self, stamp: float) -> np.ndarray:
        state = self.at(stamp)
        return np.vstack(
            (
                [stamp, state.x, state.y, state.yaw, state.speed],
                self.samples[self.samples[:, 0] > stamp],
            )
        )

    def to_dict(self) -> dict:
        return dict(
            request_id=self.request_id,
            generation=self.generation,
            world=self.world,
            frame=self.frame,
            task=self.task,
            created=self.created,
            accept_until=self.accept_until,
            samples=self.samples.tolist(),
        )


@dataclass(frozen=True)
class HandoverLimits:
    length: float = 4.5
    width: float = 1.8
    position_error: float = 0.6
    heading_error: float = 0.15
    speed_error: float = 1.0
    observation_age: float = 0.15
    maximum_speed: float = 15.0
    acceleration: float = 4.5
    curvature: float = 0.18
    lateral_acceleration: float = 4.5
    clearance: float = 0.2
    sample_interval: float = 0.12
    minimum_horizon: float = 0.3

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in self.__dict__.values()):
            raise ValueError("Handover limits must be finite and positive")


@dataclass(frozen=True)
class HandoverCheck:
    accepted: bool
    reason: str
    conflict: str | None = None


def check_handover(
    plan: MovingPlan,
    state: MotionState,
    observation: MotionObservation | None,
    drivable: Polygon,
    *,
    request_id,
    generation,
    world,
    frame="map",
    limits=HandoverLimits(),
    continuing: bool = False,
) -> HandoverCheck:
    """Validate identity, current tracking tube, dynamics and swept occupancy.

    A late plan cannot be made fresh by retimestamping or picking the nearest
    spatial point. ``continuing`` skips only the initial acceptance deadline.
    """

    def reject(reason, conflict=None):
        return HandoverCheck(False, reason, conflict)

    if (plan.request_id, plan.generation, plan.world, plan.frame) != (
        request_id,
        generation,
        world,
        frame,
    ):
        return reject("identity")
    if observation is None:
        return reject("unknown_observation")
    if (observation.world, observation.frame) != (world, frame):
        return reject("observation_identity")
    age = state.stamp - observation.stamp
    if age < -1e-8 or age > limits.observation_age:
        return reject("observation_age")
    a = plan.samples
    if state.stamp < a[0, 0] or a[-1, 0] - state.stamp < limits.minimum_horizon:
        return reject("time_support")
    if not continuing and state.stamp > plan.accept_until:
        return reject("missed_window")
    if drivable is None or drivable.is_empty or not drivable.is_valid:
        return reject("unknown_drivable")
    expected = plan.at(state.stamp)
    if math.hypot(expected.x - state.x, expected.y - state.y) > limits.position_error:
        return reject("position_discontinuity")
    if abs(angle_difference(expected.yaw, state.yaw)) > limits.heading_error:
        return reject("heading_discontinuity")
    if abs(expected.speed - state.speed) > limits.speed_error:
        return reject("speed_discontinuity")
    tail = plan.tail(state.stamp)
    dt = np.diff(tail[:, 0])
    if np.any(dt > limits.sample_interval + 1e-6):
        return reject("undersampled")
    if np.max(tail[:, 4]) > limits.maximum_speed:
        return reject("speed_limit")
    ds = np.linalg.norm(np.diff(tail[:, 1:3], axis=0), axis=1)
    speed = (tail[:-1, 4] + tail[1:, 4]) / 2
    # Detect teleports even if a forged result reports low speed.
    if np.any(abs(ds - speed * dt) > 0.03 + 0.06 * speed * dt):
        return reject("kinematic_inconsistency")
    headings = np.unwrap(tail[:, 3])
    delta_yaw = np.diff(headings)
    if np.any(abs(delta_yaw) > limits.curvature * ds + 0.005):
        return reject("curvature")
    if np.any(abs(delta_yaw / dt) * speed > limits.lateral_acceleration):
        return reject("lateral_acceleration")
    if np.any(abs(np.diff(tail[:, 4]) / dt) > limits.acceleration):
        return reject("acceleration")
    moving = ds > 0.01
    segment_heading = np.arctan2(np.diff(tail[:, 2]), np.diff(tail[:, 1]))
    direction_error = np.arctan2(
        np.sin(segment_heading - (headings[:-1] + headings[1:]) / 2),
        np.cos(segment_heading - (headings[:-1] + headings[1:]) / 2),
    )
    if np.any(abs(direction_error[moving]) > 0.12):
        return reject("direction_inconsistency")
    polygons = [body_polygon(*p[1:4], limits.length, limits.width) for p in tail]
    # Include the measured pose, not just the expected reference pose.
    polygons[0] = (
        polygons[0]
        .union(body_polygon(state.x, state.y, state.yaw, limits.length, limits.width))
        .convex_hull
    )
    radius = math.hypot(limits.length, limits.width) / 2
    for i, (p, q) in enumerate(zip(polygons, polygons[1:])):
        # Rotation arc lies inside this buffered convex sweep for each interval.
        margin = limits.clearance + radius * (1 - math.cos(delta_yaw[i] / 2))
        swept = p.union(q).convex_hull.buffer(margin)
        if not drivable.covers(swept):
            return reject("boundary")
        t0, t1 = tail[i, 0] - observation.stamp, tail[i + 1, 0] - observation.stamp
        for track in observation.tracks:
            p0 = translate(track.polygon, track.vx * t0, track.vy * t0)
            p1 = translate(track.polygon, track.vx * t1, track.vy * t1)
            if swept.intersects(p0.union(p1).convex_hull):
                return reject("predicted_conflict", track.identity)
    return HandoverCheck(True, "accepted")


def solve_lane_request(request: dict) -> tuple[MovingPlan | None, dict]:
    """Finite quintic lane-transition search for a straight surveyed corridor.

    Effort changes actual candidate enumeration. This is a geometric research
    skill, not an MPC or a learned policy. Absolute timing is never shifted.
    """
    from shapely import wkt

    state = MotionState(**request["state"])
    limits = HandoverLimits(**request.get("limits", {}))
    observation = MotionObservation(
        state.stamp,
        request["world"],
        request["frame"],
        tuple(
            ActorTrack(p["identity"], wkt.loads(p["polygon"]), p["vx"], p["vy"])
            for p in request["tracks"]
        ),
    )
    drivable = wkt.loads(request["drivable"])
    if request["effort"] not in {"coarse", "full"}:
        raise ValueError("Unknown effort")
    if not 1 <= state.speed <= limits.maximum_speed or abs(state.yaw) > 0.03:
        return None, dict(reason="unsupported_initiation", candidates=0)
    lead = float(request["lead_seconds"])
    finish_x = float(request["finish_x"])
    commit_x = float(request["commit_x"])
    target_y = float(request["target_y"])
    if not np.isfinite((lead, finish_x, commit_x, target_y)).all() or not 0.3 <= lead <= 5:
        raise ValueError("Invalid maneuver geometry")
    durations = (3.0, 4.5) if request["effort"] == "coarse" else tuple(np.linspace(2.5, 6, 15))
    attempted, reasons = 0, {}
    best, score = None, math.inf
    for duration in durations:
        onset = state.x + state.speed * lead
        end = onset + state.speed * duration
        if end > commit_x or finish_x <= end + 3:
            continue
        horizon = (finish_x - state.x) / state.speed
        if horizon > 35:
            continue
        t = np.linspace(0, horizon, math.ceil(horizon / 0.1) + 1)
        u = np.clip((t - lead) / duration, 0, 1)
        dy = target_y - state.y
        y = state.y + dy * (10 * u**3 - 15 * u**4 + 6 * u**5)
        yd = dy * (30 * u**2 - 60 * u**3 + 30 * u**4) / duration
        samples = np.column_stack(
            (
                state.stamp + t,
                state.x + state.speed * t,
                y,
                np.arctan2(yd, state.speed),
                np.hypot(state.speed, yd),
            )
        )
        plan = MovingPlan(
            request["request_id"],
            request["generation"],
            request["world"],
            request["frame"],
            request["task"],
            state.stamp,
            state.stamp + lead - 0.15,
            samples,
        )
        check = check_handover(
            plan,
            state,
            observation,
            drivable,
            request_id=plan.request_id,
            generation=plan.generation,
            world=plan.world,
            frame=plan.frame,
            limits=limits,
        )
        attempted += 1
        if not check.accepted:
            reasons[check.reason] = reasons.get(check.reason, 0) + 1
            continue
        # Prefer lower lateral acceleration among feasible candidates.
        lateral_cost = float(np.max(abs(np.gradient(yd, t))))
        if lateral_cost < score:
            best, score = plan, lateral_cost
    return best, dict(
        reason="ready" if best else "no_valid_maneuver", candidates=attempted, rejected=reasons
    )
