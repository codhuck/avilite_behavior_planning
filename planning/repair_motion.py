"""Finite surveyed skills and whole-continuation checks for plan repair.

All routes share a destination. Geometry is intentionally explicit: two lanes,
three right exits and a connecting road. Forecasts use observed constant velocity.
This module is not an arbitrary urban route planner or a safety proof.
"""

import math

import numpy as np
import shapely
from shapely.geometry import LineString

from .moving_handover import HandoverLimits, MovingPlan, check_handover
from .plan_repair import BehaviorPlan, CheckStatus, CompilationConflict, RepairConflict


def route_points(plan):
    if plan.departure + 25 > plan.return_end - 30:
        raise CompilationConflict("Overlapping lane transitions", 2)
    if plan.return_end + 6 > plan.exit_x - 18:
        raise CompilationConflict("Return leaves no approach to exit", 3)
    x = np.arange(0, plan.exit_x - 18, 0.25)
    x = np.append(x, plan.exit_x - 18)

    def smooth(u):
        u = np.clip(u, 0, 1)
        return 10 * u**3 - 15 * u**4 + 6 * u**5

    y = 3.5 * (smooth((x - plan.departure) / 25) - smooth((x - (plan.return_end - 30)) / 30))
    first = np.column_stack((x, y))
    a = np.linspace(math.pi / 2, 0, 115)
    right = np.column_stack((plan.exit_x - 18 + 18 * np.cos(a), -18 + 18 * np.sin(a)))
    down = np.column_stack((np.full(137, plan.exit_x), np.linspace(-18, -52, 137)))
    a = np.linspace(math.pi, 1.5 * math.pi, 115)
    east = np.column_stack((plan.exit_x + 18 + 18 * np.cos(a), -52 + 18 * np.sin(a)))
    end = np.column_stack(
        (
            np.linspace(
                plan.exit_x + 18, plan.goal[0], math.ceil((plan.goal[0] - plan.exit_x - 18) * 4) + 1
            ),
            np.full(math.ceil((plan.goal[0] - plan.exit_x - 18) * 4) + 1, -70.0),
        )
    )
    return np.vstack((first, right[1:], down[1:], east[1:], end[1:]))


def road_geometry(bus_x=75.0):
    main = LineString([(-10, 1.75), (bus_x + 235, 1.75)]).buffer(3.8, cap_style=2)
    branches = [
        LineString(route_points(BehaviorPlan(0, (1, 2, 0, r), bus_x))).buffer(2.5, cap_style=3)
        for r in range(3)
    ]
    # The destination is a stopping target on a continuing road, not a road end
    # flush with the vehicle center. Retain a ten-metre overrun corridor.
    terminal = LineString([(bus_x + 220, -70), (bus_x + 260, -70)]).buffer(2.5, cap_style=2)
    return shapely.union_all([main, terminal, *branches])


def build_motion(
    behavior,
    state,
    *,
    request_id="initial",
    generation=1,
    world="plan-repair",
    frame="map",
    prefix=None,
    accept_until=None,
):
    """Compile parameters from a measured/predicted anchor with bounded speed.

    Retained skill parameters remain unchanged; downstream timing is recomputed.
    A provided committed prefix is copied, not retimestamped or regenerated.
    """
    points = route_points(behavior)
    nearest = int(np.argmin(np.linalg.norm(points - [state.x, state.y], axis=1)))
    offset = np.linalg.norm(points[nearest] - [state.x, state.y])
    if state.speed < 0.05 and offset <= 3.5:
        # A stopped recovery may reconnect from the measured braking endpoint.
        # This is explicit new geometry, subsequently checked like every proposal.
        target = min(nearest + 40, len(points) - 2)
        end = points[target]
        tangent = points[target + 1] - end
        tangent /= np.linalg.norm(tangent)
        length = max(1.0, np.linalg.norm(end - [state.x, state.y]))
        u = np.linspace(0.0, 1.0, 41)[:, None]
        start = np.array([state.x, state.y])
        heading = np.array([math.cos(state.yaw), math.sin(state.yaw)])
        connector = (
            (2 * u**3 - 3 * u**2 + 1) * start
            + (u**3 - 2 * u**2 + u) * length * heading
            + (-2 * u**3 + 3 * u**2) * end
            + (u**3 - u**2) * length * tangent
        )
        points = np.vstack((connector, points[target + 1 :]))
        nearest = 0
    elif offset > 0.3:
        raise ValueError("Changed geometry disagrees with committed anchor")
    points = np.vstack(([state.x, state.y], points[nearest + 1 :]))
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-5]
    points = points[keep]
    if len(points) < 5:
        raise ValueError("No remaining geometric continuation")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    dx, dy = np.gradient(points[:, 0], distance), np.gradient(points[:, 1], distance)
    yaw = np.unwrap(np.arctan2(dy, dx))
    if abs(math.atan2(math.sin(yaw[0] - state.yaw), math.cos(yaw[0] - state.yaw))) > 0.1:
        raise ValueError(
            f"Changed heading disagrees with committed anchor: path={yaw[0]:.4f}, state={state}"
        )
    yaw[0] = state.yaw
    curvature = np.abs(np.gradient(yaw, distance))
    velocity = np.minimum(behavior.speed, np.sqrt(2.5 / np.maximum(curvature, 1e-6)))
    # A gentle final approach avoids relying on ideal 1.5 m/s² braking down to
    # zero speed. The same profile is used by every policy and both backends.
    remaining = distance[-1] - distance
    near_goal = remaining <= 4.0
    velocity[near_goal] = np.minimum(velocity[near_goal], np.sqrt(remaining[near_goal]))
    velocity[-1] = 0.0
    ds = np.diff(distance)
    # Braking reachability and forward acceleration bounds in path coordinates.
    for i in range(len(velocity) - 2, -1, -1):
        velocity[i] = min(velocity[i], math.sqrt(velocity[i + 1] ** 2 + 3 * ds[i]))
    velocity[0] = state.speed
    for i in range(1, len(velocity)):
        lower = math.sqrt(max(0.0, velocity[i - 1] ** 2 - 3 * ds[i - 1]))
        acceleration = 0.5 if state.speed < 0.05 else 1.5
        upper = math.sqrt(velocity[i - 1] ** 2 + 2 * acceleration * ds[i - 1])
        velocity[i] = np.clip(velocity[i], lower, upper)
    if velocity[-1] > 0.1:
        raise ValueError("Insufficient stopping distance at goal")
    times = (
        state.stamp + np.r_[0.0, np.cumsum(2 * ds / np.maximum(velocity[:-1] + velocity[1:], 0.05))]
    )
    grid = np.linspace(times[0], times[-1], math.ceil((times[-1] - times[0]) / 0.08) + 1)
    a = np.column_stack(
        (grid, *[np.interp(grid, times, q) for q in (points[:, 0], points[:, 1], yaw, velocity)])
    )
    a = np.vstack((a, [a[-1, 0] + 0.08, *a[-1, 1:]], [a[-1, 0] + 0.16, *a[-1, 1:]]))
    created = state.stamp
    if prefix is not None:
        prefix = np.asarray(prefix)
        if not np.allclose(prefix[-1], a[0], atol=1e-7):
            raise ValueError("Discontinuous committed prefix")
        a = np.vstack((prefix[:-1], a))
        created = float(a[0, 0])
    return MovingPlan(
        request_id,
        generation,
        world,
        frame,
        "behavior_repair",
        created,
        created + 0.15 if accept_until is None else accept_until,
        a,
    )


def compile_repair(request, behavior):
    now, anchor = request.state.stamp, request.anchor
    a = request.active.tail(now)
    prefix = np.vstack(
        (a[a[:, 0] < anchor.stamp], [anchor.stamp, anchor.x, anchor.y, anchor.yaw, anchor.speed])
    )
    return build_motion(
        behavior,
        anchor,
        request_id=request.request_id,
        generation=request.generation,
        world=request.active.world,
        frame=request.active.frame,
        prefix=prefix,
        accept_until=anchor.stamp - 0.05,
    )


def action_at(behavior, x, y):
    if x >= behavior.exit_x - 18 or y < -2:
        return 3
    if x >= behavior.return_end - 30:
        return 2
    return 0 if x < behavior.departure + 25 else 1


def geometric_check(
    motion, behavior, observation, drivable, *, now=None, limits=HandoverLimits(), horizon=None
):
    """Vectorized swept footprint test, used for bounded candidate search.

    The runtime additionally uses check_handover for identity, dynamics and
    measured-pose continuity. Actor polygons are conservatively enclosed in
    their bounding rectangles; forecasts have no access to scenario schedules.
    """
    now = motion.samples[0, 0] if now is None else now
    if observation is None or not -1e-8 <= now - observation.stamp <= limits.observation_age:
        return RepairConflict(CheckStatus.UNKNOWN, "stale_or_missing_observation")
    if (observation.world, observation.frame) != (motion.world, motion.frame):
        return RepairConflict(CheckStatus.UNKNOWN, "observation_identity")
    a = motion.tail(now)
    if horizon is not None:
        a = a[a[:, 0] <= now + horizon]
    if len(a) < 2:
        return RepairConflict(CheckStatus.UNKNOWN, "insufficient_horizon")
    corners = np.array(
        [
            [limits.length / 2, limits.width / 2],
            [limits.length / 2, -limits.width / 2],
            [-limits.length / 2, -limits.width / 2],
            [-limits.length / 2, limits.width / 2],
        ]
    )
    c, s = np.cos(a[:, 3]), np.sin(a[:, 3])
    x = a[:, 1, None] + c[:, None] * corners[:, 0] - s[:, None] * corners[:, 1]
    y = a[:, 2, None] + s[:, None] * corners[:, 0] + c[:, None] * corners[:, 1]
    vertices = np.stack((x, y), axis=2)
    sweeps = shapely.convex_hull(
        shapely.multipoints(np.concatenate((vertices[:-1], vertices[1:]), axis=1))
    )
    rotation = np.abs(np.diff(np.unwrap(a[:, 3])))
    sweeps = shapely.buffer(
        sweeps,
        limits.clearance + math.hypot(limits.length, limits.width) / 2 * (1 - np.cos(rotation / 2)),
    )
    bad = np.flatnonzero(~shapely.covers(drivable, sweeps))
    first = int(bad[0]) if len(bad) else len(a)
    reason, actor = "boundary", None
    for track in observation.tracks:
        x0, y0, x1, y1 = track.polygon.bounds
        t = a[:, 0] - observation.stamp
        dx, dy = t * track.vx, t * track.vy
        occupied = shapely.box(
            np.minimum(dx[:-1], dx[1:]) + x0,
            np.minimum(dy[:-1], dy[1:]) + y0,
            np.maximum(dx[:-1], dx[1:]) + x1,
            np.maximum(dy[:-1], dy[1:]) + y1,
        )
        bad = np.flatnonzero(shapely.intersects(sweeps, occupied))
        if len(bad) and bad[0] < first:
            first, reason, actor = int(bad[0]), "predicted_conflict", track.identity
    if first < len(a):
        return RepairConflict(
            CheckStatus.CONFLICT,
            reason,
            action_at(behavior, *a[first, 1:3]),
            actor,
            float(a[first, 0]),
        )
    return RepairConflict(CheckStatus.ACCEPTED, "checked")


def validate_install(
    request,
    behavior,
    motion,
    state,
    observation,
    drivable,
    *,
    current_version,
    current_generation,
    limits=HandoverLimits(),
):
    if current_version != request.behavior.version or current_generation != request.generation:
        return RepairConflict(CheckStatus.CONFLICT, "superseded_request")
    if behavior.version != current_version + 1:
        return RepairConflict(CheckStatus.CONFLICT, "wrong_plan_version")
    check = check_handover(
        motion,
        state,
        observation,
        drivable,
        request_id=request.request_id,
        generation=request.generation,
        world=request.active.world,
        frame=request.active.frame,
        limits=limits,
    )
    if not check.accepted:
        status = (
            CheckStatus.UNKNOWN
            if check.reason.startswith(("unknown", "observation"))
            else CheckStatus.CONFLICT
        )
        return RepairConflict(status, check.reason, actor=check.conflict)
    return geometric_check(motion, behavior, observation, drivable, now=state.stamp, limits=limits)
