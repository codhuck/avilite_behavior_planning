"""Apply one local correction in the synchronous BasicSim crossing fixture."""

from math import isfinite

import numpy as np
from shapely.geometry import LineString

from ..execution.switch_task import stack_boundary
from ..planning.behavior_policy import BehaviorAction
from ..planning.motion_diffusion import blend
from ..planning.route_stopping import cancellation_speed_limit
from .rule_behavior import route_plan


def apply_prediction(fixture, xy, source, request_id):
    """Only refine the current FOLLOW path. Keep the skill, controller and speed limits."""

    def fit(route, ego, world):
        return blend(route, (ego.x, ego.y, 0.0), world - [ego.x, ego.y])

    return apply_correction(fixture, xy, source, request_id, BehaviorAction.FOLLOW, fit)


def apply_correction(f, xy, source, request_id, action, fit, *, review=None):
    """Validate and install a correction only for the original, running skill."""
    if action not in (BehaviorAction.FOLLOW, BehaviorAction.BYPASS):
        return "tree_hold", 0.0
    ex, skills = f.ex, f.skills
    with stack_boundary(ex):
        skills._check_owner(ex)
        ctx = f.context(ex)
        if (
            not ctx.fresh()
            or ctx.yield_required
            or (ctx.blocked and action != BehaviorAction.BYPASS)
            or (action == BehaviorAction.BYPASS and f.task.committed != action)
            or ctx.parking_requested
            or ex.motion_holds
            or f.task.state != "RUNNING"
            or skills.active != action
            or skills._active_rejoin
            or skills.request_id != request_id
            or f.task.pending is None
            or f.task.pending.request_id != request_id
        ):
            return "tree_hold", 0.0
        age = ex.elapsed_sim_time - source["stamp"]
        if not isfinite(age) or not 0 <= age <= 0.5:
            return "expired", 0.0
        route = skills._active_route
        ego = ex.world.get_ego_state()
        if (
            not np.isfinite([*source["pose"], ego.x, ego.y, ego.velocity]).all()
            or ego.velocity <= 0.1
        ):
            return "invalid_pose", 0.0
        x, y, h = source["pose"]
        c, s = np.cos(h), np.sin(h)
        xy = np.asarray(xy)
        if xy.shape != (80, 2):
            return "invalid_prediction", 0.0
        world = xy @ np.array([[c, s], [-s, c]]) + [x, y]
        try:
            path, offset = fit(route, ego, world)
        except ValueError as exc:
            return str(exc), 0.0
        return install_path(f, ctx, path, offset, review=review)


def install_path(f, ctx, path, offset, *, review=None):
    """Check and install a fitted path under the caller's stack boundary."""
    ex, skills, action = f.ex, f.skills, f.skills.active
    route = skills._active_route
    ego = ex.world.get_ego_state()
    limit = cancellation_speed_limit(
        path, ego, max(route.velocity), skills.clearance, skills.drivable
    )
    if limit is None or ego.velocity > limit * 1.2:
        return "no_cancellable_speed", 0.0
    proposal = route_plan(path, limit)
    proposal.velocity = np.minimum(proposal.velocity, route.velocity).tolist()
    proposal.trajectory.velocity = np.array(proposal.velocity)
    reason = skills._route_check(ex, action, proposal=proposal, context=ctx)
    if reason != "clear":
        return reason, 0.0
    if review is not None:
        reason = review(route, proposal, ego, ex.pm.agent_vehicles, skills.drivable)
        if reason != "clear":
            return reason, 0.0
    # Only the current skill gets a refinement. A later restart after
    # yielding uses the original surveyed route and its admission checks.
    line = LineString(path)
    local = ex.local_planner
    previous = local.global_plan
    try:
        local.set_global_plan(proposal, ego_xy=(ego.x, ego.y))
    except Exception:
        local.set_global_plan(previous, ego_xy=(ego.x, ego.y))
        ex.invalidate_planning()
        raise
    ex.global_planner.global_plan = proposal
    skills._active_line = line
    skills._active_route = proposal
    ex.invalidate_planning()
    return "clear", offset
