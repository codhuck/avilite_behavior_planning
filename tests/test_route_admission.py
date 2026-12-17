"""Pre-entry admission needs a waiting refuge or a checked return path."""

import importlib
import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from avlite.c10_perception.c11_perception_model import AgentState, EgoState
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import box


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("admission_bootstrap", path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    plugin = bootstrap.load_plugin()
    settings = ExecutionSettings.model_dump()
    yield (
        importlib.import_module(plugin.__name__ + ".planning.route_admission"),
        importlib.import_module(plugin.__name__ + ".scenarios.rule_behavior"),
        importlib.import_module(plugin.__name__ + ".scenarios.behavior_dynamics"),
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_clear_waiting_area_allows_entry(api):
    path = np.c_[np.linspace(0, 30, 61), np.zeros(61)]
    route = api[1].route_plan(path)
    result = api[0].check_route_admission(
        path, route, EgoState(), [], 2, 0.5, box(-5, -5, 40, 5), box(-5, -2, 40, 2)
    )
    assert result.reason == "clear" and result.checked_stops > 10
    assert result.escape_stops == 0


def test_start_outside_refuge_is_not_admitted(api):
    path = np.c_[np.linspace(0, 30, 61), np.zeros(61)]
    result = api[0].check_route_admission(
        path,
        api[1].route_plan(path),
        EgoState(y=4),
        [],
        2,
        0.5,
        box(-5, -5, 40, 6),
        box(-5, -2, 40, 2),
    )
    assert result.reason == "entry_requires_refuge"


def test_accelerating_opponent_is_covered_by_reachability(api):
    actor = AgentState(x=30, y=4, theta=math.pi, velocity=2)
    occupied = api[0]._occupied(actor, 7, 10)
    # A 2 -> 6 m/s acceleration lies beyond the constant-velocity prediction.
    later = replace(actor, x=-8)
    assert occupied.buffer(1e-9).covers(api[0].Polygon(later.get_bb_corners()))


def test_return_path_can_reach_refuge_but_obstacle_blocks_it(api):
    path = np.c_[np.linspace(0, 80, 161), np.zeros(161)]
    route = api[1].route_plan(path)
    pose = EgoState(x=10, y=4.2)
    area, refuge = box(-5, -2.2, 86, 6.4), box(-5, -2.2, 86, 2.1)
    assert api[0]._escape(route, pose, [], 1, 2, area, refuge, 0.5)
    blocker = AgentState(x=22, y=0, length=20, width=3)
    assert not api[0]._escape(route, pose, [blocker], 1, 2, area, refuge, 0.5)
    # Even after reaching a refuge, the runtime requires a valid full suffix.
    blocker = AgentState(x=70, y=0, length=4, width=2)
    assert not api[0]._escape(route, pose, [blocker], 1, 2, area, refuge, 0.5)


@pytest.mark.parametrize("speed", [0, -1, 6, float("nan")])
def test_invalid_speed_fails_closed(api, speed):
    path = np.array([[0, 0], [20, 0]])
    area = box(-5, -5, 40, 5)
    assert (
        api[0]
        .check_route_admission(
            path,
            api[1].route_plan(path),
            EgoState(),
            [],
            speed,
            0.5,
            area,
            area,
        )
        .reason
        == "invalid_admission_state"
    )


def test_admission_configuration_requires_recovery_and_refuge(api):
    f = api[2].DynamicBehaviorFixture(api[2].dynamic_behavior_cases()[0])
    try:
        with pytest.raises(ValueError, match="Admission requires"):
            type(f.skills)(f.skills.routes, f.area, f.context, admission_guard=True)
        with pytest.raises(ValueError, match="refuge"):
            type(f.skills)(
                f.skills.routes,
                f.area,
                f.context,
                admission_guard=True,
                allow_rejoin=True,
                timed_clearance=True,
                cancellation_clearance=True,
            )
    finally:
        f.ex.stop()


def test_prepared_route_does_not_cache_admission_or_expose_hidden_events(api):
    f = api[2].DynamicBehaviorFixture(
        replace(
            api[2].dynamic_behavior_cases()[0],
            smooth_cancellation=True,
            admission_guard=True,
        )
    )
    try:
        action = api[1].BehaviorAction.BYPASS
        f.ex.pm.agent_vehicles = []
        # This control declares the whole empty closed course a waiting area.
        f.skills.refuge = f.area
        assert f.skills._route_check(f.ex, action) == "clear"
        count = f.skills.admission_checks
        f.skills.refuge = box(-5, -2.2, 86, 2.1)
        f.ex.pm.agent_vehicles = [AgentState(x=32, y=0, length=8, width=2)]
        assert f.skills._route_check(f.ex, action) != "clear"
        assert f.skills.admission_checks > count
        assert f.skills.admission_denials > 0
    finally:
        f.ex.stop()


def _observations(api, *, distance=245.0, speed=3.0, actor_id=100, stamp=8.0):
    mod = importlib.import_module(api[0].__package__ + ".behavior_policy")
    context = mod.BehaviorContext(stamp, stamp, True, blocked=True)
    return context, [
        AgentState(agent_id=1, x=32, y=0, length=8, width=2.2),
        AgentState(
            agent_id=actor_id, x=distance - speed * stamp, y=4.2, velocity=speed, theta=math.pi
        ),
    ]


def _stable_gap(api, **kwargs):
    gap = importlib.import_module(api[0].__package__ + ".route_gap").SustainedGap()
    for stamp in np.arange(41) * 0.2:
        gap.observe(*_observations(api, stamp=stamp, **kwargs))
    return gap


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "gap",
        "rewind",
        "identity",
        "speed",
        "jump",
        "stale",
        "yield",
        "unknown",
        "parking",
    ],
)
def test_stability_uses_observation_time_and_resets(api, change):
    gap = _stable_gap(api)
    assert gap.duration == pytest.approx(8)
    context, actors = _observations(api, stamp=8.2)
    if change == "duplicate":
        for _ in range(30):
            gap.observe(*_observations(api, stamp=8))
        assert gap.duration == pytest.approx(8)
        return
    if change == "gap":
        context, actors = _observations(api, stamp=8.5)
    if change == "rewind":
        context, actors = _observations(api, stamp=6)
    if change == "identity":
        actors[1].agent_id += 1
    if change == "jump":
        actors[0].x += 1
    if change == "speed":
        actors[1].velocity += 1
    if change == "stale":
        context = replace(context, stamp=10)
    if change == "yield":
        context = replace(context, yield_required=True)
    if change == "unknown":
        actors[1].agent_id = -1
    if change == "parking":
        context = replace(context, parking_requested=True)
    gap.observe(context, actors)
    assert gap.duration == 0


def test_gap_requires_recovery_and_smooth_cancellation(api):
    f = api[2].DynamicBehaviorFixture(api[2].dynamic_behavior_cases()[0])
    try:
        with pytest.raises(ValueError, match="Sustained gap requires"):
            type(f.skills)(f.skills.routes, f.area, f.context, sustained_gap=True)
        assert f.skills.gap is None
    finally:
        f.ex.stop()


@pytest.mark.parametrize(
    "distance, speed, expected",
    [
        (245, 3, "clear"),
        (200, 2, "clear"),
        (160, 3, "gap_too_short"),
        (245, 6, "gap_too_short"),
        (180, 2, "gap_too_short"),
    ],
)
def test_conditional_exit_requires_a_time_margin(api, distance, speed, expected):
    f = api[2].DynamicBehaviorFixture(api[2].opportunity_cases()[0])
    try:
        route = f.skills._prepared_route(f.ex, api[1].BehaviorAction.BYPASS)
        gap = _stable_gap(api, distance=distance, speed=speed)
        context, actors = _observations(api, distance=distance, speed=speed)

        def check(area):
            return gap.check(
                route.path,
                EgoState(),
                actors,
                max(route.velocity),
                0.5,
                area,
                f.skills.refuge,
                context,
            )

        result = check(f.area)
        assert result.reason == expected
        assert result.checked_stops > 30
        assert bool(result.margin_seconds > 0) == (expected == "clear")
        assert check(f.skills.refuge).reason == "no_forward_exit"
    finally:
        f.ex.stop()


def test_hidden_future_is_absent_from_the_gap_decision(api):
    cases = {c.name: c for c in api[2].opportunity_cases()}
    features = []
    for name in ("long-stop", "short-stop", "late-crossing", "late-acceleration"):
        f = api[2].DynamicBehaviorFixture(replace(cases[name], sustained_gap=True))
        try:
            f.prepare_checkpoint()
            features.append(f.features())
        finally:
            f.ex.stop()
    assert all(row == features[0] for row in features)


def test_departure_monitor_cancels_while_ego_is_still_in_refuge(api):
    case = next(c for c in api[2].opportunity_cases() if c.name == "late-acceleration")
    f = api[2].DynamicBehaviorFixture(replace(case, sustained_gap=True))
    try:
        f.prepare_checkpoint()
        f.intervene("request_bypass")
        while f.ex.elapsed_sim_time < 12:
            f.tick()
        assert f.skills.gap_starts == 1
        assert any(r["reason"] == "departure_tracks_changed" for r in f.records)
        assert f.skills.active == api[1].BehaviorAction.WAIT
        assert f.skills.refuge.covers(api[0].Polygon(f.ex.ego_state.get_bb_corners()))
        assert abs(f.ex.ego_state.velocity) < 0.02
        assert not any(r["collision"] or r["outside"] for r in f.records)
    finally:
        f.ex.stop()


def test_internal_speed_restriction_invalidates_gap_budget(api):
    f = api[2].DynamicBehaviorFixture(replace(api[2].opportunity_cases()[0], sustained_gap=True))
    try:
        route = f.skills._prepared_route(f.ex, api[1].BehaviorAction.BYPASS)
        assert f.skills._supports_gap_speed(route, max(route.velocity))
        route.velocity[len(route.path) // 2] = 0.1
        assert not f.skills._supports_gap_speed(route, max(route.velocity))
    finally:
        f.ex.stop()


@pytest.mark.parametrize(
    "changes,reason,launch",
    [
        ({}, "observe_blocker", False),
        ({"deadline": 40}, "limited_time", True),
        ({"deadline": 20}, "insufficient_time", False),
        ({"gap_margin": 1.5}, "closing_gap", True),
        ({"stable_seconds": 35}, "wait_limit", True),
        ({"recovering": True}, "recover", True),
    ],
)
def test_budget_only_schedules_validated_entries(api, changes, reason, launch):
    module = importlib.import_module(api[0].__package__ + ".route_deadline")
    inputs = dict(
        stamp=10,
        deadline=80,
        distance=72,
        speed=3,
        gap_margin=12,
        stable_seconds=10,
        recovering=False,
    )
    choice = module.schedule_launch(**(inputs | changes))
    assert choice.reason == reason and choice.launch is launch
    assert choice.travel_seconds == 27
    assert choice.slack == choice.remaining - 27
    with pytest.raises(ValueError):
        module.schedule_launch(**(inputs | {"gap_margin": -1, "recovering": True}))


@pytest.mark.parametrize("deadline", [-1, 1, 81, float("nan"), float("inf")])
def test_deadline_is_an_explicit_observable_constraint(api, deadline):
    with pytest.raises(ValueError):
        replace(api[2].opportunity_cases()[0], sustained_gap=True, mission_deadline=deadline)


def test_staging_requires_a_shared_forward_prefix(api):
    case = replace(
        api[2].opportunity_cases()[0], sustained_gap=True, compact_bypass=True, stage_approach=True
    )
    f = api[2].DynamicBehaviorFixture(case)
    try:
        route = f.skills.approach_route
        route.path = list(reversed(route.path))
        with pytest.raises(ValueError, match="shared"):
            type(f.skills)(
                f.skills.routes,
                f.area,
                f.context,
                sustained_gap=True,
                admission_guard=True,
                timed_clearance=True,
                allow_rejoin=True,
                smooth_cancellation=True,
                cancellation_clearance=True,
                approach_route=route,
                refuge=f.skills.refuge,
                bypass_continuation_s=f.skills.bypass_continuation_s,
            )
    finally:
        f.ex.stop()


def test_elapsed_time_changes_choice_without_revealing_future_events(api):
    case = replace(
        api[2].opportunity_cases()[0],
        sustained_gap=True,
        compact_bypass=True,
        stage_approach=True,
        mission_deadline=80,
    )
    f = api[2].DynamicBehaviorFixture(case)
    try:
        f.prepare_checkpoint()
        features = f.features()
        assert features["remaining_seconds"] == pytest.approx(79)
        f.spec = replace(case, bus_departure=20, pedestrian_start=15, traffic_change_time=14)
        assert f.features() == features
        f.intervene("request_bypass")
        while f.ex.elapsed_sim_time < 9:
            f.tick()
        assert f.task.state == "RUNNING"
        assert f.task.pending.action.name == "wait"
        assert any(row["reason"] == "approach_complete" for row in f.task.history)
        assert 9 < f.ex.ego_state.x < 10.5
        action = api[1].BehaviorAction.BYPASS
        context = f.context(f.ex)
        assert f.skills.assess(f.ex, action, context).reason == "observe_blocker"
        f.skills.mission_deadline = 40
        assert f.skills.assess(f.ex, action, context).reason == "forward_gap_clear"
        assert not f.skills.assess(f.ex, action, replace(context, yield_required=True)).allowed
        assert not f.skills.assess(f.ex, action, replace(context, healthy=False)).allowed
        assert f.skills.gap_starts == 0
    finally:
        f.ex.stop()


def test_resume_requires_clear_follow_and_current_observations(api):
    p = importlib.import_module(api[0].__package__ + ".behavior_policy")
    a = p.BehaviorAction
    policy = p.RuleBehaviorPolicy()
    assessments = {action: p.ActionAssessment(True, True, "clear") for action in a}
    assessments[a.FOLLOW] = p.ActionAssessment(True, True, "resume_follow")
    context = p.BehaviorContext(9, 9, True)
    assert policy.choose(context, assessments, a.BYPASS)[0].action == a.FOLLOW
    assert (
        policy.choose(replace(context, blocked=True), assessments, a.BYPASS)[0].action == a.BYPASS
    )
    assert (
        policy.choose(replace(context, yield_required=True), assessments, a.BYPASS)[0].action
        == a.YIELD
    )
    assert policy.choose(replace(context, observed_at=7), assessments, a.BYPASS)[0].action == a.WAIT
    assessments[a.FOLLOW] = p.ActionAssessment(True, False, "resume_follow")
    assert policy.choose(context, assessments, a.BYPASS)[0].action == a.BYPASS


def test_wide_clearance_accepts_measured_bus_and_keeps_vehicle_guards(api):
    """Reproduce the CARLA clearance check offline at the observed waiting pose."""
    gap_type = importlib.import_module(api[0].__package__ + ".route_gap").SustainedGap
    ctx_type = importlib.import_module(api[0].__package__ + ".behavior_policy").BehaviorContext
    case = replace(
        api[2].opportunity_cases()[0],
        sustained_gap=True,
        compact_bypass=True,
        stage_approach=True,
        mission_deadline=80,
    )
    for wide in (False, True):
        f = api[2].DynamicBehaviorFixture(replace(case, wide_clearance=wide))
        try:
            ego = EgoState(x=9.574, y=0, length=3.70537, width=1.788678)
            line = f.skills.lines[api[1].BehaviorAction.BYPASS]
            points = [
                line.interpolate(s).coords[0]
                for s in np.linspace(ego.x, line.length, math.ceil((line.length - ego.x) / 0.5) + 1)
            ]
            gap = gap_type()
            for stamp in np.linspace(0, 8, 41):
                ctx = ctx_type(stamp, stamp, True, True)
                actors = f.actors_at(stamp)
                actors[0].length, actors[0].width = 10.272686, 3.944152
                gap.observe(ctx, actors)
            result = gap.check(
                points,
                ego,
                actors,
                3,
                0.5,
                f.area,
                f.skills.refuge,
                ctx,
                check_passed_sections=True,
            )
            assert result.reason == ("clear" if wide else "no_forward_exit")
            actors[1].x = 25
            assert (
                gap.check(
                    points,
                    ego,
                    actors,
                    3,
                    0.5,
                    f.area,
                    f.skills.refuge,
                    ctx,
                    check_passed_sections=True,
                ).reason
                == "await_stable_observations"
            )
        finally:
            f.ex.stop()


def test_only_passed_sections_can_be_ignored(api):
    f = api[2].DynamicBehaviorFixture(api[2].opportunity_cases()[0])
    try:
        path = f.skills.routes[api[1].BehaviorAction.BYPASS].path
        for position, reason in [(-7, "clear"), (10, "gap_too_short"), (40, "gap_too_short")]:
            params = dict(distance=position + 24)
            gap = _stable_gap(api, **params)
            ctx, actors = _observations(api, **params)
            check = gap.check(
                path,
                EgoState(),
                actors,
                3,
                0.5,
                f.area,
                f.skills.refuge,
                ctx,
                check_passed_sections=True,
            )
            assert check.reason == reason
    finally:
        f.ex.stop()


@pytest.mark.parametrize(
    "position,monitor,expected",
    [(-9, True, True), (-9, False, False), (-2, True, False), (5, True, False), (25, True, False)],
)
def test_departure_track_loss_requires_clearance_behind_entire_path(
    api, position, monitor, expected
):
    gap = _stable_gap(api, distance=position + 24)
    ctx, actors = _observations(api, stamp=8.2)
    departure = (EgoState(x=15), [(0, 0), (10, 0), (30, 4.35), (80, 0)], 0.5)
    gap.observe(ctx, actors[:1], departure=departure if monitor else None)
    assert bool(gap.confirmed) is expected


@pytest.mark.parametrize("fault", ["stale", "bus_moves", "new_track", "lost_blocker", "yield"])
def test_passed_track_never_masks_other_changes(api, fault):
    gap = _stable_gap(api, distance=15)
    ctx, actors = _observations(api, stamp=8.2)
    tracks = actors[:1]
    if fault == "stale":
        ctx = replace(ctx, stamp=9)
    elif fault == "bus_moves":
        tracks[0].velocity = 1
    elif fault == "new_track":
        tracks.append(AgentState(agent_id=999, x=30, y=4))
    elif fault == "lost_blocker":
        tracks = []
    else:
        ctx = replace(ctx, yield_required=True)
    gap.observe(ctx, tracks, departure=(EgoState(x=15), [(0, 0), (80, 0)], 0.5))
    assert not gap.confirmed


def test_staged_entry_bounds_opposing_progress_through_braking(api):
    """At the same position a slower car can still stop inside the sweep."""
    case = replace(
        api[2].opportunity_cases()[0],
        sustained_gap=True,
        compact_bypass=True,
        stage_approach=True,
        wide_clearance=True,
        mission_deadline=80,
    )
    f = api[2].DynamicBehaviorFixture(case)
    try:
        ego = EgoState(x=9.574, y=0, length=3.70537, width=1.788678)
        line = f.skills.lines[api[1].BehaviorAction.BYPASS]
        samples = math.ceil((line.length - ego.x) / 0.5) + 1
        points = [line.interpolate(s).coords[0] for s in np.linspace(ego.x, line.length, samples)]
        for x, speed, expected in (
            (12, 1, "clear"),
            (18, 1, "gap_too_short"),
            (18, 6, "clear"),
            (22, 6, "gap_too_short"),
        ):
            params = dict(distance=x + speed * 8, speed=speed)
            gap = _stable_gap(api, **params)
            ctx, actors = _observations(api, **params)
            # Cross-check in world coordinates against all opposing positions
            # reachable after maximum braking until each section's entry.
            module = importlib.import_module(api[0].__package__ + ".route_gap")
            pose = (ego.x, ego.y, ego.theta, ego.length, ego.width)
            sections, _ = module._corridor(tuple(points), pose, 3, 0.5)
            previous = 0
            conflict = False
            actor = actors[1]
            for s, body in sections:
                t = min(previous / 3, speed / 4)
                rear = x + actor.length / 2 - speed * t + 2 * t**2
                strip = box(-500, actor.y - actor.width / 2, rear, actor.y + actor.width / 2)
                conflict |= body.intersects(strip)
                previous = s
            assert conflict == (expected == "gap_too_short")
            args = (points, ego, actors, 3, 0.5, f.area, f.skills.refuge, ctx)
            assert gap.check(*args, check_passed_sections=True).reason == expected
            assert gap.check(*args).reason == "gap_too_short"
    finally:
        f.ex.stop()
