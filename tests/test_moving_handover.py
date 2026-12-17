"""Moving contracts reject stale/unsafe results and preserve physical continuity."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box


@pytest.fixture(scope="module")
def api():
    name = "moving_contract_test"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "planning/moving_handover.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(name, None)


@pytest.fixture
def straight(api):
    t = np.linspace(0, 4, 41)
    a = np.column_stack((t, 8 * t, np.zeros_like(t), np.zeros_like(t), np.full_like(t, 8)))
    return api.MovingPlan("r1", 1, "world1", "map", "pass", 0, 1.8, a)


def check(api, plan, *, stamp=0.5, state=None, observation=None, drivable=None, **kwargs):
    return api.check_handover(
        plan,
        api.MotionState(stamp, stamp * 8, 0, 0, 8) if state is None else state,
        api.MotionObservation(stamp, "world1", "map", ()) if observation is None else observation,
        box(-5, -3, 50, 3) if drivable is None else drivable,
        request_id="r1",
        generation=1,
        world="world1",
        **kwargs,
    )


def test_accepts_moving_prefix_without_retimestamping(api, straight):
    assert check(api, straight).accepted
    assert straight.at(0.55).x == pytest.approx(4.4)
    assert straight.tail(0.55)[0, 0] == 0.55
    assert straight.samples[0, 0] == 0
    assert not straight.samples.flags.writeable
    with pytest.raises(ValueError):
        straight.at(5)


@pytest.mark.parametrize(
    "field,value",
    [("request_id", "other"), ("generation", 2), ("world", "world2"), ("frame", "odom")],
)
def test_rejects_results_from_other_requests_or_worlds(api, straight, field, value):
    result = check(api, replace(straight, **{field: value}))
    assert not result.accepted and result.reason == "identity"


def test_late_same_spatial_path_is_not_a_fresh_plan(api, straight):
    assert check(api, straight, stamp=2).reason == "missed_window"
    assert check(api, straight, stamp=2, continuing=True).accepted
    assert check(api, straight, stamp=3.9, continuing=True).reason == "time_support"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"x": 7}, "position_discontinuity"),
        ({"yaw": 0.3}, "heading_discontinuity"),
        ({"speed": 5}, "speed_discontinuity"),
    ],
)
def test_requires_current_state_continuity(api, straight, change, reason):
    state = replace(api.MotionState(0.5, 4, 0, 0, 8), **change)
    assert check(api, straight, state=state).reason == reason


@pytest.mark.parametrize(
    "stamp,world,frame,reason",
    [
        (0.2, "world1", "map", "observation_age"),
        (0.7, "world1", "map", "observation_age"),
        (0.5, "world2", "map", "observation_identity"),
        (0.5, "world1", "odom", "observation_identity"),
    ],
)
def test_observations_must_be_fresh_and_in_the_same_frame(
    api, straight, stamp, world, frame, reason
):
    obs = api.MotionObservation(stamp, world, frame, ())
    assert check(api, straight, observation=obs).reason == reason


def test_unknown_is_not_observed_clear(api, straight):
    result = api.check_handover(
        straight,
        api.MotionState(0.5, 4, 0, 0, 8),
        None,
        box(-5, -3, 50, 3),
        request_id="r1",
        generation=1,
        world="world1",
    )
    assert result.reason == "unknown_observation"


def test_sweeps_a_fast_crossing_between_samples(api, straight):
    # At the endpoints (0.5, 0.6), the actor is entirely outside ego's lane.
    actor = api.ActorTrack("fast_crossing", box(3.9, -2.4, 4.1, -2.2), 0, 46)
    obs = api.MotionObservation(0.5, "world1", "map", (actor,))
    result = check(api, straight, observation=obs)
    assert result.reason == "predicted_conflict" and result.conflict == "fast_crossing"


def test_uses_current_obstacles_instead_of_search_snapshot(api, straight):
    actor = api.ActorTrack("new_car", box(20, -0.9, 24, 0.9), 0, 0)
    obs = api.MotionObservation(0.5, "world1", "map", (actor,))
    assert check(api, straight).accepted
    assert check(api, straight, observation=obs).reason == "predicted_conflict"
    away = replace(actor, vx=12)
    assert check(api, straight, observation=replace(obs, tracks=(away,))).accepted


def test_full_body_not_centerline_must_fit(api, straight):
    assert check(api, straight, drivable=box(-5, -0.8, 50, 0.8)).reason == "boundary"


def test_rejects_forged_teleport_and_coarse_sampling(api, straight):
    a = straight.samples.copy()
    a[20:, 1] += 5
    assert check(api, replace(straight, samples=a)).reason == "kinematic_inconsistency"
    assert check(api, replace(straight, samples=straight.samples[::2])).reason == "undersampled"


def test_rejects_sideways_motion_and_excessive_acceleration(api, straight):
    a = straight.samples.copy()
    a[:, 3] = 0.5
    state = api.MotionState(0.5, 4, 0, 0.5, 8)
    assert check(api, replace(straight, samples=a), state=state).reason == "direction_inconsistency"
    a = straight.samples.copy()
    a[20, 4] = 9.0
    assert not check(api, replace(straight, samples=a)).accepted


def test_unknown_time_and_geometry_are_rejected_on_construction(api, straight):
    a = straight.samples.copy()
    a[2, 0] = a[1, 0]
    with pytest.raises(ValueError):
        replace(straight, samples=a)
    with pytest.raises(ValueError):
        api.MotionState(0, 0, 0, 0, float("nan"))
    actor = api.ActorTrack("a", box(1, 1, 2, 2), 0, 0)
    with pytest.raises(ValueError):
        api.MotionObservation(0, "w", "map", (actor, actor))
    with pytest.raises(ValueError):
        api.HandoverLimits(acceleration=-1)


def request():
    return dict(
        request_id="r1",
        generation=1,
        world="world1",
        frame="map",
        task="lane_transition",
        state=dict(stamp=0, x=0, y=0, yaw=0, speed=8),
        tracks=[],
        drivable=box(-10, -2, 140, 7).wkt,
        lead_seconds=2,
        target_y=3.5,
        commit_x=70,
        finish_x=100,
        effort="coarse",
    )


def test_real_solver_respects_commitment_and_effort(api):
    req = request()
    coarse, c = api.solve_lane_request(req)
    full, f = api.solve_lane_request(dict(req, effort="full"))
    assert coarse is not None and full is not None
    assert f["candidates"] > c["candidates"]
    assert coarse.accept_until == 1.85
    assert coarse.samples[-1, 2] == pytest.approx(3.5)
    impossible, _ = api.solve_lane_request(dict(req, commit_x=20))
    assert impossible is None


def test_solver_never_invents_space_through_a_closed_corridor(api):
    req = request()
    req["tracks"] = [dict(identity="wall", polygon=box(45, -2, 47, 7).wkt, vx=0, vy=0)]
    plan, info = api.solve_lane_request(req)
    assert plan is None and info["rejected"]["predicted_conflict"] > 0
