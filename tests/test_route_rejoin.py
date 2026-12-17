"""Recovery proposals retain the goal and obey normal execution guards."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import LineString, box


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("rejoin_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.load_plugin()
    settings = ExecutionSettings.model_dump()
    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_counterfactuals")
    geometry = importlib.import_module(plugin.__name__ + ".planning.route_rejoin")
    yield scenes, geometry
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def fixture(api):
    scenes, _ = api
    case = replace(scenes.transition_cases()[-1], allow_rejoin=True, timed_clearance=True)
    return scenes.CounterfactualFixture(case)


def test_connectors_start_at_pose_and_keep_original_goal(api):
    f = fixture(api)
    try:
        pose = replace(f.ex.ego_state, x=40, y=4.2, theta=0, velocity=0)
        route = f._follow_route
        candidates = list(api[1].rejoin_candidates(route, pose))
        assert len(candidates) == 3
        for c in candidates:
            assert np.allclose(c.path[0], [40, 4.2])
            assert np.allclose(c.path[-1], route.path[-1])
            assert LineString(c.path).is_simple
            assert np.all(np.diff(np.asarray(c.path)[:, 0]) > 0)
            assert max(c.velocity) <= 1.5 and c.velocity[-1] == 0
            assert len(c.trajectory.path) == len(c.path)
    finally:
        f.ex.stop()


@pytest.mark.parametrize("option", ["allow_rejoin", "cancellation_clearance"])
def test_recovery_requires_consistent_velocity_checks(api, option):
    scenes, _ = api
    f = fixture(api)
    try:
        with pytest.raises(ValueError, match="timed_clearance"):
            scenes.PreparationSkills(f.skills.routes, f.area, f.context, **{option: True})
    finally:
        f.ex.stop()


@pytest.mark.parametrize(
    "change",
    [{"velocity": 1}, {"theta": 3.14}, {"x": 79}, {"y": 0}, {"x": float("nan")}],
)
def test_no_connector_for_unsupported_pose(api, change):
    f = fixture(api)
    try:
        pose = replace(f.ex.ego_state, x=40, y=4.2, theta=0, velocity=0)
        pose = replace(pose, **change)
        assert not list(
            api[1].rejoin_candidates(f.skills.routes[api[0].BehaviorAction.FOLLOW], pose)
        )
    finally:
        f.ex.stop()


def test_policy_recovery_requires_failed_commitment_and_valid_observations(api):
    scenes, _ = api
    policy = scenes.RuleBehaviorPolicy()
    action = scenes.BehaviorAction
    f = fixture(api)
    try:
        ctx = replace(f.context(f.ex), stamp=1, observed_at=1)
        assessments = {a: scenes.ActionAssessment(True, True, "clear") for a in action}
        assessments[action.BYPASS] = scenes.ActionAssessment(True, False, "conflict")
        assessments[action.FOLLOW] = scenes.ActionAssessment(True, True, "rejoin_clear")
        decision, _ = policy.choose(ctx, assessments, action.BYPASS)
        assert decision.action == action.FOLLOW and decision.reason == "return_to_route"
        assert (
            policy.choose(replace(ctx, yield_required=True), assessments, action.BYPASS)[0].action
            == action.YIELD
        )
        assert (
            policy.choose(replace(ctx, observed_at=0), assessments, action.BYPASS)[0].action
            == action.WAIT
        )
        assessments[action.BYPASS] = scenes.ActionAssessment(True, True, "clear")
        assert policy.choose(ctx, assessments, action.BYPASS)[0].action == action.BYPASS
        assessments[action.BYPASS] = scenes.ActionAssessment(True, False, "conflict")
        assessments[action.FOLLOW] = scenes.ActionAssessment(True, False, "no_clear_rejoin")
        assert policy.choose(ctx, assessments, action.BYPASS)[0].action == action.WAIT
    finally:
        f.ex.stop()


def test_adapter_rejects_recovery_outside_permitted_area(api):
    f = fixture(api)
    try:
        f.prepare_checkpoint()
        # Geometry-only test state; dynamic execution is checked by scenario runs.
        for pose in (f.ex.pm.ego_vehicle, f.ex.world.get_ego_state()):
            pose.x, pose.y, pose.theta, pose.velocity = 40, 4.2, 0, 0
        f.skills.drivable = box(0, 3, 80, 6)
        ctx = replace(f.context(f.ex), observed_at=f.ex.elapsed_sim_time)
        assessment = f.skills.assess(f.ex, api[0].BehaviorAction.FOLLOW, ctx)
        assert not assessment.allowed
        assert f.skills._rejoin_plan is None
    finally:
        f.ex.stop()


def test_escape_keeps_motion_check_when_future_cancellation_is_unavailable(api, monkeypatch):
    from avlite.c10_perception.c11_perception_model import AgentState

    f = fixture(api)
    try:
        f.skills.cancellation_clearance = True
        for pose in (f.ex.pm.ego_vehicle, f.ex.world.get_ego_state()):
            pose.x, pose.y, pose.theta, pose.velocity = 40, 4.2, 0, 0
        proposal = next(api[1].rejoin_candidates(f._follow_route, f.ex.pm.ego_vehicle))
        module = importlib.import_module(f.skills._route_check.__module__)
        monkeypatch.setattr(module, "stopping_conflict", lambda *args: "stopped_body_conflict")
        f.ex.pm.agent_vehicles = []
        action = api[0].BehaviorAction.FOLLOW
        assert f.skills._route_check(f.ex, action, proposal=proposal) == "stopped_body_conflict"
        assert f.skills._route_check(f.ex, action, proposal=proposal, rejoin=True) == "clear"
        f.ex.pm.agent_vehicles = [AgentState(x=65, y=0, velocity=0)]
        assert (
            f.skills._route_check(f.ex, action, proposal=proposal, rejoin=True)
            == "predicted_route_conflict"
        )
    finally:
        f.ex.stop()
