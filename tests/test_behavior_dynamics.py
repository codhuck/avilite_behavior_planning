"""Dynamic scripts and stopping-speed preparation preserve execution contracts."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("dynamics_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.load_plugin()
    settings = ExecutionSettings.model_dump()
    yield importlib.import_module(plugin.__name__ + ".scenarios.behavior_dynamics")
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_acceleration_is_continuous_and_bounded(api):
    fn = api.changing_motion
    assert fn(7, 2, 6, 7, 1) == (14, 2)
    assert fn(9, 2, 6, 7, 1) == (20, 4)
    assert fn(11, 2, 6, 7, 1) == (30, 6)
    assert fn(12, 2, 6, 7, 1) == (36, 6)
    assert fn(9, 5, 1, 7, 2) == (41, 1)
    assert fn(10, 5, 1, 7, 2) == (42, 1)


def test_declared_matrix_rejects_nonphysical_settings(api):
    cases = api.dynamic_behavior_cases()
    assert len(cases) == len({c.name for c in cases}) == 8
    for changes in (
        {"traffic_acceleration": 0},
        {"traffic_target_speed": -1},
        {"pedestrian_speed": float("nan")},
        {"pedestrian_start": 0},
    ):
        with pytest.raises(ValueError):
            replace(cases[0], **changes)


def test_scripts_do_not_depend_on_intent_and_are_observed(api):
    f = api.DynamicBehaviorFixture(api.dynamic_behavior_cases()[-1])
    try:
        f.actors_at(10)
        f.task.policy.intent = "wait_for_bus"
        a = [(x.agent_id, x.x, x.y, x.velocity) for x in f.actors_at(13)]
        f.task.policy.intent = "request_bypass"
        b = [(x.agent_id, x.x, x.y, x.velocity) for x in f.actors_at(13)]
        assert a == b
        assert any(x[0] == 2 and x[3] == 1.6 for x in a)
    finally:
        f.ex.stop()


def test_speed_preparation_preserves_route_and_endpoint(api):
    f = api.DynamicBehaviorFixture(
        replace(api.dynamic_behavior_cases()[0], smooth_cancellation=True)
    )
    try:
        action = next(a for a in f.skills.routes if a.value == "bypass")
        original = f.skills.routes[action]
        before = np.asarray(original.velocity).copy()
        prepared = f.skills._prepared_route(f.ex, action)
        assert prepared is not None
        assert max(prepared.velocity) < max(before)
        assert np.array_equal(original.velocity, before)
        assert np.array_equal(prepared.path, original.path)
        assert prepared.velocity[-1] == original.velocity[-1] == 0
        assert np.array_equal(prepared.trajectory.velocity, prepared.velocity)
        assert np.all(np.asarray(prepared.velocity) <= before)
        assert f.skills._prepared_route(f.ex, action) is prepared
        # A replacement route must invalidate the speed preparation cache.
        f.skills.routes[action] = replace(original)
        assert f.skills._prepared_route(f.ex, action) is not prepared
    finally:
        f.ex.stop()


def test_speed_preparation_does_not_approve_obstacle(api):
    from avlite.c10_perception.c11_perception_model import AgentState

    f = api.DynamicBehaviorFixture(
        replace(api.dynamic_behavior_cases()[0], smooth_cancellation=True)
    )
    try:
        action = next(a for a in f.skills.routes if a.value == "bypass")
        f.ex.pm.agent_vehicles = [AgentState(x=25, y=4.2, velocity=0)]
        assert f.skills._route_check(f.ex, action) == "predicted_route_conflict"
    finally:
        f.ex.stop()


def test_smoothing_requires_the_stopping_guard(api):
    f = api.DynamicBehaviorFixture(api.dynamic_behavior_cases()[0])
    try:
        with pytest.raises(ValueError, match="cancellation_clearance"):
            type(f.skills)(f.skills.routes, f.area, f.context, smooth_cancellation=True)
    finally:
        f.ex.stop()
