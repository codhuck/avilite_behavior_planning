"""Regression tests for repeated corrections during a turn or a committed bypass."""

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("curve_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    name = mod.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield importlib.import_module(name + ".scenarios.curve_refresh")
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def proposal(ref, index, shift):
    p = ref[index : index + 80]
    delta = np.gradient(p, axis=0)
    normals = np.column_stack((-delta[:, 1], delta[:, 0])) / np.linalg.norm(delta, axis=1)[:, None]
    return p + shift * normals


@pytest.mark.parametrize("side", [1, -1])
def test_turn_through_vertical_and_repeat(api, side):
    angle = np.linspace(0, 2.5, 301)
    base = 30 * np.c_[np.sin(angle), side * (1 - np.cos(angle))]
    active = base.copy()
    for index in (172, 176):
        result, offset = api.correct_path(base, active, base[index], proposal(base, index, 0.8))
        assert 0 < offset <= 0.35 + 1e-8
        assert np.array_equal(result[: index + 1], active[: index + 1])
        assert np.array_equal(result[-21:], base[-21:])
        assert np.linalg.norm(result - base, axis=1).max() <= 0.45 + 1e-8
        active = result
    assert np.max(np.abs(active[:, 0] - base[:, 0])) > 0.2


@pytest.mark.parametrize(
    "issue,reason",
    [
        ("nan", "invalid_prediction"),
        ("duplicate", "invalid_reference"),
        ("reverse", "discontinuous_prediction"),
        ("short", "short_corridor"),
        ("end", "short_corridor"),
    ],
)
def test_unusable_predictions(api, issue, reason):
    ref = api.geometry(next(api.cases()))
    index = 177 if issue == "end" else 9
    pred = proposal(ref, 9, 0.2)
    if issue == "nan":
        pred[3, 0] = np.nan
    if issue == "duplicate":
        ref[4] = ref[3]
    if issue == "reverse":
        pred[7] = pred[4]
    if issue == "short":
        pred[10:] = 100
    if issue == "end":
        pred = np.repeat(ref[-1:], 80, axis=0)
        pred[:20] = ref[index : index + 20]
    with pytest.raises(ValueError, match=reason):
        api.correct_path(ref, ref, ref[index], pred)


@pytest.fixture
def bypass(api):
    f = api.CurveFixture(next(c for c in api.cases() if c.bypass))
    try:
        for _ in range(27):
            f.tick()
        yield f
    finally:
        f.ex.stop()


def test_observation_does_not_backfill_unseen_vehicle(bypass):
    f = bypass
    assert sorted(f.frames[-1]) == [1]
    for _ in range(3):
        f.tick()
    assert sorted(f.frames[-1]) == [1, 3]
    past = f.observation()["neighbor_agents_past"][0]
    assert not past[1, :-1].any()
    assert past[1, -1, 8] == 1
    assert past[0, -2, 8] == 1


def test_bypass_keeps_request_and_controller(bypass):
    f = bypass
    req = f.skills.request_id
    ctl = f.ex.controller
    for index in (8, 10):
        source = dict(stamp=f.ex.pm.behavior_observed_at, pose=[0, 0, 0])
        route = f.skills._active_route
        xy = proposal(f.nominal, index, 0.12)
        assert f.refine(xy, source, "different")[0] == "tree_hold"
        assert f.skills._active_route is route
        reason, offset = f.refine(xy, source, req)
        assert reason == "clear" and offset > 0
        f.tick()
        local = f.ex.local_planner.get_local_plan().path
        assert np.array_equal(local, f.skills._active_route.path[-len(local) :])
        assert f.skills.request_id == req and f.ex.controller is ctl
        assert f.task.committed == f.action


def test_cannot_override_uncommitted_bypass(bypass):
    f = bypass
    route = f.skills._active_route
    f.task.committed = None
    assert f.refine(proposal(f.nominal, 8, 0.12), {}, f.skills.request_id) == ("tree_hold", 0.0)
    assert f.skills._active_route is route
