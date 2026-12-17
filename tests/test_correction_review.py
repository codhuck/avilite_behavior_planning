"""Checks for optional margin review and the departure diagnostic."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import LineString


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("review_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    name = mod.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield SimpleNamespace(
        **{
            k: importlib.import_module(name + "." + v)
            for k, v in dict(
                policy="planning.correction_review",
                review="scenarios.correction_review",
                depart="planning.departure_conflict",
                control="scenarios.review_diagnostics",
            ).items()
        }
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


@pytest.mark.parametrize(
    "traffic,braking,expected",
    [
        (1.01, 1.02, "no_material_gain"),
        (1.25, 0.92, "less_braking_room"),
        (0.85, 1.2, "less_traffic_room"),
        (1.2, 0.99, "clear"),
        (1.0, 1.25, "clear"),
        (float("nan"), 1.5, "invalid_margin"),
    ],
)
def test_margin_comparison(api, traffic, braking, expected):
    p = api.policy
    assert p.decide(p.Margins(1.0, 1.0), p.Margins(traffic, braking)) == expected


def test_better_traffic_gap_only_when_usable(api):
    x = np.arange(0.0, 40.0, 0.25)

    def route(y, v=3.0):
        return SimpleNamespace(path=np.c_[x, y], velocity=[v] * len(x))

    straight = route(x * 0)
    candidate = route(-0.3 * np.sin(np.pi * np.clip(x / 16, 0, 1)) ** 2)
    area = LineString(straight.path).buffer(6.0)
    ego = SimpleNamespace(x=0.0, y=0.0, theta=0.0, velocity=2.5, length=4.0, width=1.8)
    car = SimpleNamespace(x=8.0, y=3.0, theta=0.0, velocity=0.0, length=4.0, width=1.8)
    check = api.policy.evaluate
    assert check(straight, candidate, ego, [car], area)["reason"] == "clear"
    assert check(straight, candidate, ego, [], area)["reason"] == "no_material_gain"
    assert check(straight, route(x * 0, 2.0), ego, [car], area)["reason"] == "lower_speed_cap"
    car.velocity = float("nan")
    assert check(straight, candidate, ego, [car], area)["reason"] == "invalid_margin"


def test_pullout_is_directional(api):
    line = LineString([(0.0, 0.0), (35.0, 0.0)])
    ego = SimpleNamespace(x=0.0, y=0.0, width=2.0)
    a = SimpleNamespace(x=11.0, y=4.0, velocity=0.0, theta=-0.4, width=2.0, length=4.0)
    conflict = api.depart.possible_departure
    assert conflict(line, ego, [a])
    a.theta = 0.4
    assert not conflict(line, ego, [a])
    assert not conflict(line, ego, [])


def test_review_veto_does_not_replace_active_path(api):
    case = next(api.review.cases())
    f = api.review.ReviewFixture(case, True)
    try:
        for _ in range(27):
            f.tick()
        route = f.skills._active_route
        local_before = f.ex.local_planner.global_plan
        path = np.array(f.nominal[8:88])
        path[:, 1] += 0.1
        source = dict(stamp=f.ex.pm.behavior_observed_at, pose=[0, 0, 0])
        status, offset = f.refine(path, source, f.skills.request_id)
        assert f.review and f.review["reason"] == status and status != "clear" and not offset
        assert f.skills._active_route is route
        assert f.ex.local_planner.global_plan is local_before
    finally:
        f.ex.stop()


def test_stale_input_cannot_reach_review(api):
    f = api.review.ReviewFixture(next(api.review.cases()), True)
    try:
        for _ in range(27):
            f.tick()
        source = dict(stamp=0.0, pose=[0, 0, 0])
        assert f.refine(f.nominal[8:88], source, f.skills.request_id) == ("expired", 0.0)
        assert f.review is None
    finally:
        f.ex.stop()
