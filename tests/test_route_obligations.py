"""Offline route constraints with a simulated shuttle mission."""

import importlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "shuttle_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    return SimpleNamespace(
        route=importlib.import_module(name + ".planning.route_obligations"),
        coverage=importlib.import_module(name + ".perception.ground_coverage"),
        crossing=importlib.import_module(name + ".perception.crossing_evidence"),
    )


def test_requested_visit_needs_uninterrupted_dwell(api):
    r = api.route
    service = r.ServiceStop(1, 0.25, 1.5)
    at = r.Approach(0, 0, 0)
    assert service.update(0, r.Approach(8, 0, 0), 2, 3).action is None
    assert service.update(0.1, r.Approach(3, 0, 0), 2, 3).reason == "service_stop"
    assert service.update(0.2, at, 0, 0).reason == "service_dwell"
    assert service.update(0.3, None, 0, 0).reason == "service_unobserved"
    for t in (0.4, 0.5, 0.6, 0.9, 1.0, 1.1):
        assert service.update(t, at, 0, 0).reason == "service_dwell"
    assert service.update(1.2, at, 0.3, 1).reason == "service_stop"
    for t in (1.3, 1.4, 1.5):
        assert service.update(t, at, 0, 0).reason == "service_dwell"
    assert service.update(1.6, at, 0, 0) is None
    assert service.served
    assert service.update(2, at, 0, 0) is None


def test_wrong_road_and_passed_target(api):
    r = api.route
    stop = r.ServiceStop(1, 5, 1.5)
    assert stop.update(1, r.Approach(0, 0, math.pi), 0, 0) is None
    assert stop.update(2, r.Approach(0, 3, 0), 0, 0) is None
    assert stop.update(3, r.Approach(-2, 0, 0), 0, 0) is None
    assert stop.missed and not stop.served


def test_never_override_reactive_hold(api):
    r = api.route
    for action in (r.BehaviorAction.WAIT, r.BehaviorAction.YIELD):
        decision = r.BehaviorDecision(action, "sensor")
        assert r.apply_restrictions(decision, []) == decision
        rule = r.Restriction("unknown", 1, r.BehaviorAction.YIELD)
        assert r.apply_restrictions(decision, [rule]) == decision


def test_no_release_on_timeout_or_loss(api):
    r = api.route
    zone = r.PriorityZone("entry", 2.0, 4)
    near = r.Approach(0.6, 0, 0)
    assert zone.update(0, r.Approach(12, 0, 0), "unknown", 2).action is None
    assert zone.update(1, near, "unknown", 0).action == r.BehaviorAction.YIELD
    assert zone.update(2, None, "clear", 0).action == r.BehaviorAction.WAIT
    assert zone.update(5, near, "unknown", 0).assistance
    assert zone.update(6, near, "occupied", 0).action == r.BehaviorAction.YIELD
    assert zone.update(7, near, "clear", 0) is None
    assert zone.update(7, near, "clear", 0).action == r.BehaviorAction.WAIT
    assert zone.update(8, r.Approach(math.nan, 0, 0), "clear", 0).action == r.BehaviorAction.WAIT


def test_world_grid_expires_by_cell(api):
    grid = api.coverage.GroundCoverage(2)
    assert grid.update(0, [2, 0], True, 0) == 1
    assert grid.update(0.1, [0, 2], True, 0) == 2
    assert grid.update(0.2, [0, 2], True, 0) == 2
    assert grid.update(0.3, [0, 2], True, 0) == 1
    assert grid.update(0.4, [2, 2], False, 0) == 0
    assert grid.update(0.5, [2, 0], True, 0) == 1
    assert grid.update(0.6, [2, 2], True, 1) == 0
    assert grid.update(0.7, [0, 2], True, 0) == 1
    assert grid.update(1, [2, 0], True, 0) == 1
    assert grid.update(1, [2, 2], True, 0) == 0


def test_clear_confirmation_then_reblock(api):
    p = api.crossing
    guard = p.CrossingGuard()
    clear = p.Evidence("clear", "clear", 8, 0)
    for i in range(10):
        assert guard.update(i, clear, None)
    assert not guard.update(10, clear, None)
    assert guard.update(11, p.Evidence("unknown", "occupied", 7, 10), None)
    assert guard.update(12, clear, None)
    assert guard.update(13, p.Evidence(), None)
    assert guard.clear_frames == 0
