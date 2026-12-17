"""Cancellation checks cover waiting bodies, not only traversed paths."""

import importlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from avlite.c10_perception.c11_perception_model import AgentState, EgoState
from shapely.geometry import box


@pytest.fixture
def check():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("stopping_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.load_plugin()
    return importlib.import_module(plugin.__name__ + ".planning.route_stopping").stopping_conflict


def road():
    return np.c_[np.linspace(0, 30, 61), np.zeros(61)]


def test_empty_route_is_admissible(check):
    assert check(road(), EgoState(), [], 3, 0.5, box(-5, -5, 40, 5)) == "clear"


def test_late_crossing_threatens_a_stopped_body(check):
    crossing = AgentState(x=5, y=10, theta=-math.pi / 2, velocity=1)
    area = box(-5, -5, 40, 5)
    assert check(road(), EgoState(), [crossing], 3, 0.5, area, hold_seconds=8) != "clear"
    crossing.x = 60
    assert check(road(), EgoState(), [crossing], 3, 0.5, area) == "clear"


def test_retained_heading_can_leave_permitted_area(check):
    ego = EgoState(theta=0.5, velocity=3)
    assert (
        check(road(), ego, [], 3, 0.5, box(-5, -2, 40, 2)) == "cancellation_outside_permitted_area"
    )


def test_departing_vehicle_is_not_permanently_blocking(check):
    actor = AgentState(x=18, y=0, velocity=5)
    assert check(road(), EgoState(), [actor], 2, 0.5, box(-5, -5, 40, 5)) == "clear"


@pytest.mark.parametrize("value", [float("nan"), -1, 0, 6])
def test_invalid_nominal_speed_fails_closed(check, value):
    assert check(road(), EgoState(), [], value, 0.5, box(-5, -5, 40, 5)) == "invalid_stopping_state"


def test_endpoint_braking_does_not_assume_nominal_speed(check):
    path = np.c_[np.linspace(0, 1, 5), np.zeros(5)]
    assert check(path, EgoState(), [], 3, 0.5, box(-5, -5, 4, 5)) == "clear"
    assert check(path, EgoState(velocity=3), [], 3, 0.5, box(-5, -5, 4, 5)) != "clear"
