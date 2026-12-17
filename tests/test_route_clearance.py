"""Time alignment must retain real hazards without freezing moving traffic."""

import importlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from avlite.c10_perception.c11_perception_model import AgentState, EgoState
from shapely.geometry import box


@pytest.fixture
def conflict():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("clearance_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.load_plugin()
    return importlib.import_module(plugin.__name__ + ".planning.route_clearance").route_conflict


def path():
    return np.c_[np.linspace(0, 20, 81), np.zeros(81)]


def test_departing_lead_vehicle_is_not_frozen_on_route(conflict):
    ego = EgoState(x=0, y=0, theta=0)
    bus = AgentState(x=10, y=0, theta=0, velocity=3, length=8)
    assert conflict(path(), ego, [bus], 1.5, 0.5)[0] == "clear"
    bus.velocity = 0
    assert conflict(path(), ego, [bus], 1.5, 0.5)[0] == "predicted_route_conflict"


def test_oncoming_vehicle_is_a_stop_target_not_a_follow_speed(conflict):
    actor = AgentState(x=20, y=0, theta=math.pi, velocity=3)
    reason, index, speed = conflict(path(), EgoState(), [actor], 2, 0.5)
    assert reason == "predicted_route_conflict" and index >= 0
    assert speed == 0


def test_future_crossing_occupancy_and_body_boundary_are_checked(conflict):
    actor = AgentState(x=10, y=6, theta=-math.pi / 2, velocity=1)
    assert conflict(path(), EgoState(), [actor], 2, 0.5)[0] == "predicted_route_conflict"
    assert (
        conflict(path(), EgoState(), [], 2, 0.5, box(-5, -0.1, 30, 0.1))[0]
        == "route_outside_permitted_area"
    )


def test_nonfinite_actor_is_rejected(conflict):
    actor = AgentState(x=float("nan"), y=10)
    assert conflict(path(), EgoState(), [actor], 2, 0.5)[0] == "invalid_actor"


def test_actual_ego_body_is_checked_when_path_starts_off_center(conflict):
    actor = AgentState(x=0, y=-2)
    assert conflict(path() + [0, 3], EgoState(), [actor], 2, 0.5)[0] == "predicted_route_conflict"
