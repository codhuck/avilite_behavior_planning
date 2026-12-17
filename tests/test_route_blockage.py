"""Obstruction and background-traffic checks from current observations."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture(scope="module")
def modules():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("blockage_loader", root / "tools/_bootstrap.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    name = loader.load_plugin().__name__
    return (
        importlib.import_module(name + ".planning.route_blockage"),
        importlib.import_module(name + ".scenarios.traffic_safety"),
    )


def test_persistent_blocker_requires_replan_but_dropout_resets_wait(modules):
    monitor = modules[0].RouteBlockageMonitor([(0, 0), (100, 0)])
    ego = NS(x=0, y=0, velocity=0, length=4, width=2)
    leader = NS(x=10, y=0, velocity=0, length=4, width=2)
    assert monitor.update(0, ego, [leader], fresh=True)["state"] == "waiting"
    assert monitor.update(5, ego, [leader], fresh=True)["state"] == "reroute_required"
    assert monitor.update(6, ego, [], fresh=False)["state"] == "unknown"
    assert monitor.update(7, ego, [leader], fresh=True)["state"] == "waiting"
    leader.velocity = 2
    assert monitor.update(8, ego, [leader], fresh=True)["state"] == "clear"


def test_adjacent_lane_and_objects_behind_do_not_block(modules):
    monitor = modules[0].RouteBlockageMonitor([(0, 0), (100, 0)])
    ego = NS(x=20, y=0, velocity=0, length=4, width=2)
    agents = [
        NS(x=30, y=4, velocity=0, length=4, width=2),
        NS(x=5, y=0, velocity=0, length=4, width=2),
    ]
    assert monitor.update(0, ego, agents, fresh=True)["state"] == "clear"


def test_crossing_prediction_uses_velocity_not_future_schedule(modules):
    car = dict(id="car", kind="vehicle", x=0, y=0, heading=0, speed=5, length=4, width=2)
    walker = dict(
        id="walker",
        kind="pedestrian",
        x=10,
        y=-3,
        heading=1.57079632679,
        speed=1.5,
        length=0.4,
        width=0.4,
    )
    conflicts = modules[1].pedestrian_conflicts
    assert conflicts(car, [walker]) == ["walker"]
    assert conflicts(car, [dict(walker, y=-20)]) == []
    assert conflicts(car, [dict(walker, heading=-1.57079632679)]) == []


def test_walker_waits_before_stationary_car_and_resumes_after_it_leaves(modules):
    pedestrian = dict(
        id="p", kind="pedestrian", x=0, y=0, heading=0, speed=1.5, length=0.4, width=0.4
    )
    car = dict(id="c", kind="vehicle", x=3, y=0, heading=0, speed=0, length=4, width=2)
    blocked = modules[1].walking_path_blocked
    assert blocked(pedestrian, 0, 1.5, [car])
    assert not blocked(pedestrian, 0, 1.5, [dict(car, x=10)])
