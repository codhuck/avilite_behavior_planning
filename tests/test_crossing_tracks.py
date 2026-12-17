"""Surveyed-lane observations, assignment and behavior vetoes."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "traffic_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    return SimpleNamespace(
        p=importlib.import_module(name + ".perception.crossing_tracks"),
        gate=importlib.import_module(name + ".perception.crossing_evidence").Crossing(12, 0, 0),
        scene=importlib.import_module(name + ".scenarios.multi_crossing"),
    )


def test_split_lane_and_transform(api):
    cloud = np.array(
        [[x, y, 0.8] for x in [12, 16.5] for y in np.linspace(-2, 2, 21)]
        + [[12, y, 1.2] for y in np.linspace(6, 10, 21)]
        + [[12, 5, 0]] * 20,
        dtype=float,
    )
    cloud[:, 0] -= 3
    mount = np.eye(4)
    mount[0, 3] = 3
    rows = api.p.detect(cloud, mount, api.gate)
    assert [(r.lane, r.position) for r in rows] == [(0, -8), (0, 0), (4.5, 0)]


def test_sparse_rear_surfaces(api):
    cloud = np.array([[x, y, 0.8] for x in (13, 14.9) for y in np.linspace(2.5, 4, 10)])
    rows = api.p.detect(cloud, np.eye(4), api.gate, True)
    assert len(rows) == 1 and rows[0].lane == -3.25
    assert rows[0].position == pytest.approx(2.8)


@pytest.mark.parametrize(
    "cloud", [None, np.empty((0, 4)), np.ones((8, 2)), np.full((20, 3), np.nan)]
)
def test_invalid_or_empty(api, cloud):
    assert not api.p.detect(cloud, np.eye(4), api.gate)


def test_assignment_does_not_depend_on_input_order(api):
    tracker = api.p.LaneTracker()
    d = api.p.Detection
    for i in range(40):
        items = [d(0, i * 0.05, 4, 10), d(0, 8 + i * 0.05, 4, 10), d(4.5, -i * 0.05, 4, 10)]
        tracks = tracker.step(i * 0.05, items if i % 2 == 0 else items[::-1])
    assert [t["id"] for t in tracks] == [1, 2, 3]
    assert [t["speed"] for t in tracks] == pytest.approx([1, 1, -1], abs=0.05)
    assert [t["position"] for t in tracks] == pytest.approx([1.95, 9.95, -1.95], abs=0.05)


def test_coast_and_reacquire(api):
    tracker = api.p.LaneTracker()
    for i in range(100):
        visible = i < 25 or i >= 90
        obs = [api.p.Detection(4.5, 3 - i * 0.05, 4, 40)] if visible else []
        (track,) = tracker.step(i * 0.05, obs)
        assert track["id"] == 1
        if i == 85:
            assert track["age"] > 3
            assert track["sigma"] > 0.3
            assert api.p.conflict(track, -8, 1, False)
    assert track["age"] == 0
    assert tracker.step(10, []) == []
    assert tracker.step(10.1, obs)[0]["id"] == 2


def test_missing_tentative_and_outlier(api):
    tracker = api.p.LaneTracker()
    d = api.p.Detection
    tracker.step(1, [d(0, 0, 4, 9)])
    assert len(tracker.step(1.05, [d(0, 10, 4, 9)])) == 2
    assert tracker.step(1.3, []) == []


def test_partial_bus_is_not_a_new_car(api):
    tracker = api.p.LaneTracker()
    d = api.p.Detection
    for i in range(10):
        tracker.step(i * 0.05, [d(0, 0, 10, 100)])
    (track,) = tracker.step(0.5, [d(0, 3, 4, 10)])
    assert track["age"] > 0 and track["speed"] == 0


@pytest.mark.parametrize("stamp", [1, 0.5, np.nan, np.inf])
def test_invalid_time(api, stamp):
    tracker = api.p.LaneTracker()
    tracker.step(1, [])
    with pytest.raises(ValueError):
        tracker.step(stamp, [])
    assert tracker.stamp == 1


def test_approaching_and_returning(api):
    t = dict(lane=4.5, position=7.0, speed=2.0, length=4.0, sigma=0.1)
    assert not api.p.conflict(t, -8, 1, False)
    t["speed"] = -2.0
    assert api.p.conflict(t, -8, 1, False)
    assert not api.p.conflict(t, 10, 1, False)


def test_pull_out(api):
    t = dict(lane=3.25, position=0.0, speed=0.0, length=4.0, sigma=0.1)
    assert api.p.conflict(t, -11, 1, True)
    assert not api.p.conflict(t, -11, -1, True)
    t.update(position=18.0, speed=2.0)
    assert not api.p.conflict(t, -11, 1, True)


def test_forbid_actor_metadata(api):
    pm = SimpleNamespace(agent_vehicles=[object()], static_obstacles=[])
    with pytest.raises(RuntimeError, match="Simulator labels"):
        api.scene.TrafficObservations.perceive(SimpleNamespace(perception_model=pm))


@pytest.mark.parametrize("sign", [-1, 1])
def test_end_on_bus(api, sign):
    cloud = np.array([[x, -7.0 * sign, z] for x in np.linspace(11.0, 13.0, 10) for z in (0.5, 2.6)])
    (d,) = api.p.detect(cloud, np.eye(4), api.gate)
    assert d.position == pytest.approx(12 * sign)
    assert d.length == 10
