"""CARLA encounter contracts, without importing CARLA or connecting to a server."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    path = Path(__file__).resolve().parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("traffic_loader", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    return importlib.import_module(loader.load_plugin().__name__ + ".scenarios.traffic_sensors")


@pytest.fixture
def pair():
    image = np.zeros((360, 640, 3), np.uint8)
    image[:80] = 200
    return dict(bgr=image, cloud=np.zeros((128, 4)), mount=np.eye(4))


def observe(api, pair):
    return api.sense(pair, SimpleNamespace(x=0.0, y=0.0, theta=0, length=4, width=2))


@pytest.mark.parametrize("key", ["bgr", "cloud", "mount"])
def test_missing_channel_invalidates_observation(api, pair, key):
    pair[key] = None
    assert observe(api, pair) == (False, False, False)


def test_corrupt_and_blind_inputs(api, pair):
    assert observe(api, pair) == (True, False, False)
    pair["bgr"][:] = 0
    assert not observe(api, pair)[0]
    pair["bgr"][:80] = 255
    pair["cloud"][:, 2] = 1
    assert not observe(api, pair)[0]
    pair["cloud"][0, 2] = np.nan
    assert not observe(api, pair)[0]


def test_independent_lane_veto(api, pair):
    points = pair["cloud"]
    points[:5, :3] = [29, 0, 2.3]
    assert observe(api, pair) == (True, True, False)
    points[5:9, :3] = [12, -4.2, 0.5]
    assert observe(api, pair) == (True, True, True)
    points[:5, :3] = [12, 1, 0.8]
    assert observe(api, pair) == (True, False, True)


def test_script_uses_elapsed_time_from_vehicle_trigger(api):
    case = api.Encounter("lead_brakes", 5, 3)
    assert case.actors(3, 0)[-1].x == 34
    assert case.actors(4, 1)[-1].x == case.actors(8, 5)[-1].x == 36
    assert case.actors(10, 7)[-1].x > 36
    for name in api.EVENTS:
        actors = api.Encounter(name, 5, 3).actors(0, 0)
        assert len(set(a.agent_id for a in actors)) == len(actors)


def test_completion_alone_does_not_pass(api):
    row = dict(
        contact=False,
        outside=False,
        healthy=True,
        outage=False,
        speed=0,
        x=80,
        y=0,
        time=23,
        state="COMPLETE",
        action="follow",
        conflict=False,
        blocked=False,
    )
    for name in api.EVENTS:
        assert not all(api.evaluate(api.Encounter(name, 3, 1), [row]).values())


def test_body_filter_rotates_and_keeps_external_returns(api, pair):
    ego = SimpleNamespace(x=10.0, y=1.8, theta=np.pi / 4, length=4, width=2)
    hits = {}
    pair["cloud"][:5, :3] = [11, -3, 1]
    assert api.sense(pair, ego, hits) == (True, False, False)
    assert hits == dict(body_hits=5, obstacle_hits=0)
    pair["cloud"][:3, :3] = [10, -3.6, 1]
    assert api.sense(pair, ego, hits) == (True, False, True)
    assert hits == dict(body_hits=2, obstacle_hits=3)
