"""Release evidence, sensor faults and isolation from simulator labels."""

import importlib
import importlib.util
import queue
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "crossing_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    return SimpleNamespace(
        p=importlib.import_module(name + ".perception.crossing_evidence"),
        s=importlib.import_module(name + ".scenarios.sensor_crossing"),
    )


def road():
    return np.array(
        [[x, y, 0.0, 1.0] for x in (9.0, 9.25, 10.5, 11.0) for y in (-1.7, -0.5, 0.5, 1.7)]
    )


def test_evidence_needs_actual_road_returns(api):
    c = api.p.Crossing(10.0, 0.0, 0.0)
    assert c.lidar(road(), np.eye(4)) == ("clear", 8, 0)
    assert c.lidar(road()[[i for i in range(16) if i not in (0, 4)]], np.eye(4)) == (
        "unknown",
        7,
        0,
    )
    for cloud in (None, np.empty((0, 4)), np.full((20, 3), np.nan)):
        assert c.lidar(cloud, np.eye(4))[0] == "unknown"
    for n, state in [(1, "unknown"), (2, "unknown"), (3, "occupied")]:
        car = road()[:n]
        car[:, 2] = 0.75
        assert c.lidar(np.vstack([road(), car]), np.eye(4)) == (state, 8, n)


def test_lidar_mount_and_handedness(api):
    c = api.p.Crossing(12.0, -6.0, 0)
    mount = np.eye(4)
    mount[:3, 3] = [2.0, 6.0, 2.0]
    pc = road()
    pc[:, 2] -= 2
    assert c.lidar(pc, mount) == ("clear", 8, 0)
    assert c.lidar(pc, np.eye(4)) == ("unknown", 0, 0)


def test_camera_contrast_visibility_and_invalid_images(api):
    c = api.p.Crossing(10.0, 0.0, 0.0)
    img = np.full((360, 640, 3), 40, np.uint8)
    img[:100] = 240
    inverse = np.eye(4)
    inverse[2, 3] = -2
    assert c.camera(img, inverse, 100)[0] == "clear"
    img[218:257, 280:360, 2] = 200
    assert c.camera(img, inverse, 100)[0] == "occupied"
    for bad in (np.zeros_like(img), None, img[:, :, 0], img.astype(float)):
        assert c.camera(bad, inverse, 100)[0] == "unknown"
    inverse[0, 3] = -11
    assert c.camera(img, inverse, 100)[0] == "unknown"


def test_loss_cannot_start_a_clear_interval_by_itself(api):
    guard = api.p.CrossingGuard()
    assert guard.update(0, api.p.Evidence("occupied", "occupied"), True)
    for i in range(1, 40):
        assert guard.update(i, api.p.Evidence(), None)
    assert guard.missing and guard.clear_frames == 0
    clear = api.p.Evidence("clear", "clear", 8)
    for i in range(40, 50):
        assert guard.update(i, clear, None)
    assert not guard.update(50, clear, None)
    assert guard.release_frame == 50 and not guard.missing
    assert guard.update(51, api.p.Evidence("clear", "occupied"), None)


@pytest.mark.parametrize(
    "camera,lidar",
    [("clear", "unknown"), ("occupied", "clear"), ("unknown", "clear"), ("clear", "occupied")],
)
def test_disagreement_restarts_confirmation(api, camera, lidar):
    g = api.p.CrossingGuard()
    free = api.p.Evidence("clear", "clear", 8)
    for i in range(10):
        assert g.update(i, free, None)
    assert g.update(10, api.p.Evidence(camera, lidar), None)
    assert g.clear_frames == 0
    assert g.update(11, free, None)


@pytest.mark.parametrize("frame", [7, 9, 11])
def test_old_or_skipped_frames_cannot_complete_confirmation(api, frame):
    g = api.p.CrossingGuard()
    free = api.p.Evidence("clear", "clear", 8)
    for i in range(10):
        assert g.update(i, free, None)
    assert g.update(frame, free, None)
    assert g.clear_frames <= 1


def test_disabled_recovery_holds_after_permanent_loss(api):
    g = api.p.CrossingGuard(recover=False)
    g.update(0, api.p.Evidence("occupied", "occupied"), True)
    for i in range(1, 31):
        assert g.update(i, api.p.Evidence("clear", "clear", 8), None)
    assert g.reason == "lost_track" and g.release_frame is None


def test_no_use_of_ground_truth_agents(api):
    pm = SimpleNamespace(agent_vehicles=[object()], static_obstacles=[])
    sensor = SimpleNamespace(perception_model=pm)
    with pytest.raises(RuntimeError, match="Ground-truth"):
        api.s.CrossingObservations.perceive(sensor)


@pytest.mark.parametrize("frame,stamp", [(8, 1.0), (7, 1.05)])
def test_rig_rejects_unpaired_data(api, frame, stamp):
    streams = [queue.Queue(), queue.Queue()]
    streams[0].put(SimpleNamespace(frame=7, timestamp=1.0))
    streams[1].put(SimpleNamespace(frame=frame, timestamp=stamp))
    rig = SimpleNamespace(world=SimpleNamespace(session=SimpleNamespace(frame=7)), streams=streams)
    with pytest.raises(RuntimeError, match="frame|timestamps"):
        api.s.Rig.read(rig)
