"""Stopped route changes on the two-road CARLA fixture, without a server."""

import importlib
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_fork_recovery").suite


def trial(suite, name="persistent-recover"):
    return suite.ReturnTrial(next(c for c in suite.cases() if c.name == name))


def vote(gate, frame, **changes):
    state = dict(blocked=True, stopped=True, clear=True, identity=((-3.25, 1), (3.25, 2)))
    return gate.update(frame, **{**state, **changes})


@pytest.mark.parametrize(
    "failure",
    [
        dict(clear=False),
        dict(stopped=False),
        dict(identity=()),
        dict(identity=((3.25, 7), (-3.25, 8))),
    ],
)
def test_requires_six_same_tracks_at_rest(suite, failure):
    gate = suite.RecoveryGate()
    assert not any([vote(gate, i) for i in range(39)])
    assert not vote(gate, 39, **failure)
    assert not any([vote(gate, i) for i in range(40, 45)])
    assert vote(gate, 45)


@pytest.mark.parametrize("next_frame", [12, 39, 41])
def test_gap_repeated_frame_and_rewind_discard_history(suite, next_frame):
    gate = suite.RecoveryGate()
    for i in range(40):
        assert vote(gate, i) == (i == 39)
    assert not vote(gate, next_frame)
    assert gate.occupied <= 1
    assert not vote(gate, 42)


def test_clearing_or_losing_branch_resets_the_blockage(suite):
    gate = suite.RecoveryGate()
    for i in range(38):
        assert not vote(gate, i)
    assert not vote(gate, 38, blocked=False)
    assert gate.clear == gate.occupied == 0
    for i in range(39, 78):
        assert not vote(gate, i)
    assert vote(gate, 78)


@pytest.mark.parametrize("side", [-1, 1])
def test_return_preserves_start_tangent_and_destination(suite, side):
    s = trial(suite, "persistent-recover" if side == -1 else "mirror-recover")
    pose = (2.14, 0.31 * side, 0.18 * side)
    path = suite.return_path(pose, s.nominal, side, s.network)
    assert np.allclose(path[0], pose[:2])
    assert abs(math.atan2(*(path[1] - path[0])[::-1]) - pose[2]) < 0.04
    assert np.array_equal(path[-2:], s.nominal[-2:])
    assert np.all(np.diff(path[:, 0]) > 0)
    assert s.network.covers(LineString(path).buffer(math.hypot(2, 1) + 1))
    assert suite.cancellation_speed_limit(path, s.ex.pm.ego_vehicle, 3, 0.5, s.network) > 0


def test_island_never_becomes_drivable_by_waiting(suite):
    forbidden = trial(suite, "island-recover")
    permitted = trial(suite, "connector-recover")
    pose = (4.98, -4.66, -1.19)
    forbidden._prepare(pose)
    assert forbidden.exit_scan is None
    permitted._prepare(pose)
    assert permitted.exit_scan is not None
    assert not forbidden.network.covers(LineString(permitted.exit_scan.path))
    assert forbidden.actors_at(12) == permitted.actors_at(12)


@pytest.mark.parametrize("pose", [(0, 0, 0), (4, -4, 1.2), (5, -4, -1.9), (4, np.nan, -1), (2, -1)])
def test_invalid_pose_does_not_generate_motion(suite, pose):
    sim = trial(suite)
    assert suite.return_path(pose, sim.nominal, -1, sim.network) is None


def test_positive_only_far_detection(suite):
    path = np.column_stack((np.arange(0, 32, 0.1), np.zeros(320)))
    scan = suite.ObstructionScan(path)
    mount = np.eye(4)
    ground = np.array(
        [[x, y, 0.0] for x in range(4, 14, 2) for y in [-1.15, 0.0, 1.15] for _ in range(2)]
    )
    obstacle = np.array([[20 + 0.1 * i, 0.0, 1.0] for i in range(6)])
    full = np.vstack((ground, obstacle))
    assert suite.BranchScan(path).measure(full, mount).status == "clear"
    assert scan.measure(full, mount).status == "occupied"
    assert scan.measure(ground, mount).status == "clear"
    assert scan.measure(np.zeros((0, 3)), mount).status == "unknown"
    assert scan.measure(None, mount).status == "unknown"
    assert scan.measure(full, mount * np.nan).status == "unknown"


def test_controls_differ_only_in_policy(suite):
    cases = {c.name: c for c in suite.cases()}
    assert len(cases) == len(list(suite.cases()))
    for name, c in cases.items():
        group, arm = name.rsplit("-", 1)
        if arm == "recover":
            continue
        assert (
            replace(c, name=group + "-recover", policy="recover", strategy="adaptive")
            == cases[group + "-recover"]
        )


@pytest.mark.parametrize("accel", [4.0, -5.0])
def test_return_limiter_never_weakens_braking(suite, accel):
    from avlite.c30_control.c31_control_model import ControlCommand

    sim = trial(suite)
    sim.sensor.branch = True
    sim.sensor.streak = 9
    sim.sensor.frame = {"frame": 6}
    sim.sensor.last_frame = 6
    sim.ex.pm.ego_vehicle.velocity = 2.3
    sim.ex.motion_holds = {}
    sim.task.previous_speed = 2.1
    sim.task.cap = 2.55
    cmd = sim.task.filter_command(sim.ex, ControlCommand(steer=0.1, acceleration=accel), 0.05)
    assert cmd.steer == 0.1 and cmd.acceleration == pytest.approx(min(0.0, accel))


def test_veto_discards_proposal_without_changing_the_world(suite, monkeypatch):
    sim = trial(suite)
    s = sim.sensor
    sim.pick = {"time": 2.0}
    s.branch = True
    s.speed = 0.0
    sim.ex.ego_state.theta = -0.18
    sim.ex.pm.ego_vehicle.velocity = 0.0
    s.tracks = [
        dict(lane=lane, id=i, position=20.0, hits=10, sigma=0.1, length=4.0, speed=1.0, age=0)
        for i, lane in enumerate([-3.25, 3.25])
    ]
    s.veto = []
    s.entry = suite.ObstructionScan(np.array([[0, 0], [1, 0], [2, 0]])).measure(None, None)
    s.entry = replace(s.entry, status="occupied", required=15, covered=15, raised=10)
    monkeypatch.setattr(sim.task, "stopped", lambda ex: True)
    monkeypatch.setattr(sim, "context", lambda ex: SimpleNamespace())
    monkeypatch.setattr(
        suite.BranchScan, "measure", lambda *args: replace(s.entry, status="clear", raised=0)
    )
    monkeypatch.setattr(sim.skills, "_route_check", lambda *args, **kwargs: "cancel")
    row = dict(x=2.14, y=-0.31, action="yield", state="RUNNING")
    old = sim.skills.routes[sim.action]
    world = sim.actors_at(14)
    for i in range(40):
        s.last_frame = i
        s.frame = dict(frame=i, cloud=None, mount=None)
        sim.choose(row)
    assert sim.log["reason"] == "cancel"
    assert sim.skills.routes[sim.action] is old and not sim.returned
    monkeypatch.setattr(sim.skills, "_route_check", lambda *args, **kwargs: "clear")
    s.last_frame = s.frame["frame"] = 40
    sim.choose(row)
    assert sim.returned and sim.skills.routes[sim.action] is not old
    assert sim.actors_at(14) == world
    assert sim.sensor.branch_line is not sim.branch_line
