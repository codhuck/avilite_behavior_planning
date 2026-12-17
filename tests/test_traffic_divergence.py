"""CARLA pad regressions for side measurements and ending longitudinal following."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("audit_traffic_divergence")


def lead(**changes):
    return dict(
        dict(lane=3.25, position=30.0, length=4.0, speed=1.5, sigma=0.08, age=0.0, id=3, hits=20),
        **changes,
    )


def make(audit, name="early-new"):
    return next(c for c in audit.suite.cases() if c.name == name)


@pytest.mark.parametrize("side", (1, -1))
def test_release_needs_six_scans_and_is_reversible(audit, side):
    policy = audit.make_policy(replace(make(audit), side=side))
    policy.ego_v = 0.0
    t = lead(lane=side * 3.25)
    for _ in range(6):
        assert policy.step([t], 0, 2, side).limit is not None
        assert not policy.separated
    assert policy.step([t], 0, 2, side).limit is None
    assert policy.separated
    assert policy.step([dict(t, position=15)], 0, 2, side).limit is not None
    assert not policy.separated and policy.streak == 0


@pytest.mark.parametrize(
    "change", [dict(age=0.05), dict(speed=-1), dict(id=7), dict(position=7.0), None]
)
def test_loss_reversal_or_new_conflict_withdraw_permission(audit, change):
    p = audit.make_policy(make(audit))
    p.ego_v = 0.0
    for _ in range(8):
        p.step([lead()], 0, 2.9, 1)
    assert p.separated
    decision = p.step([] if change is None else [lead(**change)], 0, 2.9, 1)
    assert decision.veto and not p.separated


def test_rejoining_route_and_multiple_tracks(audit):
    gate = audit.scene.Crossing(0, 0, 0)
    x = np.linspace(0, 50, 501)
    y = np.interp(x, [0, 15, 32, 48], [0, 12, 12, 3.25])
    p = audit.suite.RouteFollowing(np.c_[x, y], gate)
    p.ego_v = 12
    for _ in range(10):
        p.step([lead()], 15, 1, 1)
    assert not p.separated
    p = audit.make_policy(make(audit))
    p.ego_v = 0
    for _ in range(10):
        p.step([lead(), lead(id=7, position=40)], 0, 1, 1)
    assert not p.separated


def test_position_and_spacing_are_checked(audit):
    p = audit.make_policy(make(audit))
    p.ego_v = 0
    assert p.clear(lead(), 0)
    assert not p.clear(lead(position=24), 0)
    assert not p.clear(lead(), 100)
    p.ego_v = 2.5
    assert not p.clear(lead(), 0)
    p = audit.suite.RouteFollowing([[0, 0], [8, 0]], audit.scene.Crossing(0, 0, 0))
    p.ego_v = 0
    assert not p.clear(lead(), 0)


def face(n=60, width=1.5, y=4.2, z=0.9):
    return np.c_[np.linspace(-width / 2, width / 2, n), np.full(n, -y), np.full(n, z)]


@pytest.mark.parametrize("side", (1, -1))
def test_dense_end_face_without_full_body(audit, side):
    gate = audit.scene.Crossing(0, 0, 0)
    (t,) = audit.suite.detect_faces(face(y=side * 4.2), np.eye(4), gate)
    assert t.lane == 0 and t.length == 4 and t.position == pytest.approx(side * 5.9)


@pytest.mark.parametrize(
    "cloud",
    [face(n=8), face(width=0.35), face(z=0), face(y=0.8), face(y=np.nan), None],
)
def test_no_track_from_weak_or_invalid_returns(audit, cloud):
    assert not audit.suite.detect_faces(cloud, np.eye(4), audit.scene.Crossing(0, 0, 0))


def test_expiry_is_not_clearance(audit):
    mod = importlib.import_module(
        audit.suite.__package__.split(".")[0] + ".perception.crossing_tracks"
    )
    memory = audit.suite.SideMemory()
    d = mod.Detection(0, 5.9, 4.0, 70)
    for i in range(10):
        tracks = memory.step(i * 0.05, [d], 0, 0)
    key = tracks[0]["id"]
    assert not memory.step(5.0, [], 0, 0)
    assert key in memory.unresolved
    for i in range(1, 6):
        memory.step(5 + i * 0.05, [d], 0, 0)
        assert key in memory.unresolved
    memory.step(5.3, [d], 0, 0)
    assert key not in memory.unresolved


def test_paired_experiments(audit):
    cases = list(audit.suite.cases())
    assert len(cases) == len({c.name for c in cases}) == 30
    for a, b in zip(cases[::2], cases[1::2]):
        assert not a.updated and replace(a, updated=True, name=b.name) == b


def test_deadline_certificate_is_conditional(audit):
    c = make(audit)
    p = audit.make_policy(c)
    u, v = p.uv[48]
    rows = [dict(time=i / 20, ego_u=u, ego_v=v, labels=[], separated=False) for i in range(1, 481)]
    result = audit.bound(c, rows)
    assert result["misses_in_corridor"] and result["earliest_in_corridor"] > 24
    rows[10]["separated"] = True
    assert not audit.bound(c, rows)["misses_in_corridor"]
    assert not audit.bound(make(audit, "waiting-new"), rows)


def test_end_face_does_not_replace_detected_bus(audit):
    (obj,) = audit.suite.detect_faces(face(z=2.8), np.eye(4), audit.scene.Crossing(0, 0, 0))
    assert obj.length == 10.0 and obj.position == pytest.approx(9.2)
