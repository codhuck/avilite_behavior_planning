"""The deadline must never change the test pad or grant a gap by itself."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("audit_traffic_shortcut")


def make(tool, name="early-pace"):
    case = next(c for c in tool.suite.cases() if c.name == name)
    return tool.suite.ShortcutTrial(case)


def track(**changes):
    return dict(
        dict(id=4, lane=3.25, length=4.0, position=0.0, speed=0.0, hits=8, age=0.0, sigma=0.08),
        **changes,
    )


@pytest.mark.parametrize("name", ["early-pace", "queue-pace", "restart-pace", "reserve-lead-pace"])
def test_candidate_keeps_goal_start_and_cancellation_margin(tool, name):
    sim = make(tool, name)
    policy = sim.sensor.follow
    alt = policy.alternate
    assert np.array_equal(alt[:16], sim.nominal[:16])
    assert np.array_equal(alt[-4:], sim.nominal[-4:])
    assert 52 < LineString(alt).length < sim.line.length
    assert sim.area.equals(sim.line.buffer(4))
    assert sim.area.covers(LineString(alt).buffer(1.5))
    car = sim.ex.pm.ego_vehicle
    car.width, car.length = 2.0, 4.0
    assert tool.suite.cancellation_speed_limit(alt, car, 3, 0.5, sim.area) == 3


@pytest.mark.parametrize(
    "change",
    [
        dict(speed=-0.5),
        dict(age=0.05),
        dict(hits=5),
        dict(sigma=0.3),
        dict(speed=3),
        dict(position=float("nan")),
        dict(speed=float("nan")),
        dict(lane=-3.25),
        dict(position=-5),
        dict(id=5),
    ],
)
def test_reject_fast_untrusted_and_irrelevant_leads(tool, change):
    policy = make(tool).sensor.follow
    policy.pending = {4}
    assert not policy.request([track(**change)], 1, -11, 0, 2.3, 24)


def test_choose_once_only_while_stopped_before_entry(tool):
    policy = make(tool).sensor.follow
    policy.pending = {4}
    car = track(speed=1.6)
    assert not policy.request([car, track(id=5)], 1, -11, 0, 2.3, 24)
    assert not policy.request([car], 1, -11, 0.1, 2.3, 24)
    assert not policy.request([car], 1, -8, 0, 2.3, 24)
    assert not policy.request([car], 1, -11, 0, 2.3, 50)
    assert policy.request([car], 1, -11, 0, 2.3, 24)
    policy.select()
    assert not policy.request([car], 1, -11, 0, 2.3, 24)
    assert policy.pending == {4}


def test_refusal_preserves_previous_path(tool, monkeypatch):
    sim = make(tool)
    s = sim.sensor
    s.hold = False
    s.u, s.speed = -11.0, 0.0
    s.tracks = [track()]
    s.follow.pending = {4}
    original = sim.skills.routes[sim.action]
    monkeypatch.setattr(tool.suite, "cancellation_speed_limit", lambda *a: 2.55)
    sim.choose(dict(action="yield", state="RUNNING", time=2.3))
    assert sim.choice == "cancellation" and not s.follow.inside
    assert sim.skills.routes[sim.action] is original


@pytest.mark.parametrize("bad", [[], [track(age=0.05)], [track(speed=-1)], [track(position=-5)]])
def test_pacing_keeps_original_veto(tool, bad):
    policy = make(tool).sensor.follow
    policy.select()
    policy.ego_v = 0.0
    assert not policy.step([track(speed=1.8)], -11, 1, 1).veto
    assert policy.step(bad, -11, 2.8, 1).veto


def test_stop_envelope_for_admitted_leader(tool):
    policy = make(tool).sensor.follow
    policy.select()
    policy.ego_v = 0.0
    for u in np.linspace(-11.0, -6.0, 101):
        d = policy.step([track(speed=1.85)], u, 2, 1)
        if not d.veto:
            assert d.limit <= 3
            assert 0.4 * d.limit + d.limit**2 / 6 <= -u - 5 - 0.16 + 1e-8


def test_bound_checks_actual_spacing(tool):
    policy = make(tool).sensor.follow
    rows = [
        dict(time=0.05, ego_u=-11.0, labels=[]),
        dict(
            time=0.1,
            ego_u=-10.98,
            separated=False,
            labels=[dict(actor=3, lane=3.25, position=-10.0)],
        ),
    ]
    with pytest.raises(ValueError, match="Following bound"):
        tool.cut_bound(policy, rows, 1)


def test_matrix_preserves_original_traffic(tool):
    for c in tool.suite.cases():
        old = next(p for p in tool.suite.prior() if p.name == c.name.rsplit("-", 1)[0] + "-new")
        assert all(getattr(c, k) == v for k, v in vars(old).items() if k != "name")
