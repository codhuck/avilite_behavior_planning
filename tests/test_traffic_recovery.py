"""Tracking gaps must not confer right of way or transfer an ambiguous identity."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "recovery_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env)
    name = env.load_plugin().__name__
    return SimpleNamespace(
        s=importlib.import_module(name + ".scenarios.traffic_recovery"),
        p=importlib.import_module(name + ".perception.crossing_tracks"),
    )


def lead(**kwargs):
    return dict(
        dict(id=9, position=0.0, speed=2.0, lane=3.25, length=4.0, age=0.0, hits=7, sigma=0.08),
        **kwargs,
    )


@pytest.mark.parametrize(
    "fields", [dict(age=0.2), dict(hits=2), dict(speed=0), dict(speed=-1.0), dict(sigma=3.0)]
)
def test_no_departure_on_unconfirmed_progress(api, fields):
    policy = api.s.GapPolicy()
    decision = policy.step([lead(**fields)], -11, 0.0, 1)
    assert decision.veto == (9,) and decision.limit == 0


def test_follow_and_stop(api):
    p = api.s.GapPolicy()
    start = p.step([lead()], -11, 0.0, 1)
    assert not start.veto and start.limit == 3.0
    watch = p.step([lead(speed=1.4)], -9, 2.0, 1)
    assert not watch.veto and 0 < watch.limit < 2.0
    brake = p.step([lead(speed=0.0)], -7, 3.0, 1)
    assert brake.veto and brake.limit == 0.0
    assert p.step([lead(speed=0.0)], -7, 0.0, 1).veto
    assert not p.step([lead()], -11, 0.0, 1).veto


def test_missing_lead_and_other_lane(api):
    p = api.s.GapPolicy()
    other = lead(lane=-3.25, id=99, speed=0.0)
    assert p.step([other], -10, 0.0, 1).limit is None
    assert not p.step([lead(), other], -11, 1.0, 1).veto
    assert p.step([other], -11, 1.0, 1).veto == (9,)
    assert p.step([lead(id=10)], -11, 1.0, 1).veto == (9,)
    assert p.step([lead(id=10), lead()], -11, 1.0, 1).veto == ()


def test_mirror_uses_same_bounds(api):
    for side in (-1, 1):
        p = api.s.GapPolicy()
        assert p.step([lead(lane=side * 3.25)], -11, 0.0, side).limit == 3.0
        assert p.step([lead(lane=side * 3.25, position=-4.0)], -11, 3.0, side).veto


def cross(api, seconds=6.0, speed=0.0, bus=True, others=(), end=None):
    m = api.s.ScreenMemory()
    d = api.p.Detection
    for i in range(25):
        m.step(0.05 * i, [d(4.5, speed * 0.05 * i, 4.0, 30)], -11.0, 0.0)
    for i in range(1, int(seconds * 20)):
        m.step(1.2 + 0.05 * i, [d(0, 0.0, 10.0, 50)] if bus else [], -11.0, 0.0)
    pending = m.unresolved.copy()
    target = speed * (1.2 + seconds) if end is None else end
    out = m.step(1.2 + seconds, [d(4.5, target, 4.0, 30), *others], -11.0, 0.0)
    return m, pending, [t for t in out if t["lane"] == 4.5]


@pytest.mark.parametrize("speed", [0.0, 0.45, -0.52])
def test_reidentify_after_bus(api, speed):
    m, pending, out = cross(api, speed=speed)
    assert pending == {1}
    assert m.recovered == [1] and out[0]["id"] == 1
    assert out[0]["hits"] == 1 and out[0]["speed"] == 0
    assert not m.unresolved


@pytest.mark.parametrize("params", [dict(bus=False), dict(end=7.0), dict(seconds=11.0)])
def test_no_match_without_support(api, params):
    m, _, out = cross(api, **params)
    assert not m.recovered and out[0]["id"] != 1


def test_ambiguous_reappearance(api):
    m, _, out = cross(api, others=[api.p.Detection(4.5, 1.9, 4.0, 40)])
    assert not m.recovered
    assert m.unresolved == {1}
    assert len({t["id"] for t in out}) == 2
    assert all(t["id"] != 1 for t in out)


def test_repeated_timestamps(api):
    m = api.s.ScreenMemory()
    m.step(0.0, [], -10.0, 0.0)
    with pytest.raises(ValueError):
        m.step(0.0, [], -10.0, 0.0)


def test_stop_go_and_scenario_pairs(api):
    cases = list(api.s.cases())
    assert len(cases) == 24 and len(set(c.name for c in cases)) == 24
    for a, b in zip(cases[::2], cases[1::2]):
        assert api.s.replace(a, name=b.name, revised=True) == b
    d = api.s.travel
    assert d(-1.0, 2.0, 0.0) == 0
    assert d(7.0, 2.0, 2.5) == d(9.5, 2.0, 2.5)
    assert d(10.0, 2.0, 2.5) > d(9.5, 2.0, 2.5)


def test_memory_timeout_is_not_permission(api):
    m, pending, out = cross(api, seconds=11.0)
    assert pending == m.unresolved == {1}
    assert out[0]["id"] != 1


def test_acceleration_after_controller_replacement(api):
    from avlite.c30_control.c31_control_model import ControlCommand

    task = object.__new__(api.s.FollowingTask)
    ex = SimpleNamespace(
        perception=SimpleNamespace(limit=1.0),
        pm=SimpleNamespace(ego_vehicle=SimpleNamespace(velocity=2.0)),
        motion_holds={},
        controller=SimpleNamespace(cte_v_sum=10.0),
    )
    for _ in range(2):
        cmd = ControlCommand(steer=0.2, acceleration=1.0)
        filtered = task.filter_command(ex, cmd, 0.05)
        assert filtered.steer == 0.2 and filtered.acceleration == -2.0
        assert cmd.acceleration == 1.0
        assert ex.controller.cte_v_sum == 0
        ex.controller = SimpleNamespace(cte_v_sum=2.0)
    brake = ControlCommand(acceleration=-4.0)
    assert task.filter_command(ex, brake, 0.05).acceleration == -4.0
    ex.motion_holds["test"] = "wait"
    assert task.filter_command(ex, cmd, 0.05).acceleration < 0


def test_stability_pairs_change_only_the_policy(api):
    cases = list(api.s.stability_cases())
    assert len(cases) == len({c.name for c in cases}) == 32
    for control, trial in zip(cases[::2], cases[1::2]):
        assert not control.stable and trial.stable
        assert trial.revised and api.s.replace(control, name=trial.name, stable=True) == trial


@pytest.mark.parametrize("side", [1, -1])
def test_sparse_far_face_does_not_make_a_second_bus(api, side):
    d = api.p.Detection
    old = api.s.ScreenMemory(resolve_fragments=False)
    current = api.s.ScreenMemory()
    for i in range(24):
        ds = [d(0, side * 12.04, 10, 1103)]
        # Two consecutive split measurements from the recorded bus stop.
        if i in (20, 21):
            ds.insert(0, d(0, side * (15.07 if i == 20 else 14.64), 10, 18))
        before = old.step(i / 20, ds, -2.0, 0.0)
        after = current.step(i / 20, ds, -2.0, 0.0)
        assert len(after) == 1 and after[0]["id"] == 1
        assert not api.p.conflict(after[0], -2, side, False)
        if i == 21:
            assert len(before) == 2 and any(api.p.conflict(t, -2, side, False) for t in before)


@pytest.mark.parametrize(
    "lane,pos,length,points",
    [
        (0, 24, 10, 17),  # second bus, sparse but physically distinct
        (0, 9, 10, 17),  # never discard the nearer bus
        (4.5, 15, 10, 17),  # adjacent lane
        (0, 15, 10, 500),  # ambiguous evidence
        (0, 20, 4, 18),  # car beyond a bus
        (0, -12, 10, 17),
    ],
)
def test_keep_distinct_measurements(api, lane, pos, length, points):
    d = api.p.Detection
    ds = [d(0, 12, 10, 1100), d(lane, pos, length, points)]
    for order in (ds, ds[::-1]):
        memory = api.s.ScreenMemory()
        tracks = memory.step(0.05, order, -11.0, 0.0)
        assert len(tracks) == 2


def test_cruise_boundary_and_integral(api):
    from avlite.c30_control.c31_control_model import ControlCommand

    task = object.__new__(api.s.FollowingTask)
    ex = SimpleNamespace(
        perception=SimpleNamespace(stable=True),
        pm=SimpleNamespace(ego_vehicle=SimpleNamespace(velocity=2.65)),
        motion_holds={},
        controller=SimpleNamespace(cte_v_sum=-10.35, cte_velocity=-0.35),
    )
    values = []
    for cap in [2.999, 3.0, 3.001]:
        ex.perception.limit = min(3, cap)
        ex.perception.ceiling = cap
        ex.controller.cte_v_sum = -10.35
        cmd = ControlCommand(steer=-0.1, acceleration=1.45)
        result = task.filter_command(ex, cmd, 0.05)
        assert ex.controller.cte_v_sum == pytest.approx(-10)
        assert result.steer == cmd.steer and result.acceleration <= cmd.acceleration
        values.append(result.acceleration)
    assert values == pytest.approx([0.698, 0.7, 0.702])
    ex.perception.stable = False
    assert task.filter_command(ex, cmd, 0.05) == cmd


def test_continuous_cap_preserves_the_hard_stop(api):
    gap = api.s.GapPolicy()
    choice = gap.step([lead(position=20)], -11, 2, 1)
    assert choice.ceiling > choice.limit == 3
    for tracks in ([lead(position=-5)], [lead(age=0.05)], []):
        choice = gap.step(tracks, -11, 2.8, 1)
        assert choice.veto and choice.limit == choice.ceiling == 0


@pytest.mark.parametrize("side", [1, -1])
def test_end_on_fragment_near_rear_of_bus(api, side):
    d = api.p.Detection
    m = api.s.ScreenMemory()
    base = 3.5
    bus = d(0, base + side * 12.04, 10, 1117)
    echo = d(0, base + side * 18.14, 10, 15)
    last = d(0, base + side * 21.9, 10, 15)
    tracks = m.step(0.05, [last, echo, bus], -2, base)
    assert sorted(t["position"] for t in tracks) == sorted([bus.position, last.position])


def test_missing_lead_keeps_veto_after_handover(api):
    policy = api.s.GapPolicy()
    assert policy.step([lead(position=2)], -11, 2, 1).ceiling > 3
    decision = policy.step([], -10, 2, 1)
    assert decision.veto == (9,) and decision.ceiling == 0


def test_weak_second_bus_uses_recent_history(api):
    d = api.p.Detection
    m = api.s.ScreenMemory()
    for i in range(10):
        tracks = m.step(i / 20, [d(0, 10, 10, 1900), d(0, 23, 10, 35)], -3, 0)
    for t in (0.5, 0.55, 0.6):
        tracks = m.step(t, [d(0, 10, 10, 1900), d(0, 23, 10, 22), d(0, 25.1, 10, 13)], -3, 0)
        assert [x["id"] for x in tracks] == [1, 2]
    tracks = m.step(0.65, [d(0, 10, 10, 1900), d(0, 25.1, 10, 13)], -3, 0)
    assert len(tracks) == 2 and tracks[1]["age"] > 0
    tracks = m.step(1.0, [d(0, 10, 10, 1900), d(0, 25.1, 10, 13)], -3, 0)
    assert any(t["age"] == 0 and t["position"] > 24 for t in tracks)
