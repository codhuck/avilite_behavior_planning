"""Stopped fork decisions, geometry, sensor freshness and deadline monitoring."""

import importlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("audit_traffic_fork")


def trial(tool, name="early-adaptive"):
    c = next(c for c in tool.suite.cases() if c.name == name)
    return tool.suite.ForkTrial(c)


def tracks(**changes):
    near = dict(id=3, lane=3.25, position=0.0, speed=0.0, sigma=0.08, hits=8, age=0.0, length=4.0)
    far = dict(near, id=4, lane=-3.25, position=4.0, speed=1.45)
    return [dict(near, **changes), far]


@pytest.mark.parametrize(
    "name", ["early-adaptive", "queue-adaptive", "restart-adaptive", "reserve-lead-adaptive"]
)
def test_separate_network_and_original_goal(tool, name):
    sim = trial(tool, name)
    p = sim.sensor.scan.path
    assert np.array_equal(p[[0, -1]], sim.nominal[[0, -1]])
    assert not sim.area.covers(sim.branch_line)
    assert sim.network.covers(sim.branch_line.buffer(1.5))
    assert sim.area.equals(sim.line.buffer(4))
    assert sim.spec.speed == 3
    assert 52 < sim.branch_line.length < 54
    ego = sim.ex.pm.ego_vehicle
    ego.width, ego.length = 2.0, 4.0
    assert tool.suite.cancellation_speed_limit(p, ego, 3.0, 0.5, sim.network) == 3.0
    assert tool.suite.lane_margin(p, sim.sensor.gate, tracks()) > 1


def test_both_sides_same_turn_cost(tool):
    left, right = trial(tool), trial(tool, "mirror-adaptive")
    assert np.allclose(left.sensor.scan.path * [1, -1], right.sensor.scan.path)
    assert left.profile.duration(0) == pytest.approx(right.profile.duration(0))
    assert left.profile.duration(0) > left.branch_line.length / 3
    assert left.profile.duration(10) > left.profile.duration(20)
    with pytest.raises(ValueError):
        left.profile.duration(float("nan"))


@pytest.mark.parametrize(
    "change",
    [
        {"age": 0.05},
        {"speed": float("nan")},
        {"speed": -0.5},
        {"length": 5},
        {"hits": 5},
        {"id": 4},
        {"position": float("inf")},
        {"sigma": 0.21},
        {"lane": -3.25},
    ],
)
def test_malformed_or_uncertain_tracks_never_grant_margin(tool, change):
    sim = trial(tool)
    assert tool.suite.lane_margin(sim.sensor.scan.path, sim.sensor.gate, tracks(**change)) is None


def test_approaching_queue_and_straight_continuation(tool):
    sim = trial(tool)
    assert tool.suite.lane_margin(sim.sensor.scan.path, sim.sensor.gate, tracks(position=-3)) < 1
    assert tool.suite.lane_margin(sim.nominal, sim.sensor.gate, tracks()) < 1


@pytest.mark.parametrize("mode", ["branch", "adaptive", "main"])
@pytest.mark.parametrize("free,confirmed", [(False, True), (True, False), (False, False)])
def test_deadline_cannot_override_entry(tool, mode, free, confirmed):
    choice = tool.suite.choose_road(tracks(), 1, free, confirmed, 2.0, 54.0, 21.0, 5.0, mode)
    assert choice.road == "main"


def test_delay_changes_preference_and_not_clearance(tool):
    decide = tool.suite.choose_road
    rolling = tracks(speed=1.2, position=2.0)
    quick = decide(rolling, 1, True, True, 2.3, 53.0, 21.5, 26.0)
    slow = decide(rolling, 1, True, True, 2.3, 53.0, 26.0, 26.0)
    assert quick.road == "branch"
    assert slow.road == "main"
    assert slow.main_eta == quick.main_eta
    assert slow.reason == "no_time_gain"
    assert tool.suite.schedule_risk(slow, False, 26.0)
    assert not tool.suite.schedule_risk(quick, True, 26.0)
    fast = decide(tracks(speed=3.0), 1, True, True, 2.3, 53.0, 21.5, 24.0)
    assert fast.reason == "main_on_schedule"


@pytest.mark.parametrize(
    "points", [[[0, 0], [0, 0], [1, 2]], [[0, 0]], [[0, 0], [1, 0], [2, float("nan")]]]
)
def test_bad_path_rejected(tool, points):
    for factory in (tool.suite.BranchScan, tool.suite.TravelProfile):
        with pytest.raises(ValueError):
            factory(points)


def test_time_bound_strict_and_optimistic(tool):
    missed = tool.suite.deadline_missed
    assert not missed(10.0, (0.0, 0.0), (30.8, 0.0), 20.0)
    assert missed(10.05, (0.0, 0.0), (30.8, 0.0), 20.0)
    assert not missed(20.0, (0.0, 0.0), (0.0, 0.8), 20.0)
    for cap in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            missed(10.0, (0.0, 0.0), (30.0, 0.0), 20.0, cap)


def strips():
    return np.array(
        [[x, -y, 0.0] for x in range(4, 13, 2) for y in (-1.15, 0, 1.15) for _ in range(2)]
    )


def test_three_strips_and_elevated_returns(tool):
    scan = tool.suite.BranchScan(np.c_[np.arange(21.0), np.zeros(21)])
    mount = np.eye(4)
    ground = strips()
    entry = scan.measure(ground, mount)
    assert entry.status == "clear" and entry.covered == entry.required == 15
    assert scan.measure(ground[2:], mount).status == "unknown"
    for n, expected in [(1, "unknown"), (2, "unknown"), (3, "occupied")]:
        cloud = np.vstack([ground, [[7.0, 0.0, 0.8]] * n])
        assert scan.measure(cloud, mount).status == expected
    mount[0, 3] = 18.0
    end = scan.measure(ground[:6], mount)
    assert end.status == "clear" and end.required == 3
    assert scan.measure(ground[:4], mount).status == "unknown"


@pytest.mark.parametrize(
    "cloud,mount",
    [
        (None, np.eye(4)),
        (strips(), None),
        (np.empty((0, 3)), np.eye(4)),
        (np.ones((4, 2)), np.eye(4)),
        (strips(), np.zeros((4, 4))),
        (np.array([[np.nan, 0.0, 0.0]]), np.eye(4)),
    ],
)
def test_unusable_cloud_is_not_clear(tool, cloud, mount):
    assert trial(tool).sensor.scan.measure(cloud, mount).status == "unknown"


def stopped(sim, monkeypatch):
    s = sim.sensor
    s.hold = False
    s.tracks = [dict(t, lane=t["lane"] * s.side) for t in tracks()]
    s.streak = s.matches = 6
    s.u = -11.4
    s.speed = 0.0
    monkeypatch.setattr(sim.task, "stopped", lambda ex: True)
    return dict(action="yield", state="RUNNING", time=2.3, x=0.6, y=0.0)


def test_revalidate_after_preparation(tool, monkeypatch):
    sim = trial(tool, "transient-adaptive")
    row = stopped(sim, monkeypatch)
    sim.choose(row)
    assert sim.proposal["road"] == "branch" and sim.pick is None
    sim.sensor.streak = 0
    sim.choose(dict(row, time=3.25))
    assert sim.pick is None
    sim.choose(dict(row, time=3.3))
    assert sim.pick["road"] == "main" and sim.pick["reason"] == "entry_unconfirmed"
    sim.sensor.streak = 50
    sim.choose(dict(row, time=4.0))
    assert not sim.sensor.branch


@pytest.mark.parametrize("condition", ["rolling", "committed", "held", "passed", "insufficient"])
def test_no_install_while_unsafe(tool, monkeypatch, condition):
    sim = trial(tool)
    row = stopped(sim, monkeypatch)
    if condition == "rolling":
        sim.sensor.speed = 0.03
    elif condition == "committed":
        sim.committed = True
    elif condition == "held":
        sim.sensor.hold = True
    elif condition == "passed":
        sim.sensor.u = -5.0
    else:
        sim.sensor.matches = 5
    sim.choose(row)
    assert not sim.sensor.branch
    assert sim.pick is None or sim.pick["road"] == "main"


def test_failure_keeps_original_geometry(tool, monkeypatch):
    sim = trial(tool)
    plan = sim.skills.routes[sim.action]
    area = sim.area
    monkeypatch.setattr(tool.suite, "cancellation_speed_limit", lambda *a: 3.0)
    monkeypatch.setattr(sim.skills, "_route_check", lambda *a, **kw: "blocked")
    monkeypatch.setattr(sim, "context", lambda ex: None)
    sim.sensor.veto = []
    sim.sensor.hold = True
    assert sim.install_branch() == "blocked"
    assert sim.skills.routes[sim.action] is plan
    assert sim.skills.drivable is area
    assert not sim.sensor.branch


def test_manifest_contains_matched_actors_and_timing(tool):
    cases = list(tool.suite.cases())
    assert len(set(c.name for c in cases)) == len(cases)
    groups = {}
    for c in cases:
        group = c.name.rsplit("-", 1)[0]
        groups.setdefault(group, []).append(c)
    for members in groups.values():
        base = members[0]
        assert {c.strategy for c in members} == (
            {"main", "branch", "adaptive", "unpriced"}
            if base.preparation
            else {"main", "branch", "adaptive"}
        )
        assert all(replace(c, name=base.name, strategy=base.strategy) == base for c in members)
    assert len(tool.manifest()["cases"]) == len(cases)


def test_incomplete_results_cannot_be_reported(tool, tmp_path):
    tool.save(tmp_path / "manifest.json", tool.manifest())
    with pytest.raises(ValueError, match="Missing or extra"):
        tool.run(tmp_path)


@pytest.mark.parametrize(
    "warm,delay,expected", [(False, 0.5, 0.5), (True, 0.5, 0.0), (True, 1.0, 0.35)]
)
def test_early_work_only_reduces_the_outstanding_timer(tool, monkeypatch, warm, delay, expected):
    preparation = importlib.import_module("check_fork_preparation").suite
    c = next(c for c in preparation.cases() if c.prefetch == warm and c.preparation == delay)
    sim = preparation.PreparationTrial(c)
    row = stopped(sim, monkeypatch)
    sim.sensor.hold = True
    sim.choose(dict(row, time=1.65))
    assert sim.spec == c and sim.pick is None and sim.proposal is None
    sim.sensor.hold = False
    monkeypatch.setattr(sim, "install_branch", lambda: "clear")
    sim.choose(row)
    assert sim.spec == c
    assert row["outstanding"] == pytest.approx(expected)
    assert sim.proposal["ready_at"] == pytest.approx(2.30 + expected)
    assert (sim.pick is None) == (expected > 0)


def test_speculative_work_cannot_use_a_stale_admission(tool, monkeypatch):
    preparation = importlib.import_module("check_fork_preparation").suite
    c = next(c for c in preparation.cases() if c.prefetch)
    sim = preparation.PreparationTrial(c)
    row = stopped(sim, monkeypatch)
    sim.choose(dict(row, time=1.65, action="follow"))
    assert sim.started is not None
    sim.sensor.streak = 0
    sim.choose(row)
    assert row["outstanding"] == 0.0
    assert not sim.sensor.branch and sim.pick["reason"] == "entry_unconfirmed"


@pytest.mark.parametrize(
    "change",
    [dict(age=0.1), dict(speed=math.nan), dict(hits=2), dict(position=12.0), dict(sigma=0.5)],
)
def test_preparation_needs_recent_track(tool, change):
    prepare = importlib.import_module("check_fork_preparation").suite.may_prepare
    assert not prepare(tracks(**change), 1, 3)
    assert not prepare(tracks(), 1, 2)
    assert prepare(tracks(), 1, 3)


def test_preparation_clock_rejects_forged_head_start(tool):
    c = next(
        c for c in importlib.import_module("check_fork_preparation").suite.cases() if c.prefetch
    )
    frame = dict(
        time=1.65, tracks=tracks(), streak=4, proposal=None, build_start=1.0, outstanding=None
    )
    with pytest.raises(ValueError, match="Preparation clock"):
        tool.preparation_delay(c, [frame])


def test_interrupted_sensor_sequence_invalidates_both_counters(tool, monkeypatch):
    sim = trial(tool)
    s = sim.sensor
    s.frame = dict(frame=10, cloud=strips(), mount=np.eye(4))
    s.scan = tool.suite.BranchScan(np.c_[np.arange(21.0), np.zeros(21)])
    s.tracks = tracks()
    monkeypatch.setattr(tool.suite.DivergenceObservations, "perceive", lambda *a: None)
    monkeypatch.setattr(tool.suite, "lane_margin", lambda *a: 1.5)
    for i in range(10, 16):
        s.frame["frame"] = i
        s.perceive()
    assert s.streak == s.matches == 6
    s.frame["frame"] = 17
    s.perceive()
    assert s.streak == s.matches == 1
    s.frame["cloud"] = None
    s.perceive()
    assert s.streak == 0


def test_control_families_match(tool):
    runner = importlib.import_module("check_fork_preparation")
    cases = list(runner.suite.cases())
    assert len(runner.manifest()["cases"]) == len(cases)
    for a, b in zip(cases[::2], cases[1::2]):
        assert a.prefetch != b.prefetch and replace(a, name=b.name, prefetch=b.prefetch) == b


@pytest.mark.parametrize("accel,expected", [(2.0, -3.0), (0.0, -3.0), (-4.0, -4.0)])
@pytest.mark.parametrize("reason", ["obstruction", "stale", "drift"])
def test_first_invalid_tick_vetoes_old_throttle(tool, reason, accel, expected):
    from avlite.c30_control.c31_control_model import ControlCommand

    sim = trial(tool)
    s = sim.sensor
    s.branch = True
    s.limit = None
    s.streak = 0 if reason == "obstruction" else 8
    s.frame = {"frame": 30}
    s.last_frame = 29 if reason == "stale" else 30
    sim.ex.pm.ego_vehicle.x = 0.0
    sim.ex.pm.ego_vehicle.y = -0.6 if reason == "drift" else 0.0
    sim.ex.motion_holds = {}
    output = sim.task.filter_command(sim.ex, ControlCommand(steer=0.2, acceleration=accel), 0.05)
    assert output.acceleration == expected and output.steer == 0.2
    assert sim.task.interlock == accel and sim.task.governor is None


@pytest.mark.parametrize("strategy", ["main", "adaptive", "branch"])
def test_first_warning_survives_the_stopped_choice(tool, monkeypatch, strategy):
    sim = trial(tool, "urgent-" + strategy)
    row = stopped(sim, monkeypatch)
    monkeypatch.setattr(sim, "install_branch", lambda: "geometry")
    sim.risk = sim.missed = 0.05
    sim.choose(row)
    assert sim.proposal["time"] == 2.3
    assert sim.risk == sim.missed == 0.05


def comparison_arm(group, method, finish, elapsed, deadline=24.0):
    return dict(
        group=group,
        method=method,
        split="development",
        elapsed=elapsed,
        deadline=deadline,
        preparation=0.0,
        finish=finish,
        success=finish and elapsed <= deadline,
    )


def test_pairing_keeps_nonfinishers_without_using_timeout_as_travel_time(tool):
    rows = [
        comparison_arm("wait", "main", False, 45),
        comparison_arm("wait", "adaptive", True, 23),
        comparison_arm("late", "adaptive", True, 29),
        comparison_arm("late", "main", True, 24),
    ]
    result = tool.paired(rows, "adaptive", "main")
    assert result["gained"] == ["wait"]
    assert result["lost"] == ["late"]
    assert result["pairs"] == 2 and result["both_finished"] == 1
    assert result["rows"][0]["saved_s"] is None
    assert result["median_saved_s"] == -5.0
    assert tool.paired(rows, "adaptive", "unpriced")["pairs"] == 0


@pytest.mark.parametrize("fault", ["missing", "deadline", "duplicate", "preparation"])
def test_unmatched_comparisons_are_rejected(tool, fault):
    a = comparison_arm("test", "adaptive", True, 23)
    b = comparison_arm("test", "main", True, 23)
    rows = [a, b]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(a)
    else:
        b[fault] += 1
    with pytest.raises(ValueError):
        tool.paired(rows, "adaptive", "main")


@pytest.mark.parametrize("accel", [2.0, -4.0])
def test_corridor_release_only_reduces_open_cruise(tool, accel):
    from avlite.c30_control.c31_control_model import ControlCommand

    check = importlib.import_module("check_fork_release")
    cases = list(check.suite.cases())
    assert len(cases) == 8 and len({c.name for c in cases}) == 8
    sim = check.suite.ReleaseTrial(cases[0])
    sim.ex.motion_holds = {}
    sim.sensor.limit = None
    sim.sensor.follow.inside = True
    sim.ex.pm.ego_vehicle.velocity = 2.8
    sim.task.previous_speed = 2.7
    cmd = sim.task.filter_command(sim.ex, ControlCommand(steer=0.1, acceleration=accel), 0.05)
    assert cmd.steer == 0.1
    assert cmd.acceleration == pytest.approx(min(accel, 0.84))
    row = dict(
        inside=True,
        branch=False,
        limit=None,
        release_governor=sim.task.release,
        sent_accel=cmd.acceleration,
    )
    assert check.check_release([row]) == int(accel > 0)
    with pytest.raises(ValueError):
        check.check_release([dict(row, sent_accel=cmd.acceleration + 0.1)])
