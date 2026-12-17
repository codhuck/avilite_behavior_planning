"""Separate the experiment horizon, optional schedule and ability to move."""

import importlib
from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("audit_lead_link")


def test_no_implicit_schedule(tool):
    timed = list(tool.suite.cases(24.0))
    default = list(tool.suite.cases())
    assert len(timed) == len(default) == 16
    assert all(c.deadline is None for c in default)
    assert all(replace(c, deadline=24.0) == t for c, t in zip(default, timed))
    assert tool.suite.HORIZON_S * tool.suite.HZ == 2400
    closed = next(c for c in default if c.name == "closed-linked")
    assert min(closed.departure, closed.remove_at) > tool.suite.HORIZON_S
    assert tool.suite.LinkTrial(default[0]).spec.deadline is None


@pytest.mark.parametrize("deadline", [-1, float("nan"), float("inf")])
def test_reject_invalid_schedule(tool, deadline):
    with pytest.raises(ValueError):
        list(tool.suite.cases(deadline))


def test_untimed_choice_uses_access_and_estimated_gain(tool):
    fork = importlib.import_module("check_traffic_fork").suite

    def select(speed, *, deadline=None, duration=21, clear=True, certified=True, elapsed=2):
        leader = dict(lane=3.25, speed=speed, age=0, hits=10, sigma=0.1, position=1)
        return fork.choose_road([leader], 1, clear, certified, elapsed, 54, duration, deadline)

    assert select(0).reason == "stopped_lead"
    assert select(0, elapsed=65).road == "branch"
    assert select(1.2).reason == "shorter_eta"
    assert select(1.2, deadline=40).reason == "main_on_schedule"
    assert select(1.2, duration=35).road == "main"
    assert select(0, clear=False).road == "main"
    assert select(0, certified=False).road == "main"
    assert not fork.schedule_risk(select(0), False, None)
    assert not fork.deadline_missed(200.0, (0.0, 0.0), (50.0, 0.0), None)
    assert fork.deadline_missed(200.0, (0.0, 0.0), (50.0, 0.0), 24.0)


def row(i, **changes):
    result = dict(
        frame=i,
        time=i * 0.05,
        action="follow",
        state="RUNNING",
        arrival=False,
        speed=0.0,
        observed_speed=0.0,
        outage="",
        branch_active=True,
        recovery={},
        entry={"status": "clear"},
        streak=6,
        sent_accel=1.0,
        veto=[],
        tracks=[],
        unresolved=[],
        interlock=None,
        miss_known=None,
        risk_since=None,
    )
    result.update(changes)
    return result


def blocked(i, status="clear", margin=2.0, **changes):
    return row(
        i,
        action="yield",
        recovery=dict(blocked=True, candidate=dict(status=status), occupied=100, margin=margin),
        entry=dict(status="occupied"),
        sent_accel=-3.0,
        interlock=-3.0,
        streak=0,
        **changes,
    )


def test_stall_needs_contiguous_requests(tool):
    monitor = tool.ProgressMonitor(20)
    for i in range(1, 40):
        monitor.update(row(i))
    assert monitor.summary()["no_motion_s"] is None
    for i in range(41, 80):
        monitor.update(row(i))
    assert monitor.summary()["no_motion_s"] is None
    monitor.update(row(80))
    assert monitor.summary()["no_motion_s"] == 4.0
    monitor.update(row(81, speed=0.5))
    assert monitor.summary()["last_cause"] == "moving"
    assert monitor.summary()["longest_stop_s"] == 2.0


@pytest.mark.parametrize(
    "change",
    [
        dict(outage="cloud"),
        dict(observed_speed=0.2),
        dict(speed=0.3),
        dict(arrival=True),
        dict(state="COMPLETE"),
        dict(streak=5),
        dict(sent_accel=-3.0),
        dict(action="yield"),
        dict(entry=dict(status="occupied")),
        dict(branch_active=False),
    ],
)
def test_no_false_stall(tool, change):
    monitor = tool.ProgressMonitor(20)
    for i in range(1, 101):
        monitor.update(row(i, **change))
    assert monitor.summary()["no_motion_s"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(status="occupied"),
        dict(status="unknown"),
        dict(margin=None),
        dict(margin=0.9),
        dict(unresolved=[2]),
        dict(tracks=[dict(id=1)]),
        dict(outage="cloud"),
    ],
)
def test_visible_or_uncertain_obstacle_is_not_a_stale_veto(tool, change):
    monitor = tool.ProgressMonitor(20)
    for i in range(1, 81):
        monitor.update(blocked(i, veto=[1], **change))
    assert monitor.summary()["lost_lead_s"] is None
    assert monitor.summary()["no_motion_s"] is None


def test_stale_veto_is_reported_without_mutating_decision(tool):
    monitor = tool.ProgressMonitor(20)
    for i in range(1, 41):
        r = blocked(i, veto=[1], tracks=[dict(id=3)])
        monitor.update(r)
        assert r["veto"] == [1] and r["sent_accel"] == -3
    assert monitor.summary()["lost_lead_s"] == 2.0
    assert monitor.summary()["no_motion_s"] is None


def test_reopening_after_old_cutoff(tool):
    rows = [blocked(i, status="occupied") for i in range(1, 1201)]
    rows.append(row(1201, speed=0.2))
    rows.append(row(1202, arrival=True, state="COMPLETE"))
    res = tool.progress_metrics(
        rows, dict(valid=True, finish=True, finish_s=60.10, obstacle_s=0.05), None
    )
    assert res["outcome"] == "finished" and not res["finish_by_45"]
    assert res["longest_stop_s"] == res["both_blocked_s"] == 60
    assert res["brake_delay_s"] == 0 and res["resumed_s"] == pytest.approx(60.05)
    assert res["no_motion_s"] is None


def test_waiting_at_limit_and_invalid_do_not_count_as_success(tool):
    rows = [blocked(i, status="occupied") for i in range(1, 2401)]
    result = dict(valid=True, finish=False, finish_s=None, obstacle_s=0.05)
    res = tool.progress_metrics(rows, result, None)
    assert res["outcome"] == "waiting_for_clearance" and res["duration_s"] == 120.0
    assert not res["finish_by_45"]
    assert tool.progress_metrics(rows, dict(result, valid=False), None)["outcome"] == "invalid"
    rows[-1]["risk_since"] = 24.0
    with pytest.raises(ValueError, match="Schedule warning"):
        tool.progress_metrics(rows, result, None)


def test_hold_does_not_permit_creep_or_release_before_reopening(tool):
    cases = {c.name: c for c in tool.suite.cases()}
    rows = [row(i, x=0.0, y=0.0, returned=False, action="yield") for i in range(120, 1202)]
    rows[-1].update(speed=1.0, action="follow")
    assert tool.held_while_blocked(rows, cases["loss-linked"]) is None
    assert tool.held_while_blocked(rows, cases["busy-linked"])
    assert not tool.held_while_blocked(rows, cases["closed-linked"])
    rows[50]["x"] = 0.2
    assert not tool.held_while_blocked(rows, cases["busy-linked"])
