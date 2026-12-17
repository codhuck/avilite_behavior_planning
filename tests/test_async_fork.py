"""Concurrency and admission regression tests for the measured fork."""

import importlib
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_async_fork").suite


@pytest.fixture
def trial(api):
    case = next(c for c in api.cases() if c.name == "early-early")
    sim = api.AsyncForkTrial(case, None)
    try:
        yield sim
    finally:
        sim.job.close()


def test_fork_matrix_has_no_injected_timers(api):
    cases = list(api.cases())
    assert len({c.name for c in cases}) == len(cases) == 21
    assert {c.preparation for c in cases} == {0.0}
    with pytest.raises(ValueError):
        api.AsyncForkTrial(replace(cases[0], preparation=0.5), None)


def test_nonblocking_poll_and_single_owner(trial):
    entered, release = Event(), Event()

    def factory(path, speed):
        entered.set()
        release.wait(5)
        return path.copy()

    job = trial.job
    job.factory = factory
    snapshot = trial.snapshot()
    job.start(snapshot)
    try:
        assert entered.wait(3)
        assert job.poll() == "pending"
        assert job.take(snapshot) is None
        with pytest.raises(RuntimeError):
            job.start(snapshot)
    finally:
        release.set()
    job.future.result(timeout=3)
    assert np.array_equal(job.take(snapshot), trial.sensor.scan.path)
    assert job.take(snapshot) is None
    assert job.timing["worker"] != job.timing["owner"]
    assert (
        job.timing["submitted_ns"]
        <= job.timing["started_ns"]
        <= job.timing["finished_ns"]
        <= job.timing["observed_ns"]
    )


@pytest.mark.parametrize("change", ["points", "boundary", "width", "length", "speed", "clearance"])
def test_no_reuse_after_geometry_or_vehicle_change(trial, change):
    original = trial.snapshot()
    job = trial.job
    job.start(original)
    job.future.result(timeout=3)
    value = getattr(original, change)
    modified = value + b"x" if isinstance(value, bytes) else value + 0.05
    assert job.take(replace(original, **{change: modified})) is None
    assert job.state == "stale"
    assert job.take(original) is None


def test_worker_cannot_observe_later_edits(trial):
    original = trial.snapshot()
    points = trial.sensor.scan.path
    expected = points.copy()
    points[1, 0] += 0.001
    assert original != trial.snapshot()
    plan = original.build(lambda path, speed: path)
    assert not plan.flags.writeable
    assert np.array_equal(expected, plan)


def test_exception_never_publishes_route(trial):
    def broken(*args):
        raise ValueError("broken builder")

    job = trial.job
    job.factory = broken
    job.start(trial.snapshot())
    with pytest.raises(ValueError):
        job.future.result(timeout=3)
    assert job.take(trial.snapshot()) is None
    assert job.state == "failed" and job.timing["error"] == "ValueError"
    job.close()
    assert job.poll() == "closed"


@pytest.mark.parametrize("bad", ["streak", "matches", "hold", "frame", "motion"])
def test_ready_branch_still_needs_live_admission(trial, monkeypatch, bad):
    job = trial.job
    job.start(trial.snapshot())
    job.future.result(timeout=3)
    assert job.poll() == "ready"
    s = trial.sensor
    s.streak = 5 if bad == "streak" else 6
    s.matches = 5 if bad == "matches" else 6
    s.hold = bad == "hold"
    s.frame = {"frame": 66}
    s.last_frame = 65 if bad == "frame" else 66
    monkeypatch.setattr(trial.task, "stopped", lambda ex: bad != "motion")
    assert trial.install_branch() == "unconfirmed"
    assert not s.branch and job.state == "ready"


def test_controlled_rejection_retains_previous_plan(trial, monkeypatch):
    s = trial.sensor
    s.streak = s.matches = 6
    s.hold = False
    s.frame = {"frame": 14}
    s.last_frame = 14
    s.veto = False
    monkeypatch.setattr(trial.task, "stopped", lambda ex: True)
    monkeypatch.setattr(trial.skills, "_route_check", lambda *a, **kw: "obstacle")
    old_area = trial.skills.drivable
    old_route = trial.skills.routes[trial.action]
    trial.job.start(trial.snapshot())
    trial.job.future.result(timeout=3)
    assert trial.job.poll() == "ready"
    assert trial.install_branch() == "obstacle"
    assert trial.skills.drivable is old_area and trial.skills.routes[trial.action] is old_route
    assert not s.branch


@pytest.mark.parametrize("change", ["obstruction", "moving_leader", "timeout"])
def test_reconsider_choice_while_worker_is_busy(trial, monkeypatch, change):
    s = trial.sensor
    s.streak = s.matches = 6
    s.hold = False
    s.u, s.speed = -11.0, 0.0
    s.tracks = [dict(lane=3.25, speed=0.0, age=0, hits=8, sigma=0.1, position=1.0)]
    monkeypatch.setattr(trial.task, "stopped", lambda ex: True)
    monkeypatch.setattr(s.follow, "request", lambda *args: False)
    release = Event()

    def factory(*args):
        release.wait(5)
        return object()

    trial.job.factory = factory
    first = dict(time=2.3, action="yield", state="RUNNING", x=0.0, y=0.0)
    try:
        trial.choose(first)
        assert first["deferred"] and trial.pick is None
        if change == "obstruction":
            s.streak = 0
        if change == "moving_leader":
            s.tracks[0]["speed"] = 3.0
        later = dict(first, time=3.35 if change == "timeout" else 2.35)
        trial.choose(later)
        assert not later["deferred"] and not s.branch
        if change == "timeout":
            assert trial.pick["install"] == "timeout"
        else:
            assert trial.pick["road"] == "main"
    finally:
        release.set()
    trial.job.future.result(timeout=3)
    trial.choose(dict(later, time=3.4))
    assert not s.branch and trial.job.state != "consumed"


def test_static_denial_is_not_an_exception(trial):
    snapshot = replace(trial.snapshot(), speed=6)
    trial.job.start(snapshot)
    trial.job.future.result(timeout=3)
    assert trial.job.poll() == "rejected"
    assert trial.job.take(snapshot) is None
