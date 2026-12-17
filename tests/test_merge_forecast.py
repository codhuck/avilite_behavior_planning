"""Checks of stopped decisions with a projected return gap."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_town_choice")


def predict(runner, *, wait=0.0, **kwargs):
    inputs = dict(rear=17.4, speed=1.63, sigma=0.002, gate=46, distance=46, budget=32, dt=0.05)
    ranking = runner.api.Ranking("branch", 36.97, 26.55 + wait, wait)
    return runner.scenario.merge.predict_return(ranking, **(inputs | kwargs))


def test_replay_original_missed_merge(runner):
    value = predict(runner)
    assert value.conflict and value.road == "main"
    assert value.arrival_s == pytest.approx(18.2)
    assert value.free_branch_s == pytest.approx(29.55)
    assert value.clearance_s > value.arrival_s
    assert 38 < value.branch_s < 40


def test_wait_charged_only_once(runner):
    initial = predict(runner)
    pending = predict(runner, wait=0.15)
    assert pending.branch_s == pytest.approx(initial.branch_s)
    assert pending.arrival_s == pytest.approx(initial.arrival_s + 0.15)
    assert pending.delay_s == pytest.approx(initial.delay_s - 0.15)
    assert predict(runner, wait=0.15, speed=0).branch_s == pytest.approx(29.70)


def test_project_whole_approach(runner):
    # At the gate the lead front is 9 m behind. Earlier it obstructs
    # the start of the approach. A single end-point test misses this.
    obj = predict(runner, rear=33 - 18.2, speed=1)
    assert obj.rear_at_gate_m + 4 < 46 - 8
    assert obj.conflict and obj.road == "main"


def test_static_obstruction_and_open_return(runner):
    held = predict(runner, speed=0, rear=41)
    assert held.branch_s is None and held.road == "main"
    for speed in (0, 0.4, 2.7):
        obj = predict(runner, speed=speed)
        assert obj.road == "branch" and not obj.conflict
        assert obj.delay_s == 0


def test_same_motion_different_distance(runner):
    near = predict(runner, speed=0.7, distance=40, gate=40)
    far = predict(runner, speed=0.7, distance=52, gate=52)
    assert near.road == "main" and far.road == "branch"
    assert near.arrival_s < far.arrival_s


@pytest.mark.parametrize("field", ["speed", "sigma", "gate", "rear", "budget", "distance", "dt"])
def test_bad_input(runner, field):
    with pytest.raises(ValueError):
        predict(runner, **{field: float("nan")})


@pytest.mark.parametrize("goal", [66, 72, 78])
def test_corridor_still_valid(runner, goal):
    policy = runner.scenario.TownChoice(None, "merge", "early", goal=goal)
    try:
        path = policy.snapshot.build(lambda path, _: path)
        assert np.allclose(path[-1], [goal, 0])
        assert policy.gate == goal - 26
        assert np.isclose(np.diff(path[:, 0]).max(), 0.25)
    finally:
        policy.job.close()


def test_occupied_entry_overrides_forecast(runner):
    model = runner.api.ForkSelector((8.2, -6.9, 4.3), 0.2, 0.05)
    trial = runner.scenario.TownChoice(model, "merge", "request")
    points = np.array([[16, 0]] * 12 + [[11, 3.5]] * 12)
    try:
        for n in range(1, runner.scenario.REQUEST + 1):
            trial.decide(n, (0, 0, 0, 0), (n, points))
        assert trial.road == "main"
        assert trial.events[0]["forecast"] is None
    finally:
        trial.job.close()


def test_pending_decision_rechecks_current_motion(runner):
    model = runner.api.ForkSelector((8.2, -6.9, 4.3), 0.2, 0.05)
    trial = runner.scenario.TownChoice(model, "merge", "request")
    trial.tick = runner.scenario.REQUEST
    trial.clear = 12
    trial.job.state = "pending"
    trial.job.poll = lambda: trial.job.state
    leader = dict(lane=3.5, position=-11.6, speed=0.4, hits=12, sigma=0.002, age=0)
    try:
        trial.select([leader], 0)
        assert trial.wait == 1 and trial.road is None
        trial.tick += 1
        trial.job.state = "ready"
        trial.select([dict(leader, speed=1.63)], 0)
        assert trial.road == "main" and trial.path is None
        assert [e["forecast"]["conflict"] for e in trial.events] == [False, True]
    finally:
        trial.job.close()


@pytest.mark.parametrize("clear,expected", [(0, "main"), (10, "branch")])
def test_probe_only_takes_an_admitted_path(runner, clear, expected):
    model = runner.api.ForkSelector((8.2, -6.9, 4.3), 0.2, 0.05)
    trial = runner.scenario.TownChoice(model, "probe", "early")
    try:
        trial.tick = runner.scenario.REQUEST
        trial.clear = clear
        trial.job.start(trial.snapshot)
        trial.job.future.result(timeout=5)
        trial.select([dict(lane=3.5, position=-11.6, speed=2.6, hits=12, sigma=0.002, age=0)], 0)
        assert trial.road == expected and trial.events[0]["requested"] == expected
    finally:
        trial.job.close()
