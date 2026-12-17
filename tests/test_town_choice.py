"""The Town10 policy is blind to the scripted outcomes and future incident times."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_town_choice")


@pytest.fixture
def trial(runner):
    model = runner.api.ForkSelector((8.2, -6.9, 4.3), 0.2, 0.05)
    obj = runner.scenario.TownChoice(model, "model", "request")
    yield obj
    obj.job.close()


def scan(x, lane=0.0):
    return np.c_[np.full(12, x), lane + np.linspace(-0.8, 0.8, 12)]


def test_survey_valid(trial):
    plan = trial.snapshot.build(lambda path, _: path)
    assert plan is not None
    assert tuple(plan[0]) == (0, 0)
    assert tuple(plan[-1]) == (72, 0)
    assert plan[:, 1].max() == pytest.approx(3.5)


def test_velocity_and_side_gate(trial):
    for i in range(12):
        tracks = trial.observe(0, scan(16 + 1.65 * i * 0.05))
    assert tracks[0]["speed"] == pytest.approx(1.65)
    assert trial.clear == 12
    trial.observe(0, np.vstack([scan(18), scan(11, 3.5)]))
    assert trial.clear == 0


@pytest.mark.parametrize("packet", [None, (2, scan(10)), (3, scan(np.nan)), (3, np.empty((0, 2)))])
def test_missing_scan_brakes(trial, packet):
    trial.observe(0, scan(12))
    report, _, target = trial.decide(3, (0, 0, 0, 0), packet)
    assert target == 0 and report["reason"] == "missing_scan"
    assert not trial.samples and trial.clear == 0


def test_blocked_during_preparation(trial, runner):
    trial.tick = runner.scenario.REQUEST
    trial.job.state = "pending"
    trial.job.poll = lambda: trial.job.state
    for _ in range(12):
        tracks = trial.observe(0, scan(16))
    trial.select(tracks, 0)
    assert trial.wait == 1 and trial.road is None
    trial.job.state = "ready"
    tracks = trial.observe(0, np.vstack([scan(16), scan(12, 3.5)]))
    trial.select(tracks, 0)
    assert trial.road == "main" and trial.events[-1]["model"] is None


def test_branch_stops_for_new_obstacle(trial, runner):
    trial.road = "branch"
    trial.path = runner.scenario.survey()
    report, _, target = trial.decide(3, (30, 3.5, 0, 2), (3, scan(35, 3.5)))
    assert target == 0 and report["reason"] == "yield"


def test_terminal_hold(trial, runner):
    trial.road = "main"
    for i in range(10):
        trial.decide(i, (71.6, 0, 0, 0), (i, scan(85)))
    assert trial.dwell == 10
    trial.decide(10, (71.6, 0, 0, 0.12), (10, scan(85)))
    assert trial.dwell == 0


@pytest.mark.parametrize(
    "failure", ["contact", "deadline", "speed", "outside", "unfinished", "clearance"]
)
def test_scoring(runner, failure):
    row = dict(
        road="main", reason="goal", pose=[72, 0, 0, 0], gaps=dict(leader=8), margin=0.7, dwell=10
    )
    rows = [row] * runner.scenario.REQUEST
    assert not runner.evaluate(rows, [])["errors"]
    if failure == "contact":
        row["gaps"]["leader"] = 0
    if failure == "deadline":
        rows += [row] * 641
    if failure == "speed":
        row["pose"][-1] = 3.1
    if failure == "outside":
        row["margin"] = -0.01
    if failure == "unfinished":
        row["dwell"] = 9
    if failure == "clearance":
        row["gaps"]["leader"] = 0.49
    assert failure in runner.evaluate(rows, [])["errors"]


def test_parallel_leader_blocks_return_until_six_clear_scans(trial, runner):
    trial.road = "branch"
    trial.path = runner.scenario.survey()
    report, _, speed = trial.decide(1, (46, 3.5, 0, 0), (1, scan(46)))
    assert report["reason"] == "merge_wait" and speed == 0
    for frame in range(2, 7):
        _, _, speed = trial.decide(frame, (46, 3.5, 0, 0), (frame, scan(65)))
        assert speed == 0
    _, _, speed = trial.decide(7, (46, 3.5, 0, 0), (7, scan(65)))
    assert trial.merging and speed > 0
