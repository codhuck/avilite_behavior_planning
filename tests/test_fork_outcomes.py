"""Forecasts must be causal, separate from motion admission and count failed trials."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    prefix = importlib.import_module("check_traffic_fork").plugin.__name__
    return importlib.import_module(prefix + ".planning.fork_outcomes")


def query(api, speed=0.0, age=0, clear=True, delay=0.0):
    t = dict(lane=3.25, position=2, speed=speed, age=age, hits=6, sigma=0.1)
    return api.candidates([t], 1, clear, True, 51, 22, delay)


def test_missing_track_and_blocked_turn(api):
    assert not query(api, age=1)
    assert set(query(api, clear=False)) == {"main"}
    assert api.ForkOutcomes([], []).predict(query(api)["main"], 2, 30) is None


def test_censoring_and_support(api):
    model = api.ForkOutcomes(
        [
            api.Observation("main", False, 4, 8, True),
            api.Observation("main", False, None, None, False),
            api.Observation("main", True, 0, 1, True),
        ],
        [],
    )
    y = model.predict(query(api)["main"], 2, 30)
    assert (y.support, y.finished) == (2, 1)
    assert y.p_finish == y.p_success_by_deadline == y.p_clear == 0.5
    assert y.finish_s.median == pytest.approx(24.4)
    assert y.clearance_s.median == 8
    assert model.predict(query(api, speed=2)["main"], 2, None).clearance_s.median == 11


def test_preparation_once_and_rejected_finish(api):
    model = api.ForkOutcomes(
        [
            api.Observation("branch", False, 0, None, True),
            api.Observation("branch", False, 0, None, False),
        ],
        [],
    )
    ready = model.predict(query(api)["branch"], 2, 24)
    late = model.predict(query(api, delay=2)["branch"], 2, 24)
    assert ready.p_success_by_deadline == 0.5
    assert ready.p_finish > ready.p_success_by_deadline > late.p_success_by_deadline
    assert late.finish_s.median == ready.finish_s.median + 2
    assert late.clearance_s is late.p_clear is None
    assert model.predict(query(api)["branch"], 30, None).finish_s is None
    with pytest.raises(ValueError):
        model.predict(query(api)["branch"], 0, 46)


def test_terminal_distinct_rest_and_handshake(api):
    model = api.ForkOutcomes([], [api.StopSample(1, 0.98, 1.0, 0.3, 0.5)])
    stop = model.terminal(1, 0.96, 1)
    assert stop.rest_s.median == pytest.approx(0.28)
    assert stop.complete_s.median == pytest.approx(0.48)
    assert model.terminal(5, 4.9, 2) is None
    with pytest.raises(ValueError):
        model.terminal(1, 0.9, float("nan"))


def test_observer_uses_only_present_inputs(api):
    scenario = importlib.import_module(api.__name__.replace(".planning.", ".scenarios."))
    model = api.ForkOutcomes([api.Observation("main", False, 4, 10, True)], [])
    sim = SimpleNamespace(
        spec=SimpleNamespace(preparation=0.0, side=1, deadline=30),
        nominal=[(55, 0)],
        line=SimpleNamespace(length=51, project=lambda p: 0),
        branch_line=SimpleNamespace(project=lambda p: 0),
        profile=SimpleNamespace(duration=lambda p: 22),
    )
    obs = dict(
        time=2,
        proposal={},
        streak=6,
        matches=6,
        x=0,
        y=0,
        tracks=[dict(lane=3.25, position=2, speed=0, age=0, hits=6, sigma=0.1)],
    )
    a = scenario.ForkObserver(model)
    event = a.observe(sim, obs)
    assert event["actions"]["main"]["support"] == 1
    assert event["actions"]["branch"] is None
    assert not a.observe(sim, obs)
    assert event == scenario.ForkObserver(model).observe(
        sim, dict(obs, labels="secret", proposal={"road": "branch"})
    )


def test_interval_calibration_groups_both_routes_and_rejects_test_data(api):
    shadow = importlib.import_module("check_fork_shadow")
    rows = [
        dict(
            split="stress",
            name=f"{i}-{road}",
            road=road,
            actual_s=20.0,
            actions={road: {"finish_s": {"median": 20 + (i if road == "main" else 0)}}},
        )
        for i in range(5)
        for road in ("main", "branch")
    ]
    assert shadow.calibration(rows) == {"finish": 4}
    with pytest.raises(ValueError):
        shadow.calibration([dict(rows[0], split="live")])
    model = api.ForkOutcomes([api.Observation("branch", False, 0, None, True)], [], {"finish": 4})
    result = model.predict(query(api)["branch"], 22, 44)
    assert result.finish_band == (18, 23)
    assert result.clearance_band is None


def test_final_stop_ignores_temporary_standstill(api):
    audit = importlib.import_module("audit_fork_outcomes")
    rows = [dict(time=i, speed=v, state="RUNNING") for i, v in enumerate([0, 1, 0, 1, 0.01, 0])]
    assert audit.sustained_stop(rows) is None
    rows[-1]["state"] = "COMPLETE"
    assert audit.sustained_stop(rows) == 4
    rows[-1]["speed"] = 0.3
    with pytest.raises(ValueError):
        audit.sustained_stop(rows)


def test_no_leakage_from_an_unavailable_action(api):
    model = api.ForkOutcomes([api.Observation("main", False, None, None, True)], [])
    result = model.predict(query(api)["main"], 2, 30)
    assert result.finish_s is result.clearance_s is None
    assert result.p_finish == result.p_clear == 0.25
    assert result.p_success_by_deadline == 0.25
    assert model.predict(query(api)["branch"], 2, 30) is None


def test_throttle_rebound_resets_completion(api, monkeypatch):
    shadow = importlib.import_module("check_fork_shadow")
    trial = shadow.scene.ForecastTrial(next(shadow.checks()), api.ForkOutcomes([], []))
    skills = trial.skills
    skills.active = trial.action
    skills.request_id = 1
    skills.arrival = True
    req = SimpleNamespace(request_id=1)
    monkeypatch.setattr(skills, "_check_owner", lambda ex: None)
    monkeypatch.setattr(shadow.scene.ForkSkills, "poll", lambda self, ex, request: "complete")
    ego = SimpleNamespace(x=0.0, y=0.0, theta=0.0, velocity=0.0)
    ex = SimpleNamespace(
        pm=SimpleNamespace(ego_vehicle=ego), world=SimpleNamespace(get_ego_state=lambda: ego)
    )
    for i, speed in enumerate((0.008, 0.003, 0.203, 0.009, 0.006, 0.004)):
        ex.elapsed_sim_time = i * 0.05
        ego.velocity = speed
        result = skills.poll(ex, req)
        assert result == ("complete" if i == 5 else None)


def test_recalibration_pairs_final_stop_and_executor_completion(api):
    calibration = importlib.import_module("calibrate_fork_stops")
    rows = [
        dict(time=0.05 * i, speed=v, state="RUNNING")
        for i, v in enumerate([1, 0, 1, 1, 0, 0, 0, 0])
    ]
    for row, mark in zip(rows, api.LANDMARKS):
        row["forecast"] = dict(terminal=[dict(landmark=mark, distance=mark, speed=row["speed"])])
    with pytest.raises(ValueError, match="confirmed stop"):
        calibration.samples(rows)
    rows[-1]["state"] = "COMPLETE"
    points = calibration.samples(rows)
    assert len(points) == 4
    assert points[0].rest == pytest.approx(0.20)
    assert points[0].complete == pytest.approx(0.35)
    with pytest.raises(ValueError, match="Incomplete terminal"):
        calibration.samples(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        calibration.samples([rows[0], *rows])
