"""Regression checks for the opt-in longitudinal CARLA experiment."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def tracker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from _bootstrap import load_plugin

    package = load_plugin().__name__
    return importlib.import_module(package + ".scenarios.recovery_carla").SpeedTracker()


def test_tracking_residual_and_reset(tracker):
    _, brake = tracker.effort(14, -2.5, 0.0)
    assert tracker.target == pytest.approx(13.875)
    assert tracker.effort(14, -2.5, 0.0)[1] > brake
    # No carry-over from braking when the speed request changes sign.
    assert tracker.effort(14, 0.5, 0.0) == pytest.approx((0.28 * 0.92, 0.0))
    assert tracker.target == pytest.approx(14.025)


def test_stagnation_does_not_wind_up(tracker):
    for _ in range(100):
        throttle, brake = tracker.effort(10.0, -5.0, 0.0)
        assert throttle == 0 and 0 < brake <= 0.8
    assert tracker.target == pytest.approx(9.25)
    tracker.effort(0, -5, 0)
    assert tracker.target == 0


@pytest.mark.parametrize("grade", [-0.2, 0.0, 0.2])
def test_limits_and_exclusion(tracker, grade):
    for acceleration in [2.4, 1.0, -0.01, -5, -2, 0, 2.4]:
        throttle, brake = tracker.effort(8.0, acceleration, grade)
        assert 0 <= throttle <= 0.95 and 0 <= brake <= 0.8
        assert throttle * brake == 0
        if acceleration < 0:
            assert throttle == 0


@pytest.mark.parametrize(
    "bad", [(-1, 0, 0), (float("nan"), 0, 0), (8, float("inf"), 0), (8, 0, float("nan"))]
)
def test_invalid_measurement(tracker, bad):
    with pytest.raises(ValueError):
        tracker.effort(*bad)
    assert tracker.target is None


@pytest.fixture
def study(tracker):
    return importlib.import_module(type(tracker).__module__.rsplit(".", 1)[0] + ".recovery_study")


@pytest.mark.parametrize("end", [19.95, 20.01, float("nan"), float("inf")])
def test_inconsistent_observation_end(study, end):
    with pytest.raises(ValueError, match="Observation"):
        study.drive(None, "tree", None, None, observe_until=end)


@pytest.mark.parametrize(
    "speed, end, outcome",
    [(8.75, 25.0, "complete"), (8.5, 20.0, "timeout"), (8.5, 25.0, "late")],
)
def test_extra_observation_time_keeps_deadline(study, speed, end, outcome):
    class Road:
        contact = False

        def observe(self, t, trial):
            return study.Scene(t, speed * t, 0, speed, 0, speed, ())

        def step(self, steer, acceleration, t, trial):
            pass

    trial = study.Trial.generate("mixed", 316700)
    result = study.drive(trial, "tree", None, Road(), observe_until=end)
    assert result["reason"] == outcome
    assert result["success"] == (outcome == "complete")
    assert result["time"] == pytest.approx(20.6 if outcome == "late" else 20.0)


def test_cruise_projection(tracker):
    from analyze_feedback import cruise_projection

    assert cruise_projection(5, 9.8, 1) == pytest.approx(6.2)
    assert cruise_projection(5, 9.8, 3) == pytest.approx(24.6)
    assert cruise_projection(11, 9.8, 1) == pytest.approx(11)


@pytest.mark.parametrize("changed", ["ego", "demand", "behavior", "traffic", "progress", None])
def test_observation_rejects_divergent_prefix(tracker, changed):
    from types import SimpleNamespace

    from observe_timeouts import check_prefix

    sample = [0.0, 0.0, 8.0, 0.0]
    demand = [0, 0, 0.1, 0]
    decision = dict(action="home", reason="ready", tracks=[])
    saved = dict(ego_inputs=[sample], demands=[demand], trace=[decision], result=dict(progress=0.4))
    traffic = SimpleNamespace(inputs=[tuple(sample), (0.4, 0, 8, 0)])
    road = SimpleNamespace(demands=[tuple(demand)])
    actions = [decision.copy()]
    if changed == "ego":
        traffic.inputs[0] = (0.1, 0, 8, 0)
    elif changed == "progress":
        traffic.inputs[1] = (0.5, 0, 8, 0)
    elif changed == "demand":
        road.demands[0] = (0, 0, 0.11, 0)
    elif changed == "behavior":
        actions[0]["action"] = "yield"
    elif changed == "traffic":
        actions[0]["tracks"] = [{"key": "lead"}]
    else:
        check_prefix(saved, traffic, road, actions)
        return
    with pytest.raises(ValueError):
        check_prefix(saved, traffic, road, actions)
