"""Trajectory review tests using only sensor returns and ego odometry."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    suite = importlib.import_module("check_city_stress").suite
    package = suite.__package__.rsplit(".", 1)[0]
    tracks = importlib.import_module(package + ".perception.street_tracks")
    planner = importlib.import_module(package + ".planning.predictive_behavior")
    return suite, tracks, planner


def scan(x, y, width=0.4):
    return np.column_stack((np.full(16, x), np.linspace(-width / 2, width / 2, 16) + y))


def test_tracker_observation_times_and_coasting(modules):
    _, tracks, _ = modules
    tracker = tracks.StreetTracker()
    for t in (0, 0.05, 0.1, 0.2, 0.25, 0.3):
        (obj,) = tracker.observe(t, scan(20, -3 + 1.6 * t), t * 10)
    assert obj.vy == pytest.approx(1.6)
    assert obj.vx == 0
    assert tracker.observe(0.25, scan(28, 8), 5) == (obj,)
    assert tracker.observe(0.50, scan(110, 9), 5) == (obj,)
    assert not tracker.observe(0.70, scan(110, 9), 5)


def test_moving_visible_edge_of_wall(modules):
    _, tracks, _ = modules
    tracker = tracks.StreetTracker()
    for i in range(9):
        width = 2.4 - i * 0.16
        (obj,) = tracker.observe(i * 0.05, scan(10, 3 + width / 2, width), 0)
    assert obj.vy == 0


@pytest.mark.parametrize(
    "x,y,vx,vy,risk",
    [
        (20, -3, 0, 1.5, True),
        (30, 24, 0, -8, True),
        (20, -8, 0, -4, False),
        (20, -2.9, -5, 0.4, True),
        (20, -4, -5, 0, False),
        (10, 0, 13, 0, False),
        (25, 0, 2, 0, True),
        (25, -24, 0, 5, True),
        (25, -29, 0, 5, False),
        (52, -12, 0, 3, False),
    ],
)
def test_simultaneous_motion(modules, x, y, vx, vy, risk):
    _, tracks, planner = modules
    obj = tracks.StreetTrack(5, 0, x, y, vx, vy, 0.55, 0.65)
    c = planner.forecast((0, 0, 0, 10), lambda s: 0, 10, [obj], 0)
    assert (c is not None) == risk
    if risk:
        assert c.key == 5 and 0 <= c.seconds < 4


def test_trajectory_interior_and_delayed_scan(modules):
    _, tracks, planner = modules
    obj = tracks.StreetTrack(4, 1, 10, 1.7, 0, 0, 0.4, 0.3)
    pose = (0, 0, 0, 10)
    assert planner.forecast(pose, lambda s: min(3.5, s * 0.175), 10, [obj], 1)
    obj = tracks.StreetTrack(4, 1, 24, 28, 0, -10, 0.4, 0.3)
    assert planner.forecast(pose, lambda s: 0, 10, [obj], 1.25)
    assert not planner.forecast(pose, lambda s: 0, 10, [obj], 2)


def test_veto_before_lane_change_and_resume(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(10, predictive=True)
    pose = (0, 0, 0, 10)
    # Neither lane mask covers the strip between the two lanes.
    points = np.vstack([scan(36, 0, 1.6), scan(11, 1.79, 0.06)])
    out = trial.step(1, pose, (1, points))
    assert out["candidate"] == "bypass" and out["phase"] == "approach"
    assert out["reason"] == "predicted_conflict" and out["brake"] > 0
    assert out["steer"] == 0
    for i in range(2, 18):
        out = trial.step(i, pose, (i, scan(36, 0, 1.6)))
    assert out["phase"] == "bypass"


@pytest.mark.parametrize("phase,offset,other", [("bypass", 0.0, -4.0), ("rejoin", 3.5, 7.5)])
def test_recheck_during_maneuver(modules, phase, offset, other):
    suite, _, _ = modules
    trial = suite.CityTrial(10, predictive=True)
    trial.phase, trial.start, trial.offset, trial.length = phase, 0.0, offset, 26.0
    for i in range(7):
        speed = 4 if phase == "bypass" else -4
        pose = (0, offset, 0, 7)
        out = trial.step(i, pose, (i, scan(12, other + speed * i * 0.05)))
    assert out["reason"] == "predicted_conflict"
    assert out["phase"] == phase and out["brake"] > 0 and out["throttle"] == 0
    assert trial.start == 0
    assert trial.step(7, pose, None)["reason"] == "observation_unavailable"
    for i in range(8, 26):
        out = trial.step(i, pose, (i, scan(12, -20)))
    assert out["phase"] == phase and out["brake"] == 0


def test_missing_or_repeated_scans_never_clear_a_stop(modules):
    _, _, planner = modules
    guard = planner.PredictiveReview()
    proposal = planner.BehaviorDecision(planner.BehaviorAction.FOLLOW, "route_clear")
    conflict = planner.Conflict(1, 2.9, 0, 3)
    assert guard.review(proposal, conflict, 0).action.value == "yield"
    for stamp in [0.05, 0.10, 0.15, 0.15, 0.15, None, 0.4, 0.45, 0.5, 0.55]:
        assert guard.review(proposal, None, stamp).action.value == "wait"
    assert guard.review(proposal, None, 0.6) == proposal


def test_brake_during_turn_has_no_confirmation_delay(modules):
    _, _, planner = modules
    guard = planner.PredictiveReview()
    proposal = planner.BehaviorDecision(planner.BehaviorAction.BYPASS, "continue_maneuver")
    conflict = planner.Conflict(2, 4.4, -3, 0)
    assert guard.review(proposal, conflict, 0, maneuver=True).action.value == "yield"


def test_blocked_bypass_releases_only_after_ten_consecutive_scans_at_rest(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(9, predictive=True)
    trial.phase = "bypass"
    pose = (36, 3.5, 0, 0)
    assert trial.step(1, pose, (1, scan(52, 3.5, 1.6)))["action"] == "wait"
    clear = scan(40, -8, 1.6)
    for frame in range(2, 11):
        assert trial.step(frame, pose, (frame, clear))["action"] == "wait"
    assert trial.step(11, pose, None)["action"] == "wait"
    for frame in range(12, 21):
        assert trial.step(frame, pose, (frame, clear))["action"] == "wait"
    assert trial.step(21, pose, (21, clear))["action"] == "bypass"


def test_return_gate_does_not_override_cross_traffic(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(12, predictive=True)
    trial.phase = "bypass"
    pose = (36, 3.5, 0, 0)
    for i in range(40):
        # The car is still 19 m away laterally at the attempted return.
        packet = np.vstack([scan(58, 3.5, 1.7), scan(48, 19 + (39 - i) * 0.35, 0.8)])
        packet = np.vstack([packet, packet + [0.6, 0]])
        result = trial.step(i, pose, (i, packet))
    assert result["proposal"] == "return_to_route"
    assert result["phase"] == "bypass" and result["candidate"] == "rejoin"
    assert result["reason"] == "predicted_conflict"
    assert 0 < result["ttc"] <= 5 and result["risk"]["vy"] == pytest.approx(-7)
    for i in range(40, 56):
        result = trial.step(i, pose, (i, scan(58, 3.5, 1.7)))
    assert result["phase"] == "rejoin"


@pytest.mark.parametrize("station,face", [(145, 185), (126, 150), (100, 138)])
def test_no_pass_without_room_to_merge_before_destination(modules, station, face):
    suite, _, _ = modules
    trial = suite.CityTrial(12, predictive=True)
    result = trial.step(1, (station, 0, 0, 12), (1, scan(face, 0, 1.7)))
    assert result["phase"] == "approach"
    assert result["steer"] == 0
    if face - station <= 24:
        assert result["speed_cap"] < 12


def test_stop_behind_lead_near_goal(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(12, predictive=True)
    result = trial.step(1, (155, 0, 0, 2), (1, scan(159, 0, 1.7)))
    assert result["action"] == "yield" and result["throttle"] == 0 and result["brake"] == 0.75


def test_pass_can_end_without_a_second_barrier(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(9, predictive=True)
    start = trial.step(1, (0, 0, 0, 9), (1, scan(35, 0, 1.7)))
    assert start["phase"] == "bypass"
    pos = (50, 3.5, 0, 6)
    clear = scan(35, 0, 1.7)
    for i in range(2, 7):
        assert trial.step(i, pos, (i, clear))["phase"] == "bypass"
    assert trial.step(7, pos, None)["action"] == "wait"
    for i in range(8, 13):
        assert trial.step(i, pos, (i, clear))["phase"] == "bypass"
    blocked = np.vstack([clear, scan(44, 0, 1.7)])
    assert trial.step(13, pos, (13, blocked))["phase"] == "bypass"
    for i in range(14, 19):
        assert trial.step(i, pos, (i, clear))["phase"] == "bypass"
    result = trial.step(19, pos, (19, clear))
    assert result["phase"] == "rejoin" and result["reason"] == "resume_after_interruption"
    assert trial.lateral(50) == 3.5 and trial.lateral(75) == 0


def test_visible_second_closure_keeps_stopped_recovery_protocol(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(6, predictive=True)
    trial.step(1, (0, 0, 0, 5), (1, scan(35, 0, 1.7)))
    clear = scan(35, 0, 1.7)
    both = np.vstack([clear, scan(81, 3.5, 1.7)])
    for i in range(2, 12):
        assert trial.step(i, (50, 3.5, 0, 5), (i, both))["phase"] == "bypass"
    for i in range(12, 51):
        assert trial.step(i, (60, 3.5, 0, 0), (i, both))["action"] == "wait"
    assert trial.step(51, (60, 3.5, 0, 0), (51, both))["reason"] == "return_to_route"


def test_queue_creep_stays_in_lane_and_resets_after_loss(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(6, predictive=True)
    points = np.vstack([scan(32, 0, 1.7), scan(-2, 3.5, 1.7)])
    for i in range(1, 8):
        assert trial.step(i, (0, 0, 0, 0), (i, points))["action"] == "wait"
    trial.step(8, (0, 0, 0, 0), None)
    for i in range(9, 16):
        assert trial.step(i, (0, 0, 0, 0), (i, points))["action"] == "wait"
    result = trial.step(16, (0, 0, 0, 0), (16, points))
    assert result["phase"] == "approach" and result["steer"] == 0
    assert result["speed_cap"] == 2 and result["throttle"] > 0
    blocked = np.vstack([points, scan(4, 3.5, 1.7)])
    result = trial.step(17, (0, 0, 0, 1), (17, blocked))
    assert result["action"] == "wait" and result["brake"] == 0.75


def test_distant_braking_preserves_immediate_stop_on_loss_and_close_range(modules):
    suite, _, _ = modules
    trial = suite.CityTrial(11, predictive=True)
    pose = (0, 0, 0, 11)
    far = trial.step(1, pose, (1, scan(35, 0)))
    assert far["action"] == "yield" and 0 < far["brake"] < 0.75
    near = trial.step(2, pose, (2, scan(10, 0)))
    assert near["brake"] == 0.75 and near["throttle"] == 0
    assert trial.step(3, pose, None)["brake"] == 0.75


def test_slow_turning_oncoming_car_gets_an_earlier_veto(modules):
    _, tracks, planner = modules

    def forecast(y):
        car = tracks.StreetTrack(12, 0, 23, y, -4.5, 0.0, 1.5, 0.83)
        return planner.forecast((0, 0, 0, 8), lambda s: 0, 11, (car,), 0)

    assert forecast(-3.32) is not None
    assert forecast(-3.5) is None


@pytest.mark.parametrize("condition", ["moving", "static", "closing", "lost", "blocked"])
def test_rolling_return_needs_a_receding_lead_and_a_clear_destination(modules, condition):
    suite, _, _ = modules
    trial = suite.CityTrial(9, predictive=True)
    trial.phase = "bypass"
    trial.obstructed = True
    trial.passed_face = 10.0
    for i in range(6):
        s = 35 + 0.25 * i
        x = 65 + dict(static=0, closing=0.15).get(condition, 0.4) * i
        points = scan(x, 3.5, 1.7)
        if condition == "blocked":
            points = np.vstack((points, scan(45, 0, 1.7)))
        packet = None if i == 2 and condition == "lost" else (i, points)
        result = trial.step(i, (s, 3.5, 0, 5), packet)
        if i < 5 or condition != "moving":
            assert result["phase"] == "bypass" and result["throttle"] == 0
    if condition == "moving":
        assert result["reason"] == "resume_after_interruption"
        assert result["moving_exit"]["vx"] == pytest.approx(8)
