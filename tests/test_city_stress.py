"""Offline checks of the stress fixture, including its CARLA-independent policy."""

import importlib
import itertools

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_city_stress")


def cloud(distance=10.0, lane=0.0, width=0.4):
    return np.column_stack((np.full(16, distance), np.linspace(-width / 2, width / 2, 16) + lane))


def test_matrix(runner):
    m = runner.suite
    cases = [
        m.Case(*args) for args in itertools.product(m.ROADS, m.SPEEDS, m.SEEDS, m.EVENTS, m.MODES)
    ]
    assert len({case.key for case in cases}) == len(cases) == 72
    assert m.change_length(60 / 3.6) > m.change_length(20 / 3.6)
    assert m.horizon(60 / 3.6) > m.horizon(40 / 3.6) > m.horizon(20 / 3.6)
    assert all(case.station > case.cue for case in cases)


@pytest.mark.parametrize("mode,drop,lag", [("clean", 0, 0), ("loss", 20, 0), ("lag", 0, 5)])
def test_channel(runner, mode, drop, lag):
    channel = runner.suite.Channel(mode)
    for frame in range(10):
        channel.deliver(frame, frame, None)
    for frame in range(10, 41):
        message = channel.deliver(frame, frame, frame - 10)
        assert message == (None if frame - 10 < drop else (frame - lag, frame - lag))


@pytest.mark.parametrize("packet", [None, (101, cloud()), (93, cloud()), (100, np.empty((0, 2)))])
def test_missing_scan_cannot_authorize_a_maneuver(runner, packet):
    trial = runner.suite.CityTrial(10)
    result = trial.step(100, (0, 0, 0, 10), packet)
    assert result["reason"] == "observation_unavailable"
    assert result["brake"] > 0 and result["throttle"] == 0


def test_pedestrian_requires_persistent_clearance(runner):
    trial = runner.suite.CityTrial(12)
    pose = (0, 0, 0, 12)
    assert trial.step(1, pose, (1, cloud()))["action"] == "yield"
    for frame in range(2, 10):
        result = trial.step(frame, pose, (frame, cloud(lane=-5)))
        assert result["action"] == ("yield" if frame < 9 else "follow")


def test_adjacent_traffic_blocks_bypass(runner):
    trial = runner.suite.CityTrial(12)
    both = np.vstack((cloud(width=1.6), cloud(7, 3.5, 1.6)))
    assert trial.step(1, (0, 0, 0, 12), (1, both))["reason"] == "occupied_lane"
    assert trial.phase == "approach"


def test_blocked_exit_and_lidar_loss(runner):
    trial = runner.suite.CityTrial(12)
    assert trial.step(1, (0, 0, 0, 12), (1, cloud(29, width=1.6)))["action"] == "bypass"
    pose = (35, 3.5, 0, 0)
    block = cloud(55, 3.5, 1.6)
    for frame in range(2, 41):
        assert trial.step(frame, pose, (frame, block))["action"] == "wait"
    assert trial.step(41, pose, None)["action"] == "wait"
    for frame in range(42, 82):
        both = np.vstack((block, cloud(50, 0, 1.6)))
        assert trial.step(frame, pose, (frame, both))["action"] == "wait"
    for frame in range(82, 88):
        result = trial.step(frame, pose, (frame, block))
        assert result["action"] == ("wait" if frame < 87 else "follow")
    assert result["reason"] == "return_to_route"
    assert trial.lateral(35) == 3.5 and trial.lateral(70) == 0


def test_car_at_detection_boundary_is_not_a_pedestrian(runner):
    trial = runner.suite.CityTrial(12.0)
    v = 12.0
    cutoff = max(runner.suite.horizon(v), runner.suite.change_length(v) + 16)
    scan = np.vstack((cloud(cutoff - 0.05, 0.0, 0.15), cloud(cutoff + 0.05, 0.0, 1.55)))
    result = trial.step(20, (0, 0, 0, v), (20, scan))
    assert result["action"] == "bypass"


def test_stopped_yield_is_reassessed_only_after_consistent_evidence(runner):
    trial = runner.suite.CityTrial(12)
    pose = (0.0, 0.0, 0.0, 0.0)
    assert trial.step(1, pose, (1, cloud(12)))["action"] == "yield"
    for frame in range(2, 7):
        assert trial.step(frame, pose, (frame, cloud(24, width=1.6)))["action"] == "yield"
    assert trial.step(7, pose, None)["action"] == "wait"
    for frame in range(8, 14):
        result = trial.step(frame, pose, (frame, cloud(24, width=1.6)))
        assert result["action"] == ("yield" if frame < 13 else "bypass")


def test_moving_or_intermittent_target_cannot_cancel_yield(runner):
    trial = runner.suite.CityTrial(12)
    pose = (0.0, 0.0, 0.0, 0.0)
    trial.step(1, pose, (1, cloud(12)))
    for frame in range(2, 20):
        x = 24 if frame % 2 else 27
        assert trial.step(frame, pose, (frame, cloud(x, width=1.6)))["action"] == "yield"


def test_median_outside_lane_does_not_mask_a_crossing(runner):
    trial = runner.suite.CityTrial(11.1)
    pose = (35, 0, 0, 11.1)
    shoulder = cloud(70.4, -2.2, 0.06)
    assert trial.step(1, pose, (1, shoulder))["action"] == "follow"
    person = cloud(69.6, -1.45, 0.25)
    assert trial.step(2, pose, (2, np.vstack((shoulder, person))))["action"] == "yield"


@pytest.mark.parametrize("actual,passed", [(60, True), (32, False)])
def test_cruise_probe_checks_the_actual_second_speed(runner, actual, passed):
    case = runner.suite.Case("Town03_Opt", 60, 0, "closure", "clean", cruise_bypass=True)
    assert case.second_station - case.station > runner.suite.horizon(case.cruise)
    rows = [
        dict(
            frame=i,
            seen=i,
            pose=[s, d, 0, v / 3.6],
            gaps={"first": 5.0},
            margin=0.7,
            action="follow",
            reason=reason,
        )
        for i, (s, d, v, reason) in enumerate(
            [
                (38, 0, 60, "route_clear"),
                (101, 3.5, actual, "continue_maneuver"),
                (130, 3.5, 0, "return_to_route"),
                (166, 0, 17, "route_clear"),
            ]
        )
    ]
    assert runner.summarize(case, rows, 0, 1, [])["passed"] is passed
    assert not runner.summarize(case, rows, 0, 1, [[2, "contact"]])["passed"]


def test_short_lookahead_only_changes_bypass_steering(runner):
    trial = runner.suite.CityTrial
    regular = trial(60 / 3.6, cruise_bypass=True)
    short = trial(60 / 3.6, cruise_bypass=True, short_lookahead=True)
    pose = (0.0, 0.0, 0.0, 60 / 3.6)
    assert regular.step(1, pose, (1, cloud(lane=-4))) == short.step(1, pose, (1, cloud(lane=-4)))
    packet = (2, cloud(54, width=1.6))
    a = regular.step(2, pose, packet)
    b = short.step(2, pose, packet)
    assert a["action"] == b["action"] == "bypass"
    assert a.pop("steer") != b.pop("steer")
    assert a == b


@pytest.mark.parametrize("mode", ["clean", "lag", "loss"])
@pytest.mark.parametrize("predictive", [False, True])
def test_executor_sensor_timing_and_actuation(runner, mode, monkeypatch, predictive):
    from types import SimpleNamespace

    from avlite.c40_execution.c49_settings import ExecutionSettings

    monkeypatch.setattr(ExecutionSettings, "c41_world_stack_capabilities", ["LOCALIZATION"])
    monkeypatch.setattr(ExecutionSettings, "c41_world_capabilities", None)
    m = runner.suite
    live = importlib.import_module(m.__package__ + ".city_stack")
    commands = []
    stack = live.StreetStack(
        m.CityTrial(10, predictive=predictive),
        m.Channel(mode),
        lambda scan, tf: scan[:, :2],
        lambda **cmd: commands.append(cmd),
    )
    trial = m.CityTrial(10, predictive=predictive)
    channel = m.Channel(mode)
    obstacle = 47 if predictive else 25
    try:
        for i in range(42):
            scan = np.zeros((16, 4), np.float32)
            scan[:, :2] = cloud(distance=obstacle if i >= 8 else 95, lane=0.15)
            age = i - 8 if i >= 8 else None
            pose = (15 + i * 0.1, 0.1, -0.01, 10.0)
            msg = SimpleNamespace(frame=i + 100, raw_data=scan.tobytes(), transform=None)
            packet = channel.deliver(msg.frame, scan[:, :2], age)
            expected = trial.step(msg.frame, pose, packet)
            out, count = stack.step(pose, msg, age)
            assert count == 16 and len(commands) == i + 1
            for key in ("seen", "reason", "phase", "action"):
                assert out[key] == expected[key]
            for key in ("brake", "steer", "throttle"):
                assert commands[-1][key] == pytest.approx(expected[key])
        if predictive:
            assert any(cmd["brake"] == pytest.approx(0.38) for cmd in commands)
        assert stack.ex.elapsed_sim_time == pytest.approx(42 * m.DT)
    finally:
        stack.ex.stop()


def test_occupied_event_is_not_inserted_through_a_traffic_car(runner):
    from unittest.mock import Mock

    drive = runner.TrafficDrive.__new__(runner.TrafficDrive)
    drive.stack = object()
    drive.spawn = Mock(
        side_effect=RuntimeError("Spawn failed because of collision at spawn position")
    )
    assert not drive.inject("second", 144, 3.5)
    assert drive.unavailable == "second"
    drive.spawn.side_effect = RuntimeError("lost connection")
    with pytest.raises(RuntimeError, match="lost connection"):
        drive.inject("second", 144, 3.5)


@pytest.mark.parametrize(
    "alive,x,expected",
    [(False, 0, "missing_walker"), (True, 0.5, "walker_overlap_car1"), (True, 3, None)],
)
def test_walker_conflict_with_traffic(runner, alive, x, expected):
    from types import SimpleNamespace as NS

    class Actor:
        def __init__(self, pos):
            self.is_alive = alive
            self.pos = pos
            self.bounding_box = self

        def get_location(self):
            return NS(distance=lambda other: abs(other.pos - self.pos), pos=self.pos)

        def get_transform(self):
            return self.pos

        def get_world_vertices(self, center):
            return [NS(x=center + i, y=j) for i, j in itertools.product((-0.5, 0.5), repeat=2)]

    drive = runner.TrafficDrive.__new__(runner.TrafficDrive)
    drive.actors = {"ego": Actor(0), "walker": Actor(0), "car1": Actor(x)}
    assert drive.walker_conflict() == expected


@pytest.mark.parametrize(
    "side,tail,creep", [(3.5, 0.8, True), (2.6, 0.8, False), (3.5, 3.2, False)]
)
def test_adjacent_queue_cannot_authorize_lane_change(runner, side, tail, creep):
    trial = runner.suite.CityTrial(6, predictive=True)
    points = np.vstack([cloud(32, width=1.6), cloud(tail, lane=side, width=1.6)])
    for i in range(10):
        row = trial.step(i, (0, 0, 0, 0), (i, points))
        assert row["phase"] == "approach" and row["steer"] == 0
    assert (row["throttle"] > 0) == creep
    if creep:
        assert row["speed_cap"] == 2
        assert trial.step(10, (0, 0, 0, 1), None)["brake"] == 0.75


@pytest.mark.parametrize(
    "passed_at,velocity,valid", [(3.5, 6, True), (0.1, 6, False), (3.5, 0, False)]
)
def test_single_obstacle_needs_a_moving_return_after_the_pass(runner, passed_at, velocity, valid):
    case = runner.suite.Case("Town03_Opt", 40, 0, "pass", "clean")
    rows = [
        dict(
            frame=i,
            seen=i,
            pose=[s, d, 0, v],
            gaps={"first": 2},
            margin=0.7,
            action="follow",
            phase=phase,
            reason=reason,
        )
        for i, (s, d, v, phase, reason) in enumerate(
            [
                (38, 0, 40 / 3.6, "approach", "route_clear"),
                (101, passed_at, 8, "bypass", "continue_maneuver"),
                (115, 3.5, velocity, "rejoin", "resume_after_interruption"),
                (166, 0, 7, "rejoin", "route_clear"),
            ]
        )
    ]
    assert runner.summarize(case, rows, 0, None, [])["passed"] is valid
    assert not runner.summarize(case, rows, 0, 1, [])["passed"]


@pytest.mark.parametrize("event", ["crossing", "closure"])
def test_reservation_only_holds_approaching_background_cars(runner, event):
    from types import SimpleNamespace

    case = runner.suite.Case("Town05_Opt", 40, 1, event, "clean")
    x, d = (case.station, 0) if event == "crossing" else (case.second_station, 3.5)
    drive = object.__new__(runner.TrafficDrive)
    drive.case = case
    drive.waiting = set()
    commands = []
    drive.tm = SimpleNamespace(
        vehicle_percentage_speed_difference=lambda *args: commands.append(args)
    )
    drive.actors = {"car1": 11, "car2": 12, "ego": 99}
    old = {"positions": {"car1": [x - 8.5, d], "car2": [x + 7.5, d], "ego": [x - 8.5, d]}}
    now = {"positions": {"car1": [x - 8, d], "car2": [x + 8, d], "ego": [x - 8, d]}}
    drive.protect_event(now, [old])
    assert commands == [(11, 100)] and now["yielding_npcs"] == ["car1"]
    cleared = {
        "positions": {**now["positions"], "walker" if event == "crossing" else "second": [x, 5.8]}
    }
    drive.protect_event(cleared, [old, now])
    assert commands[-1] == (11, 0) and not cleared["yielding_npcs"]


def test_yield_can_reobserve_distant_returns_without_turning(runner):
    trial = runner.suite.CityTrial(11, predictive=True)
    pose = (0, 0, 0, 0)
    assert trial.step(0, pose, (0, cloud(11)))["action"] == "yield"
    for i in range(1, 8):
        assert trial.step(i, pose, (i, cloud(34)))["action"] == "yield"
    assert trial.step(8, pose, None)["action"] == "wait"
    for i in range(9, 16):
        assert trial.step(i, pose, (i, cloud(34)))["action"] == "yield"
    row = trial.step(16, pose, (16, cloud(34)))
    assert row["speed_cap"] == 2 and row["throttle"] > 0
    assert row["phase"] == "approach" and row["steer"] == 0
    assert trial.step(17, (1, 0, 0, 1), (17, cloud(34)))["throttle"] > 0
    assert trial.step(18, (1, 0, 0, 1), (18, cloud(11)))["brake"] == 0.75


@pytest.mark.parametrize("distance,speed", [(25, 0), (35, -0.12)])
def test_reobservation_rejects_near_and_approaching_targets(runner, distance, speed):
    trial = runner.suite.CityTrial(10, predictive=True)
    pose = (0, 0, 0, 0)
    trial.step(0, pose, (0, cloud(12)))
    for i in range(1, 20):
        row = trial.step(i, pose, (i, cloud(distance + speed * i)))
        assert row["action"] == "yield" and row["brake"] == 0.75


@pytest.mark.parametrize(
    "station,offset,expected", [(0, 0, "approach"), (3, 0, "bypass"), (0, 0.6, "bypass")]
)
def test_cancel_when_obstacle_left_before_turn(runner, station, offset, expected):
    trial = runner.suite.CityTrial(10, predictive=True)
    pose = (0, 0, 0, 0)
    assert trial.step(0, pose, (0, cloud(30, width=1.6)))["phase"] == "bypass"
    pose = (station, offset, 0, 0)
    points = np.vstack((cloud(-5, width=1.6), cloud(9, 3.5, 1.6)))
    for i in range(1, 10):
        assert trial.step(i, pose, (i, points))["phase"] == "bypass"
    trial.step(10, pose, None)
    for i in range(11, 20):
        assert trial.step(i, pose, (i, points))["phase"] == "bypass"
    result = trial.step(20, pose, (20, points))
    assert result["phase"] == expected
    if expected == "approach":
        assert result["cancel_before_turn"] and result["steer"] == 0
        assert not trial.obstructed


def test_reacquire_before_resuming_cruise(runner):
    trial = runner.suite.CityTrial(11, predictive=True)
    pose = (40, 0, 0, 3)
    assert trial.step(100, pose, None)["brake"] == 0.75
    for i in range(1, 41):
        row = trial.step(100 + i, pose, (100 + i, cloud(100)))
        assert row["speed_cap"] == pytest.approx(3 + 1.5 * i * runner.suite.DT)
    assert trial.step(141, pose, None)["throttle"] == 0
    row = trial.step(142, pose, (142, cloud(49)))
    assert row["brake"] == 0.75 and row["throttle"] == 0
