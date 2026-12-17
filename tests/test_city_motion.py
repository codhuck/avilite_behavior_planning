"""Offline regression tests for the urban CARLA harness."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "motion", Path(__file__).parents[1] / "tools/_city_motion.py"
)
motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion)


def test_bumper_conflict_off_centerline():
    # The cross vehicle's centre is outside the old 2.25 m radius.
    poses = [[0, 0, 0], [3, 0, 0], [5, 0, 0]]
    box = [[6, 2.51, math.pi / 2, 2.2, 0.9]]
    assert motion.first_overlap(poses, (2, 0.9), box) == 1
    assert motion.first_overlap(poses, (2, 0.9), [[6, 2.51, 0, 2.2, 0.9]]) is None


def test_path_clearance_tracks_cross_traffic():
    path = np.zeros((35, 4))
    path[:, 0] = np.arange(35)

    def gap(v):
        return motion.path_clearance(
            np.zeros(2), 0, 6, path, (0, 0, 0, 2, 0.9), [[12, 8, -math.pi / 2, 2, 0.9, 0, v]]
        )

    assert gap(0) == math.inf
    assert 7 < gap(-4) < 12
    assert gap(4) == math.inf


def test_constraint_reports_first_actor_and_source_without_changing_clearance():
    path = np.zeros((35, 4))
    path[:, 0] = np.arange(35)
    boxes = [[20, 0, 0, 2, 0.9, 0, 0], [12, 8, -math.pi / 2, 2, 0.9, 0, -4]]
    args = np.zeros(2), 0, 6, path, (0, 0, 0, 2, 0.9)
    detail = []
    assert motion.path_clearance(*args, boxes, conflicts=detail) == motion.path_clearance(
        *args, boxes
    )
    assert detail == [(1, "predicted")]
    motion.path_clearance(*args, boxes[:1], conflicts=detail)
    assert detail == [(0, "current")]


def test_exit_profile_uses_metres_and_preserves_dwell():
    path = np.zeros((21, 4))
    path[:, 0] = 2 * np.arange(21)
    profile = motion.ExitProfile(path)
    eta, minimum = profile.forecast(2.5, 5, 5, 0, 0, 10)
    assert minimum == pytest.approx(35 / 5 + 1)
    assert eta > minimum
    delayed, bound = profile.forecast(2.5, 5, 0, 15, 2, 10)
    assert delayed > eta + 10 and bound == minimum
    assert profile.forecast(20, 5, 0, 15, 2, 10)[1] == 1
    assert profile.forecast(0, 0, 0, 0, 0, 10) == (math.inf, math.inf)
    estimate, best = profile.forecast(2.5, 5, 5, 0, 0, 10, ceiling=10)
    assert best == pytest.approx(4.5)
    assert estimate == eta


def test_following_requires_aligned_moving_vehicle_and_stopping_room():
    def limit(vx, vy=0, angle=0, source="current", gap=3.0):
        return motion.following_limit(gap, 2, 0, [[7, 0, angle, 2, 1, vx, vy]], [(0, source)])

    stationary = limit(0)
    assert stationary < limit(2) <= math.sqrt(5 * 1.5)
    assert limit(3, 1) == limit(-2) == limit(3, angle=0.7) == stationary
    assert limit(3, source="predicted") == stationary
    assert limit(4, gap=1.4) == 0


def test_exit_profile_previews_curvature_and_waits_for_rear():
    path = np.zeros((40, 4))
    path[:, 0] = np.arange(len(path))
    path[:, 3] = (
        170 + np.rad2deg(0.1 * np.clip(np.arange(len(path)) - 15, 0, 8)) + 180
    ) % 360 - 180
    profile = motion.ExitProfile(path)
    assert profile.cap(18) == pytest.approx(6)
    assert profile.cap(10) ** 2 == pytest.approx(36 + 5 * 5)
    assert profile.cap(30, cleared=False) == pytest.approx(6)
    assert profile.cap(30, cleared=True) > 10


def test_accepted_exit_after_merge_survives_queue_until_truly_unreachable(city):
    path = np.zeros((224, 8))
    path[:, 0] = np.arange(len(path))
    path[:, 3] = -np.clip(np.arange(len(path)) - 145, 0, 18) * 5
    p = city.CityPlanner({"main": path, "central": path}, "town", "preserve")
    try:
        p.now, p.station, p.live_limit = 61.6, 130, 30 / 3.6
        p.state, p.target = "TO_DROP", "central"
        p.queue_count = 3
        p.returned_at = 55.4
        eta, minimum = p.forecast("central")
        assert minimum < 78 - p.now < eta
        assert "central" in p.choices()
        p.now = 75
        assert "central" not in p.choices()
    finally:
        p.close()


@pytest.mark.parametrize(
    ("lateral", "speed", "occupied"),
    [
        (2.43, 0, False),
        (-2.43, 0, False),
        (2.43, -1.0, True),
        (-2.43, 1.0, True),
        (2.43, 1.0, False),
        (0, 0, True),
        (1.8, 0, True),
        (1.8, 1.0, True),
    ],
)
def test_crossing(lateral, speed, occupied):
    assert motion.crossing_occupied(lateral, speed, 3.25, 0.32, 3) == occupied


def test_eta_accounts_for_wait_while_approaching_and_avoids_double_counting():
    def forecast(st, red=0, queue=0):
        return motion.remaining_time(st, 223, 145, 10, 4, True, red, queue)

    assert forecast(0, 5) == forecast(0)
    base, minimum = forecast(140)
    assert base > minimum
    assert forecast(140, 15)[0] > base + 10
    assert forecast(140, 15, 2)[0] == pytest.approx(forecast(140, 15)[0] + 4.4)
    assert forecast(140, 15, 2)[1] == minimum
    assert forecast(150, 15, 2) == forecast(150)


def test_grouped_signal_wait_uses_only_unfinished_episodes():
    assert motion.residual_wait([], 3, 2) == 2
    assert motion.residual_wait([(8, True), (24, True)], 10, 2) == 14
    assert motion.residual_wait([(8, True), (24, True)], 23.95, 2) == 2
    assert motion.residual_wait([(8, False), (24, True)], 0, 2) == 24
    assert motion.residual_wait([(8, True), (8, False), (23, True)], 0, 2) == 18


def test_green_time_only_when_two_observed_cycles_agree():
    assert motion.next_green([100, 300, 500], 640, 0.05) == 3
    assert motion.next_green([300, 500], 640, 0.05) is None
    assert motion.next_green([100, 250, 500], 640, 0.05) is None
    assert motion.next_green([100, 300, 500], 700, 0.05) is None
    assert motion.next_green([100, 300, 500], 499, 0.05) is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_rear_reference_compensates_front_sweep(direction):
    radius = 9
    angle = np.linspace(0, np.pi / 2, 18)
    arc = np.zeros((len(angle), 8))
    arc[:, 0] = radius * np.sin(angle)
    arc[:, 1] = direction * radius * (1 - np.cos(angle))
    arc[:, 3] = direction * np.rad2deg(angle)
    arc[:, 7] = 3.25
    adjusted = motion.steering_path(arc)
    centre = [0, direction * radius]
    distance = np.linalg.norm(adjusted[:, :2] - centre, axis=1)
    assert np.all(distance < radius)
    assert np.all(distance >= radius - 0.22)
    assert np.allclose(arc[:, 7], adjusted[:, 7])
    assert not np.shares_memory(arc, adjusted)


def test_short_straight_path_ignores_wraparound():
    path = np.zeros((4, 8))
    path[:, 0] = np.arange(4)[::-1]
    path[:, 3] = [180, -180, -180, 180]
    path[:, 7] = 3.25
    assert np.allclose(motion.steering_path(path)[:, :2], path[:, :2])


def test_lane_room_interpolates_width_and_checks_all_body_corners():
    lane = np.zeros((3, 8))
    lane[:, 0] = [0, 0, 10]
    lane[:, 7] = [3, 3, 5]
    poses = [[5, 0, 0], [5, 0, math.pi / 2], [5, 1, 0]]
    # Half width grows by 0.1 per metre, so the rear corner is limiting.
    assert motion.lane_room(lane, poses, (0, 0, 0, 2, 0.9)) == pytest.approx([0.9, -0.09, -0.1])
    with pytest.raises(ValueError):
        motion.lane_room(lane[:2], poses, (0, 0, 0, 2, 0.9))


def test_tight_exit_has_a_bounded_taper_then_returns_to_the_straight():
    # A six metre radius followed by a straight.
    yaw = np.r_[np.arange(10) / 6, np.full(15, 1.5)]
    path = np.zeros((len(yaw), 8))
    path[:, 0] = np.cumsum(np.cos(yaw))
    path[:, 1] = np.cumsum(np.sin(yaw))
    path[:, 3] = np.rad2deg(yaw)
    path[:, 7] = 3
    bias = np.linalg.norm((motion.steering_path(path) - path)[:, :2], axis=1)
    assert bias[12] > 0.15
    assert 0 < bias[14] < bias[12]
    assert np.all(bias[17:] == 0)
    assert max(bias) <= 0.220001


def test_queue_requires_persistence_and_clear_interval():
    path = np.zeros((42, 8))
    path[:, 0] = np.arange(len(path))
    path[6:16, 4] = 1
    monitor = motion.JunctionExits({"a": path}, 5, (0, 0, 0, 2, 1))
    car = [19, 0, math.pi / 2, 2, 1, 0, 0]
    for i in range(15):
        assert monitor.update(i / 10, [car]) == (("a",), ())
    assert monitor.update(1.5, [car]) == (("a",), ("a",))
    assert monitor.update(1.7, []) == (("a",), ("a",))
    assert monitor.update(1.9, []) == (("a",), ("a",))
    assert monitor.update(2.0, []) == ((), ())


def test_queue_is_branch_specific_and_does_not_count_moving_car():
    path = np.zeros((42, 8))
    path[:, 0] = np.arange(len(path))
    path[6:16, 4] = 1
    parallel = path.copy()
    parallel[:, 1] = 3.5
    monitor = motion.JunctionExits({"a": path, "b": parallel}, 5, (0, 0, 0, 2, 1))
    assert monitor.update(0, [[12, 0, 0, 2, 1, 4, 0]]) == ((), ())
    assert monitor.update(0.2, [[36, 0, 0, 2, 1, 0, 0]]) == ((), ())
    car = [12, 0, 0, 2, 1, 0, 0]
    assert monitor.update(0.3, [car]) == (("a",), ())
    assert monitor.update(3.5, [car]) == (("a",), ())


def test_pull_in_geometry_and_release():
    road = np.zeros((40, 8))
    road[:, 0] = np.arange(40)
    road[:, 7] = 3
    ego = (0, 0, 0, 2, 0.9)
    points = road[5:22, :2] + [0, 2.75]
    widths = np.full(len(points), 2.5)
    path = motion.pull_in_path(road, 5, 21, points, widths, ego)
    assert np.allclose(path[:5], road[:5])
    assert np.allclose(path[-5:, :2], points[-5:])
    assert motion.inside_bay(path, np.array([20.4, 2.75]), 0, ego)
    assert not motion.inside_bay(path, np.array([20.4, 2.75]), 0.35, ego)
    assert not motion.inside_bay(path, np.array([21, 2.35]), 0, ego)
    assert motion.pull_in_path(road, 5, 21, points, widths - 0.4, ego) is None
    assert motion.pull_in_path(road, 5, 21, points - [0, 5.5], widths, ego) is None
    road[12, 4] = 1
    assert motion.pull_in_path(road, 5, 21, points, widths, ego) is None


def test_signal_eta_includes_stopped_launch_and_dwell():
    # Green observed 59.4 s from the start. Recorded trip reached the
    # entrance near 78 s and missed the one-second drop-off dwell.
    eta, optimistic = motion.remaining_time(80, 223, 145, 30 / 3.6, 7.5, True, 46.6, 0)
    assert 12.8 + eta > 78 > 12.8 + optimistic
    # A signal beyond the bay has no impact on reaching the bay.
    assert motion.remaining_time(80, 122, 145, 3, 0, False, 46.6, 4) == motion.remaining_time(
        80, 122, 145, 3, 0, False, 0, 0
    )


def test_turn_cap_requires_rear_clearance_and_alignment():
    road = np.zeros((40, 8))
    road[:, 0] = np.arange(40)
    road[:, 7] = 3
    road[:8, 4] = 1
    ego = (0, 0, 0, 2, 0.9)
    assert not motion.cleared_turn(road, 10, np.array([10, 0]), 0, ego)
    pos = np.array([11, 0])
    assert motion.cleared_turn(road, 11, pos, 0, ego)
    assert not motion.cleared_turn(road, 11, pos, 0.1, ego)
    assert not motion.cleared_turn(road, 11, pos + [0, 0.5], 0, ego)
    road[20, 3] = -6
    assert not motion.cleared_turn(road, 11, pos, 0, ego)
    road[20, 3] = 0
    road[20, 4] = 1
    assert not motion.cleared_turn(road, 11, pos, 0, ego)


def test_select_an_earlier_bay_only_if_approach_is_clear():
    road = np.zeros((60, 8))
    road[:, 0] = np.arange(60)
    road[:, 7] = 3
    ego = (0, 0, 0, 2, 0.9)

    def candidate(shift):
        start, end = 40 - shift, 55 - shift
        return motion.pull_in_path(
            road, start, end, road[start : end + 1, :2] + [0, 2.75], [2.5] * 16, ego
        )

    parked = [[55, 2.75, 0, 2, 1, 0, 0]]
    chosen, log = motion.select_bay([(i, candidate(i)) for i in (0, 3, 6, 9)], ego, parked)
    assert [c["result"] for c in log] == ["static_conflict", "static_conflict", "selected"]
    assert chosen[-1, 0] == 49
    assert motion.select_bay([(0, None), (3, candidate(3))], ego, parked)[0] is None


@pytest.mark.parametrize("count, expected", [(0, 104), (1, 98), (2, 92), (3, 86), (4, None)])
def test_bay_recheck_after_traffic_changes(count, expected):
    road = np.zeros((145, 8))
    road[:, 0] = np.arange(145)
    road[:, 7] = 3
    ego = (0, 0, 0, 2, 0.9)
    choices = []
    for shift in range(0, 19, 3):
        start, end = 107 - shift, 122 - shift
        points = road[start : end + 1, :2] + [0, 2.75]
        path = motion.pull_in_path(road, start, end, points, [2.5] * 16, ego)
        choices.append((start - 3, motion.steering_path(path)))
    parked = [[122 - 6 * j, 2.75, 0, 2, 1, 0, 0] for j in range(count)]

    def recheck(s, obstacles):
        return motion.reachable_bay(choices, s, round(s), np.array([s, 0]), 0, 7, ego, obstacles)

    assert recheck(80, parked) == expected
    if expected is not None:
        assert recheck(expected + 0.1, parked) is None
    # Traffic crossing the common approach rules out every candidate.
    assert recheck(80, parked + [[88, 4, -math.pi / 2, 1, 0.5, 0, -3]]) is None


@pytest.mark.parametrize("offset,angle", [(0.2, 0.12), (1.0, 0.29), (2.3, 0.21), (2.75, 0.04)])
def test_rejoin_geometry_and_new_blockers(offset, angle):
    road = np.zeros((90, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3
    pos = np.array([40.2, offset])
    extent = (0, 0, 0, 1.85, 0.9)
    plan = motion.rejoin_path(road, 40, pos, angle, extent, 2.5, 60)
    assert plan is not None and np.allclose(plan[40, :2], pos)
    assert np.allclose(plan[53:], road[53:])

    def clear(boxes):
        return motion.return_clear(road, plan, 40, pos, angle, 0, extent, boxes, 60)

    assert clear([])
    assert not clear([[50, 0, 0, 2, 0.95, 0, 0]])
    assert not clear([[20, 0, 0, 2, 0.95, 7, 0]])
    assert clear([[20, 0, 0, 2, 0.95, 0, 0]])
    assert motion.rejoin_path(road, 40, pos, angle, extent, 2.5, 53) is None
    road[52, 4] = 1
    assert motion.rejoin_path(road, 40, pos, angle, extent, 2.5, 60) is None


@pytest.fixture
def city(monkeypatch):
    """Load the simulation adapter without requiring a live CARLA installation."""
    import sys
    from types import ModuleType

    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    monkeypatch.setitem(sys.modules, "carla", ModuleType("carla"))
    spec = importlib.util.spec_from_file_location("city_adapter", tools / "drive_city.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


@pytest.mark.parametrize("near", [False, True])
def test_city_requires_continuous_dwell_at_either_destination(city, near):
    path = np.zeros((224, 8))
    path[:, 0] = np.arange(len(path))
    p = city.CityPlanner({"main": path}, "town", "preserve")
    try:
        p.state = "TO_DROP"
        p.near_committed = p.bay_ready = near
        p.station = 222.6
        p.ego.velocity = 0
        for t in (1.0, 1.9):
            p.now = t
            p.drive(path)
            assert not p.dropped
        p.hold()
        for t in (2.0, 2.95, 3.0):
            p.now = t
            p.drive(path)
            assert p.dropped == (t >= 3)
    finally:
        p.close()


def test_city_does_not_begin_or_continue_return_into_busy_lane(city):
    road = np.zeros((224, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3.0
    p = city.CityPlanner({"main": road}, "town", "preserve")
    try:
        p.state = "REJOIN_WAIT"
        p.previous_entrance = "main"
        p.index = 100
        p.station = 100
        p.live_limit = 4
        extent = (0, 0, 0, 1.85, 0.9)
        boxes = [[108, 0, 0, 2, 1, 0, 0]]
        p.return_context = (road, np.array([100, 2.75]), 0, extent, 2.5, boxes)
        assert max(p.rejoin_plan().velocity) == 0 and p.state == "REJOIN_WAIT"
        boxes.clear()
        assert max(p.rejoin_plan().velocity) > 0 and p.state == "REJOIN"
        boxes.append([75, 0, 0, 2, 1, 8, 0])
        assert max(p.rejoin_plan().velocity) == 0 and not p.returned_at
    finally:
        p.close()


def test_rear_vehicle_outside_four_seconds_can_close_during_return(city):
    road = np.zeros((224, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3
    pos = np.array([111, 2.75])
    extent = (0, 0, 0, 1.85, 0.9)
    plan = motion.rejoin_path(road, 111, pos, 0, extent, 2.5, 128)
    p = city.CityPlanner({"main": road}, "town", "preserve")
    try:
        p.state = "REJOIN_WAIT"
        p.previous_entrance = "main"
        p.index = 111
        p.station = 111
        p.live_limit = 5
        approaching = [81, 0, 0, 2, 1, 5, 0]
        cars = [approaching, [135, 0, 0, 2, 1, 3, 0]]
        p.return_context = (road, pos, 0, extent, 2.5, cars)
        assert motion.return_clear(road, plan, 111, pos, 0, 0, extent, cars, 128)
        assert max(p.rejoin_plan().velocity) == 0
        assert p.gap_checks[-1][1] == "short_rear_gap"
        assert p.gap_checks[-1][3] < 0
        approaching[0] = 40
        for i in range(1, 8):
            p.now = i * 0.05
            assert max(p.rejoin_plan().velocity) == 0
        assert p.gap_checks[-1][1] == "confirm_gap"
        p.now = 0.4
        assert max(p.rejoin_plan().velocity) > 0 and p.state == "REJOIN"
        assert p.gap_checks[-1][3] > 0
    finally:
        p.close()


def test_rolling_return_checks_again_after_launch_and_resets_delay_on_hold(city):
    road = np.zeros((224, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3
    p = city.CityPlanner({"main": road}, "town", "preserve")
    try:
        p.rolling = True
        p.state, p.previous_entrance = "REJOIN_WAIT", "main"
        p.index = p.station = 111
        p.live_limit = 8
        cars = [[96, 0, 0, 1.85, 0.9, 2.7, 0]]
        p.return_context = (road, np.array([111, 2.75]), 0, (0, 0, 0, 1.85, 0.9), 2.5, cars)
        for i in range(8):
            p.now = i / 20
            cars[0][0] = 96 + 2.7 * p.now
            cmd = max(p.rejoin_plan().velocity)
            assert (cmd > 0) == (i == 7)
        assert p.launch_start == 0.35 and p.state == "REJOIN"
        p.now = 0.4
        assert max(p.rejoin_plan().velocity) > 0
        assert p.in_motion[-1][4] == pytest.approx(p.gap_checks[-1][4] - 0.05)
        cars[0][5] = 7
        p.now = 0.45
        assert max(p.rejoin_plan().velocity) == 0
        assert p.in_motion[-1][1] == "short_rear_gap" and p.launch_start is None
        cars[:] = [[119, 0, 0, 2, 1, 0, 0]]
        p.now = 0.5
        assert max(p.rejoin_plan().velocity) == 0 and not p.in_motion[-1][5]
    finally:
        p.close()


def test_queue_profile_needs_a_fresh_gap_before_slow_launch(city):
    road = np.zeros((224, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3
    p = city.CityPlanner({"main": road}, "town", "preserve")
    try:
        p.rolling = True
        p.state, p.previous_entrance = "REJOIN_WAIT", "main"
        p.index = p.station = 111
        p.live_limit = 8
        cars = [[72, 0, 0, 1.85, 0.9, 3, 0]]
        p.return_context = (road, np.array([111, 2.75]), 0, (0, 0, 0, 1.85, 0.9), 2.5, cars)
        for i in range(7):
            p.now = i / 20
            assert max(p.rejoin_plan().velocity) == 0
        assert p.launch_profile == "accelerate"
        cars.append([132, 0, 0, 1.85, 0.9, 0, 0])
        p.queue_count = 1
        for i in range(7, 15):
            p.now = i / 20
            command = max(p.rejoin_plan().velocity)
            assert (command > 0) == (i == 14)
        assert p.launch_profile == "slow" and command <= 2.5
        p.queue_count = 0
        p.now += 0.05
        assert 0 < max(p.rejoin_plan().velocity) <= 2.5
    finally:
        p.close()


def test_wait_timeout_does_not_cancel_a_newly_started_merge(city):
    road = np.zeros((224, 8))
    road[:, 0] = np.arange(len(road))
    road[:, 7] = 3
    p = city.CityPlanner({"main": road}, "town", "preserve")
    try:
        p.index = 111
        p.live_limit = 5
        p.state = "REJOIN_WAIT"
        p.previous_entrance = "main"
        p.rejoin_since = 0
        p.now = 23.5
        p.return_context = road, np.array([111, 2.75]), 0, (0, 0, 0, 1.85, 0.9), 2.5, []
        assert max(p.rejoin_plan().velocity) > 0
        assert p.rejoin_since == p.now
        p.now = 25
        p.scene = city.sim.Scene(25)
        assert max(p.step_mission().velocity) > 0
        assert p.state == "REJOIN"
        p.now = 79
        assert max(p.step_mission().velocity) == 0
        assert p.state == "ASSISTANCE"
        assert p.log.events[-1]["reason"] == "deadline_expired"
    finally:
        p.close()
