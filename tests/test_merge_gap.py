"""Moving traffic on the lane beside a drop-off."""

import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "merge_gap", Path(__file__).parents[1] / "planning/merge_gap.py"
)
gap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gap)


def evaluate(*boxes, cap=2):
    return gap.assess_merge(
        [10, 50, 0, 90, 0, 0, 0, 3],
        [7.25, 50],
        math.pi / 2,
        (0, 0, 0, 1.85, 0.9),
        boxes,
        13,
        cap,
    )


def car(offset, speed, side=0):
    return [10 + side, 50 + offset, math.pi / 2, 1.95, 0.92, 0, speed]


def test_limiting_follower_can_be_further_away():
    near, far = car(-21, 1), car(-40, 6)
    assert evaluate(near).reason == "gap_available"
    a = evaluate(near, far)
    assert a == evaluate(far, near)
    assert a.reason == "short_rear_gap"
    assert a.rear_margin < 0 and a.horizon > 10
    assert evaluate(car(-40, 6, 3)).rear_margin is None


def test_leader_can_stop_and_follower_can_close():
    assert evaluate(car(12, 4)).reason == "short_front_gap"
    assert evaluate(car(22, 4)).front_margin > 0
    assert evaluate(car(22, -2)).front_margin < 0
    assert evaluate(car(-40, 3)).rear_margin > 0
    assert evaluate(car(-40, 3), cap=1).rear_margin < 0
    assert evaluate(car(-30, math.nan)).reason == "merge_unavailable"
    assert evaluate(cap=0).reason == "merge_unavailable"


@pytest.mark.parametrize("failure", ["obstacle", "delay", "traffic", "repeat"])
def test_recheck_after_interruption(failure):
    gate = gap.MergeGate()
    ok = evaluate(car(-65, 3))
    for i in range(7):
        assert not gate.allow(i * 0.05, ok, True)
    t = {"delay": 0.6, "repeat": 0.30}.get(failure, 0.35)
    obs = evaluate(car(-15, 6)) if failure == "traffic" else ok
    assert not gate.allow(t, obs, failure != "obstacle")
    assert not gate.allow(t + 0.05, ok, True)
    for i in range(2, 9):
        accepted = gate.allow(t + i * 0.05, ok, True)
    assert accepted


def test_launch_reserve_rejects_rapidly_shrinking_gap():
    gate = gap.MergeGate()
    for i in range(8):
        obs = evaluate(car(-36 + 0.14 * i, 2.45 + 0.06 * i))
        assert obs.rear_margin > 0
        assert not gate.allow(i * 0.05, obs, True)
    assert gate.shrinking
    for i in range(8, 28):
        allowed = gate.allow(i * 0.05, evaluate(car(-34, 2.8)), True)
    assert allowed


@pytest.mark.parametrize("distance,speed", [(13, 0), (13, 2), (1.5, 0), (0.3, 3)])
def test_launch_envelope_bounds_closure_throughout_motion(distance, speed):
    horizon, loss = gap.launch_envelope(distance, speed)
    for follower in (0, 1.4, 2.8, 3.6, 8):
        samples = []
        for i in range(1001):
            t = horizon * i / 1000
            ramp = min(max(t - gap.ROLL_DELAY, 0), (gap.ROLL_SPEED - speed) / gap.ROLL_ACCEL)
            cruise = max(0, t - gap.ROLL_DELAY - ramp)
            x = speed * (t - cruise) + 0.5 * gap.ROLL_ACCEL * ramp**2 + cruise * gap.ROLL_SPEED
            samples.append(follower * t - x)
        assert x == pytest.approx(distance)
        assert loss(follower) == pytest.approx(max(samples), abs=0.0001)


def test_rolling_launch_honours_rear_traffic_and_stopping_distance():
    def assess(*cars, cap=8, velocity=0):
        return gap.assess_merge(
            [10, 50, 0, 90, 0, 0, 0, 3],
            [7.25, 50],
            math.pi / 2,
            (0, 0, 0, 1.85, 0.9),
            cars,
            13,
            cap,
            rolling_speed=velocity,
        )

    assert assess(car(-14, 2.7)).reason == "gap_available"
    assert assess(car(-14, 4.5)).reason == "short_rear_gap"
    assert assess(car(-6, 1)).reason == "short_rear_gap"
    assert assess(car(21, 0)).reason == "short_front_gap"
    assert assess(car(-50, 3), cap=3).reason == "merge_unavailable"
    assert assess(car(-50, 3), velocity=math.nan).reason == "merge_unavailable"
    assert evaluate(car(-14, 2.7)).reason == "short_rear_gap"


def test_launch_delay_is_counted_once_per_uninterrupted_command():
    start, initial = gap.launch_envelope(13)
    later, remaining = gap.launch_envelope(13, elapsed=0.25)
    assert start - later == pytest.approx(0.25)
    assert initial(3.2) - remaining(3.2) == pytest.approx(0.25 * 3.2)
    assert gap.launch_envelope(13, elapsed=10)[0] == pytest.approx(start - gap.ROLL_DELAY)
