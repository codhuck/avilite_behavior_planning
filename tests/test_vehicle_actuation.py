"""Physical pedal contracts; CARLA response is validated in recorded runs."""

import importlib
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def tracker():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("actuation_loader", root / "tools/_bootstrap.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    plugin = loader.load_plugin()
    return importlib.import_module(
        plugin.__name__ + ".execution.vehicle_actuation"
    ).AccelerationTracker()


def test_launch_is_ramped_and_does_not_mean_full_throttle(tracker):
    pedals = tracker.update(3, 0, 0.1)
    assert pedals.requested_acceleration == pytest.approx(0.15)
    assert 0 < pedals.throttle < 0.15 and pedals.brake == 0


def test_stop_clears_accumulated_throttle_and_brakes_immediately(tracker):
    for _ in range(50):
        tracker.update(2, 4, 0.1)
    pedals = tracker.update(-4, 4, 0.1)
    assert pedals.throttle == 0 and pedals.brake > 0
    assert pedals.requested_acceleration == -4
    assert tracker.integral <= 0
    assert tracker.update(0, 0, 0.1).brake > 0
    assert tracker.update(2, 0, 0.1).brake == 0


def test_measured_acceleration_reduces_pedal_for_same_request(tracker):
    other = type(tracker)()
    tracker.update(2, 3, 0.1)
    other.update(2, 3, 0.1)
    steady = tracker.update(2, 3, 0.1)
    fast = other.update(2, 3.4, 0.1)
    assert fast.measured_acceleration == pytest.approx(4)
    assert fast.throttle < steady.throttle


def test_negative_acceleration_request_never_retains_cruise_throttle(tracker):
    for _ in range(20):
        tracker.update(2, 5, 0.1)
    stop = tracker.update(-0.1, 5, 0.1)
    assert stop.throttle == 0


@pytest.mark.parametrize(
    "requested,speed,dt", [(float("nan"), 0, 0.1), (0, -1, 0.1), (0, 1, 0), (0, 1, 0.5)]
)
def test_invalid_input_rejected(tracker, requested, speed, dt):
    with pytest.raises(ValueError):
        tracker.update(requested, speed, dt)


def test_gentle_low_speed_stop_coasts_but_urgent_stop_still_brakes(tracker):
    gentle = tracker.update(-0.2, 1.3, 0.1)
    assert gentle.throttle == gentle.brake == 0
    urgent = tracker.update(-3, 1.3, 0.1)
    assert urgent.throttle == 0 and urgent.brake > 0
    hold = tracker.update(0, 0.02, 0.1)
    assert hold.brake > 0 and hold.throttle == 0


def test_launch_cap_prevents_integrator_windup_while_stalled(tracker):
    for _ in range(100):
        pedals = tracker.update(2, 0.05, 0.1)
        assert 0 <= pedals.throttle <= 0.35 and pedals.brake == 0
    integral = tracker.integral
    for _ in range(100):
        tracker.update(2, 0.05, 0.1)
    assert tracker.integral == integral
    assert tracker.update(-3, 0.05, 0.1).brake > 0
