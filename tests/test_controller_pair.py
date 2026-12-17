"""Guard the boundary between physical ego and recorded background traffic."""

import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def pair():
    path = Path(__file__).resolve().parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("pair_loader", path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    return importlib.import_module(loader.load_plugin().__name__ + ".scenarios.controller_pair")


@pytest.mark.parametrize("previous", [-3, 0, 0.5, 1.4])
def test_braking_and_reduced_request_are_immediate(pair, previous):
    assert pair.ramp(-4, previous, 0.1) == -4
    assert pair.ramp(0, previous, 0.1) == 0
    assert pair.ramp(0.02, previous, 0.1) == 0.02


def test_ramp_grows_from_zero_and_resets_after_braking(pair):
    last = -1.5
    for step in range(1, 18):
        last = pair.ramp(1.4, last, 0.1)
        assert last == pytest.approx(min(1.4, step * 0.1))
    assert pair.ramp(1.4, pair.ramp(-2, last, 0.1), 0.1) == 0.1


@pytest.mark.parametrize("variant", ["baseline", "ramp"])
def test_actuation_only_after_start(pair, monkeypatch, variant):
    @dataclass
    class Command:
        acceleration: float
        steer: float = 0.3

    w = object.__new__(pair.RecordedWorld)
    w.scene = SimpleNamespace(variant=variant, start_step=2)
    w.last_control = {}
    commands = []
    monkeypatch.setattr(
        pair.TownCarlaWorld, "control_ego_state", lambda self, cmd, dt: commands.append(cmd)
    )
    for i, acc in enumerate([1.4, -1.0, 1.4, -3.5]):
        w.tick_index = i
        original = Command(acc)
        w.control_ego_state(original, 0.1)
        assert original.acceleration == acc == w.last_control["raw_acceleration"]
    assert [c.acceleration for c in commands] == [
        1.4,
        -1.0,
        0.1 if variant == "ramp" else 1.4,
        -3.5,
    ]
    assert all(c.steer == 0.3 for c in commands)


def test_background_is_indexed_by_clock_only(pair):
    w = object.__new__(pair.RecordedWorld)
    w.scene = SimpleNamespace(tracks=[[{"x": 1}], [{"x": 2}]])
    assert w.physical_actors() == ()
    w.tick_index = 0
    w.advance_background(0.0)
    assert w.actor_states() == [{"x": 1}]
    w.tick_index = 1
    assert w.actor_states() == [{"x": 2}]
    w.tick_index = 2
    with pytest.raises(IndexError):
        w.actor_states()


def test_reject_different_map_or_simulator(pair):
    w = object.__new__(pair.RecordedWorld)
    w.scene = SimpleNamespace(reference={"physical_map_sha256": "A", "carla_version": "v"})
    for m, v in [("A", "x"), ("B", "v")]:
        with pytest.raises(ValueError):
            w.start_background(SimpleNamespace(map_sha256=m, version=v))
