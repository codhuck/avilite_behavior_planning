"""Exercise the simulator handover contract without a torch dependency."""

import importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from _bootstrap import load_plugin

    package = load_plugin().__name__
    d = importlib.import_module(package + ".planning.recovery_diffusion")
    p = importlib.import_module(package + ".planning.recovery_choice")
    s = p.Scene(0, 0, 0, 12, 0, 14, ())
    dec = SimpleNamespace(plan=p.PassPlanner().solve(s), reason="start_pass")
    return d, p, s, dec


class Sampler:
    cancelled = False
    jump = False

    def start(self, mode, seed, stamp, source, ids):
        self.mode = mode
        self.initial = source
        return {"nfe": 6}

    def complete(self, stamp, source, ids):
        self.final = source
        path, pose, _ = source
        dx = np.arange(1, 81) * 1.1
        dy = np.interp(dx + pose[0], *path.path.T) - pose[1] + 0.2
        xy = np.c_[dx, dy]
        if self.jump:
            xy[0, 0] = 12
        return {"nfe": 12, "transport": None}, xy

    def cancel(self):
        self.cancelled = True


def frame(s, i):
    return replace(s, stamp=i * 0.05, x=i * 0.05 * s.v)


@pytest.mark.parametrize("mode", ["refresh", "diffusion", "guided", "guided_refresh"])
def test_release_and_updates(parts, mode):
    d, _, s, dec = parts
    worker = Sampler()
    r = d.Refinement(worker, mode, 35)
    for i in range(6):
        assert r.tick(frame(s, i), dec) == 0
    refreshed = mode in ("refresh", "guided_refresh")
    assert (worker.initial is worker.final) == (not refreshed)
    assert worker.final[1][0] == pytest.approx(1.8 if refreshed else 0)
    offset = r.tick(frame(s, 6), dec)
    assert -0.35 <= offset < 0
    r.record(0.3, offset, 0, 0)
    r.record(0.3, offset, 0, -0.01)
    assert len(r.events[0]["controls"]) == 1
    assert r.tick(frame(s, 7), SimpleNamespace(plan=dec.plan, reason="crossing")) == 0
    assert r.events[0]["end"] == "veto"


@pytest.mark.parametrize("case", ["clock", "brake", "late", "switch", "invalid"])
def test_cancel_pending(parts, case):
    d, p, s, dec = parts
    worker = Sampler()
    r = d.Refinement(worker, "refresh", 22)
    assert r.tick(s, dec) == 0
    current = frame(s, 1)
    if case == "clock":
        current = s
    if case == "brake":
        dec.reason = "brake"
    if case == "late":
        current = frame(s, 5)
    if case == "switch":
        dec.plan = p.HomePlanner().solve(current)
    if case == "invalid":
        current = replace(current, v=float("nan"))
    assert r.tick(current, dec) == 0
    assert worker.cancelled and r.event is None


def test_reject_jump_and_count_once(parts):
    d, _, s, dec = parts
    worker = Sampler()
    worker.jump = True
    r = d.Refinement(worker, "diffusion", 11)
    assert all(r.tick(frame(s, i), dec) == 0 for i in range(10))
    assert len(r.events) == 1
    assert r.events[0]["end"] == "discontinuous_start"


def test_forecast_conflict_and_boundary(parts):
    d, p, s, dec = parts
    zero = np.array([[0.0, 100.0], [0.0, 0.0]])
    assert d.check_path(s, None, dec.plan, zero) is None
    conflict = replace(s, tracks=(p.Track("stopped", 12, -0.5, 0),))
    assert d.check_path(conflict, None, dec.plan, zero) == "conflict"
    assert d.check_path(s, None, dec.plan, zero + [[0, 0], [2, 2]]) == "boundary"


def test_encoder_road_handedness(parts):
    d, p, s, dec = parts
    r = d.Refinement(Sampler(), "refresh", 15)
    r.tick(replace(s, tracks=(p.Track("passing", 10, -3.5, 14),)), dec)
    _, _, data = r.worker.initial
    assert np.allclose(data["lanes"][0, 1, :, 1], 3.5)
    assert data["neighbor_agents_past"][0, 0, -1, 1] == pytest.approx(3.5)


@pytest.mark.parametrize("point", [0, 1, 8, 29])
def test_jump_cannot_move_down_the_path(parts, point):
    d, _, _, _ = parts
    xy = np.c_[np.arange(1, 81) * 0.9, np.zeros(80)]
    d.check_steps(xy, 9)
    xy[point:, 1] += 5.0
    with pytest.raises(ValueError, match="discontinuous_path" if point else "discontinuous_start"):
        d.check_steps(xy, 9)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_validate_before_projection(parts, bad):
    d, _, _, _ = parts
    xy = np.zeros((80, 2))
    xy[38, 1] = bad
    with pytest.raises(ValueError, match="invalid_prediction"):
        d.check_steps(xy, 8)


def test_reference_in_moving_ego_frame(parts):
    from recovery_worker import reference

    d, _, s, dec = parts
    s = replace(s, x=45, y=-0.6, vy=-1.2)
    source = d.snapshot(s, dec.plan.lane, [{}])
    path = np.asarray(reference(source))
    assert path.shape == (30, 2)
    assert path[0, 0] == pytest.approx(0.1 * np.hypot(s.v, s.vy), abs=0.01)
    assert abs(path[0, 1]) < 0.02
    # End the reference on the selected road lane, even after rotation.
    c, sn = np.cos(source[1][2]), np.sin(source[1][2])
    assert path[-1] @ [sn, c] + source[1][1] == pytest.approx(-dec.plan.lane, abs=0.005)


def test_worker_reconditions_only_on_refresh(parts):
    from tempfile import TemporaryDirectory

    from recovery_worker import ModelWorker

    d, _, s, dec = parts
    packets = []
    worker = ModelWorker.__new__(ModelWorker)
    worker.send = lambda **packet: packets.append(packet)
    with TemporaryDirectory() as folder:
        worker.inputs = Path(folder) / "inputs.npz"
        worker.output = Path(folder) / "outputs.npy"
        np.save(worker.output, np.zeros((80, 2)))
        src = d.snapshot(s, dec.plan.lane, [{}])
        worker.start("guided_refresh", 2, 0, src, [])
        updated = d.snapshot(replace(s, v=7), dec.plan.lane, [{}])
        worker.complete(0.15, updated, [])
        assert packets[0]["mode"] == "refresh"
        assert packets[0]["reference"][0][0] == pytest.approx(1.2)
        assert packets[1]["reference"][0][0] == pytest.approx(0.7)
        worker.start("finish", 2, 0, src, [])
        assert packets[-1]["reference"] is None
