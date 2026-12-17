"""Exercise the shadow merge rule with current and cached coverage."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "merge_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    return SimpleNamespace(
        v=importlib.import_module(name + ".perception.sector_visibility"),
        e=importlib.import_module(name + ".perception.crossing_evidence"),
        m=importlib.import_module(name + ".planning.merge_continuation"),
    )


class Trial:
    def __init__(self, api, bound=3):
        v = api.v
        self.api = api
        self.zone = v.SectorMonitor(v.cells(0, 2, -1, 1, 1, 1), v.cells(0, 2, 12, 20, 1, 2))
        self.guard = api.e.CrossingGuard()
        self.policy = api.m.MergeContinuation(self.zone, 4, 2, bound)

    def step(
        self,
        i,
        *,
        blind=(),
        camera=False,
        speed=1,
        veto=False,
        distance=None,
        sources=4,
        hit=False,
        old=False,
        lateral=0,
    ):
        now = i / 10
        scans = []
        for shift in (-0.4, -0.2, 0.2, 0.4)[:sources]:
            points = [[20, 2 * y + shift] for n, y in enumerate((0, 14, 18)) if n not in blind]
            if hit:
                points.extend([[1, 14]] * 3)
            scans.append((np.array([-18, shift]), np.array(points)))
        m = self.zone.update(now, scans, [0], 0, camera)
        self.guard.update(
            i, self.api.e.Evidence("clear", m.status, m.covered, m.returns + m.upstream), None
        )
        previous = getattr(self, "reading", None)
        self.reading = m
        pose = self.api.m.Approach(-i / 10 if distance is None else distance, lateral, 0)
        return self.policy.update(
            now, pose, speed, previous if old else m, self.guard.reason, unobstructed=not veto
        )

    def confirm(self):
        for i in range(11):
            decision = self.step(i)
            assert not decision.limited
        assert self.guard.reason == "clear"
        return decision


def test_bounded_advice_does_not_relabel_a_blind_cell(api):
    t = Trial(api)
    assert t.confirm().reason == "confirmed"
    for i in range(11, 21):
        advice = t.step(i, blind=(1,))
        assert t.reading.missing_now == (1,)
        assert advice.limited and advice.margin_m > 0 and advice.critical_speed_mps > 3
    assert t.guard.reason == "unobserved" and t.reading.covered == 2
    assert t.step(21).limited
    for i in range(22, 32):
        result = t.step(i)
    assert result.reason == "confirmed" and not result.limited


@pytest.mark.parametrize(
    "failure",
    [
        {"camera": True},
        {"veto": True},
        {"speed": 0},
        {"speed": float("nan")},
        {"speed": 5},
        {"distance": 0},
        {"distance": -4},
        {"distance": -1.05},
        {"lateral": 4},
        {"sources": 3},
        {"hit": True},
        {"old": True},
        {"blind": (0,)},
        {"blind": (1, 2)},
        {"blind": (2,)},
    ],
)
def test_a_veto_revokes_until_full_confirmation(api, failure):
    t = Trial(api)
    t.confirm()
    assert t.step(11, blind=(1,)).limited
    assert not t.step(12, **{"blind": (1,), **failure}).limited
    assert not t.step(13, blind=(1,)).limited
    for i in range(14, 25):
        outcome = t.step(i)
    assert outcome.reason == "confirmed"
    assert t.step(25, blind=(1,)).limited


@pytest.mark.parametrize("frame", [9, 10, 12])
def test_clock_gap_or_reorder(api, frame):
    t = Trial(api)
    t.confirm()
    assert not t.step(frame, blind=(1,)).limited
    assert not t.step(frame + 1, blind=(1,)).limited


@pytest.mark.parametrize("bound", [None, 6, 14])
def test_unknown_or_fast_traffic(api, bound):
    t = Trial(api, bound)
    t.confirm()
    assert not t.step(11, blind=(1,)).limited


def test_no_start_or_permission_from_partial_coverage(api):
    t = Trial(api)
    for i in range(30):
        assert not t.step(i, blind=(1,)).limited
    t = Trial(api)
    for i in range(11):
        assert not t.step(i, distance=0.1, speed=0).limited
    assert not t.step(11, blind=(1,)).limited


@pytest.mark.parametrize("bound", [0, -1, float("nan"), float("inf")])
def test_invalid_bounds(api, bound):
    with pytest.raises(ValueError):
        Trial(api, bound)
