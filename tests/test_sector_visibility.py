"""Finite rays, occlusion and fixed-position priority decisions."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "sector_bootstrap", Path(__file__).parents[1] / "tools/_bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    name = bootstrap.load_plugin().__name__
    return SimpleNamespace(
        v=importlib.import_module(name + ".perception.sector_visibility"),
        e=importlib.import_module(name + ".perception.crossing_evidence"),
        r=importlib.import_module(name + ".planning.route_obligations"),
    )


def test_first_echo_blocks_far_return(api):
    pts = api.v.first_echo([[0, 0], [np.inf, 2], [10, 0], [2, 0], [4, 1]])
    np.testing.assert_allclose(pts, [[2, 0], [4, 1]])
    box = api.v.cells(3, 5, -1, 1, 1, 1)
    assert api.v.traversal_counts(box, [0, 0], pts[:1]).item() == 0


def test_parallel_short_and_grazing_beams(api):
    box = api.v.cells(3, 5, -1, 1, 1, 1)
    pts = np.array([[1, 0], [10, 0], [4, 0], [10, 3.5], [10, -4], [-10, 0]])
    assert api.v.traversal_counts(box, [0, 0], pts).item() == 1
    assert api.v.traversal_counts(box, [4, -2], [[4, 4]]).item() == 1


def test_mask_only_fully_enclosed_cells(api):
    grid = api.v.cells(-1, 1, -0.9, 0.9, 2, 1)
    assert api.v.under_body(grid, [0, 0], 0, 4, 2).all()
    assert not api.v.under_body(grid, [0, 0.2], 0, 4, 2).any()
    assert not api.v.under_body(grid, [0, 0], np.pi / 4, 4, 2).any()


def test_no_release_without_coverage_or_after_stale_input(api):
    grid = api.v.cells(0, 2, 0, 2, 1, 1)
    monitor = api.v.SectorMonitor(grid)
    beams = [(np.array([-1.0, y]), np.array([[5, y]])) for y in (0.5, 1.5)]
    assert monitor.update(1, beams, [0], 0, False).status == "clear"
    assert monitor.update(1, beams, [0], 0, False).status == "unknown"
    assert monitor.update(1.1, beams[:1], [5], 0, False).status == "unknown"
    assert monitor.update(1.2, beams, [4], 0, True).status == "unknown"
    assert monitor.update(1.3, beams, [4], 1, False).status == "unknown"
    assert monitor.update(1.4, beams, [4], 3, False).status == "occupied"
    assert monitor.update(1.5, beams, [np.nan], 0, False).status == "unknown"


@pytest.mark.parametrize("kind", ["entry", "zebra"])
def test_stationary_wait_clear_and_reblock(api, kind):
    # Synthetic static ego. No clock timeout, motion or passage over a line.
    if kind == "entry":
        monitor = api.v.SectorMonitor(
            api.v.cells(0, 6, -2, 8, 3, 4), api.v.cells(0, 9, 8, 16, 3, 2)
        )
    else:
        monitor = api.v.SectorMonitor(api.v.cells(0, 3, -2.3, 2.3, 2, 4))
    guard = api.e.CrossingGuard()
    zone = api.r.PriorityZone(kind, 2, 4)
    pose = api.r.Approach(0.25, 0, 0)
    origin = np.array([-1.0, 0.0])
    centers = (monitor.grid[:, :2] + monitor.grid[:, 2:]) / 2
    scans = []
    for y in (-1.0, 1.0):
        src = origin + [0, y]
        scans.append((src, src + 20 * (centers - src)))

    def tick(i, blocked=False, missing=False):
        frame = list(scans)
        if blocked:
            frame[0] = (origin, np.repeat(centers[-1:], 3, axis=0))
        m = monitor.update(i / 10, [] if missing else frame, np.zeros(monitor.count), 0, False)
        guard.update(i, api.e.Evidence("clear", m.status, m.covered, m.returns + m.upstream), None)
        return zone.update(i / 10, pose, guard.reason, 0)

    for i in range(45):
        assert tick(i, blocked=True).action == api.r.BehaviorAction.YIELD
    for i in range(45, 55):
        assert tick(i) is not None
    assert tick(55) is None
    assert tick(56, blocked=True).action == api.r.BehaviorAction.YIELD
    for i in range(57, 67):
        assert tick(i) is not None
    assert tick(67, missing=True) is not None
    assert tick(68) is not None
