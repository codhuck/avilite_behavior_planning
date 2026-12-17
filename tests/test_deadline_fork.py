"""The deadline review never resurrects a rejected road or a stale preparation."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    prefix = importlib.import_module("check_traffic_fork").plugin.__name__
    return importlib.import_module(prefix + ".planning.deadline_fork")


def policy(api, outcomes):
    base = api.ForkSelector((0, 0, 0), 0, 0.5)
    scene = api.ForkView(10, 10, 9, True, 4)
    return scene, api.DeadlineForkSelector(
        base, [api.Pair(scene, main, branch, 0) for main, branch in outcomes]
    )


def test_use_matched_excess_risk_only(api):
    scene, model = policy(api, [(11, 9), (11, 10), (9, 9), (13, 13)])
    assert model.base.select(scene, "ready").road == "main"
    assert model.select(scene, "ready").road == "branch"
    assert model.rank(scene, wait_s=0) == model.select(scene, "ready")
    assert model.select(scene, "pending").road == "main"
    assert model.select(None, "ready") is None
    assert model.select(scene, "rejected") is None
    assert model.select(api.ForkView(10, 10, 9, False, 0), "ready").road == "main"


@pytest.mark.parametrize("cases", [[(11, 9)] * 3, [(11, 9), (11, 9), (9, 12), (9, 9)]])
def test_do_not_switch_with_sparse_support_or_one_vote(api, cases):
    scene, model = policy(api, cases)
    assert model.select(scene, "ready").road == "main"
