"""Paired decisions with perturbed tracks, map splits and lane-based departure checks."""

import importlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings
from shapely.geometry import LineString


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("transfer_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = module.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield SimpleNamespace(
        scenes=importlib.import_module(name + ".scenarios.behavior_transfer"),
        guard=importlib.import_module(name + ".scenarios.guarded_transfer"),
        model=importlib.import_module(name + ".planning.transfer_ranker"),
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_layouts_seeds_and_readiness_pairs(api):
    scenes = api.scenes
    rows = list(scenes.matrix())
    assert len(rows) == len({r.name for r in rows}) == 192
    assert len(set().union(*scenes.SPLITS.values())) == sum(map(len, scenes.SPLITS.values()))
    for seed in {r.seed for r in rows}:
        group = [r for r in rows if r.seed == seed]
        assert len(group) == 4
        assert len({replace(r, busy=False, fault="clean") for r in group}) == 1
        assert {r.busy for r in group if r.fault == "clean"} == {True, False}
        assert {r.busy for r in group if r.fault != "clean"} == {True, False}


@pytest.mark.parametrize("fault", ["bias", "delay", "dropout", "occlusion"])
def test_fault_leaves_truth_untouched(api, fault):
    pm = SimpleNamespace()
    feed = api.scenes.TrackFeed(pm, fault)
    truth = api.scenes.AgentState(agent_id=12, x=8, y=2, theta=0, velocity=5)
    for i in range(5):
        pm.simulation_time = 1.8 + 0.05 * i
        pm.agent_vehicles = [truth]
        feed.perceive()
    assert (truth.x, truth.y, truth.velocity) == (8, 2, 5)
    assert pm.frame_valid == (fault != "dropout")
    assert feed.affected > 0
    assert pm.behavior_observed_at == pytest.approx(1.8 if fault == "delay" else 2)
    if fault in ("occlusion", "dropout"):
        assert pm.agent_vehicles == []
    else:
        (track,) = pm.agent_vehicles
        assert track is not truth
        assert track.velocity == pytest.approx(4.5 if fault == "bias" else 5)


def test_lane_gap_keeps_missing_vehicle_until_passed(api):
    lane = LineString([(0, 4), (10, 4), (25, 7), (40, 12)])
    gate = api.guard.ExitGap(lane, (40, 12), 42, 3)
    ego = SimpleNamespace(x=0, y=0, length=4, width=2)
    rear = api.scenes.AgentState(agent_id=20, x=-50, y=4, theta=0, velocity=4)
    assert gate.station(-50, 4) == -50
    assert gate.assess(ego, [rear], 0) == "rear_catch_up"
    assert gate.assess(ego, [], 0) == "lost_rear_track"
    assert gate.assess(ego, [replace(rear, x=12)], 0) == "clear"
    assert gate.assess(ego, [], 0) == "clear"
    assert gate.assess(ego, [replace(rear, x=-150)], 0) == "clear"
    assert gate.assess(ego, [rear, rear], 0) == "invalid_tracks"
    assert gate.assess(ego, [rear], 0.31) == "invalid_tracks"
    assert gate.assess(ego, [replace(rear, velocity=float("nan"))], 0) == "invalid_tracks"


def test_guard_does_not_release_busy_or_unobserved_departure(api):
    case = next(c for c in api.scenes.matrix() if c.family == "exit" and c.busy)
    arc = np.arange(-4, 57, 0.5)
    lane = dict(town=case.town, arc=arc, xy=np.c_[arc, 0 * arc], width=3.8)
    f = api.guard.GuardedTransferFixture(replace(case, rear_distance=180), lane)
    try:
        f.prepare_checkpoint()
        assert f.features()["ready"] == 0
        f.intervene("prepare")
        action = api.scenes.BehaviorAction.FOLLOW
        ctx = f.context(f.ex)
        assert f.skills.assess(f.ex, action, ctx).reason == "await_route"
        stale = replace(ctx, healthy=False)
        assert f.skills.assess(f.ex, action, stale).reason == "observation_unavailable"
        with pytest.raises(ValueError):
            f.intervene("wait")
    finally:
        f.ex.stop()


def pairs(model):
    rows = []
    for ready in (0, 1) * 4:
        obs = dict.fromkeys(model.SCENE + model.STATUS, 0.0)
        obs.update(ready=ready, remaining=20, active_wait=1)
        outcomes = [
            dict(
                intent=action,
                features=obs.copy(),
                on_time=bool(i == ready),
                start_delay=1 if i == ready else None,
                elapsed=10 if i == ready else 30,
                collision=False,
                outside=False,
            )
            for i, action in enumerate(model.REQUESTS)
        ]
        rows.append(dict(valid=True, outcomes=outcomes))
    return rows


@pytest.mark.parametrize("mode", ["scene", "direct", "transition"])
def test_decision_uses_only_observations(api, mode):
    m = api.model
    rows = pairs(m)
    model = json.loads(json.dumps(m.fit(rows, mode, 0.5)))
    obs = rows[0]["outcomes"][0]["features"]
    first = m.predict(model, obs)
    assert first == m.predict(
        model, dict(obs, release=2000, seed=54, town="unknown", collision=True)
    )
    second = m.predict(model, dict(obs, ready=1))
    if mode == "scene":
        assert first == second
    else:
        assert m.choose(first) == "wait" and m.choose(second) == "prepare"
    if mode == "transition":
        assert first["prepare"]["delay"] == pytest.approx(1)
        assert first["prepare"]["start"] < first["wait"]["start"]
    with pytest.raises(ValueError):
        m.predict(model, dict(obs, remaining=0))
    rows[0]["outcomes"][1]["features"]["ready"] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        m.fit(rows, mode, 1)
