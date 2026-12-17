"""Regression checks for held-out behavior choices with changing pedestrian intent."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("switch_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    name = mod.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield SimpleNamespace(
        **{
            k: importlib.import_module(name + "." + v)
            for k, v in dict(
                scenes="scenarios.switch_challenges",
                loop="scenarios.crossing_loop",
                moving="scenarios.moving_refresh",
                previous="scenarios.motion_choices",
                reserve="planning.crossing_reserve",
                choice="planning.transition_choice",
                policy="planning.behavior_policy",
            ).items()
        }
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_independent_scripts(api):
    old = set().union(*api.previous.SPLIT.values())
    assert old.isdisjoint(api.scenes.LENGTHS)
    cases = list(api.scenes.walkers()) + list(api.scenes.buses())
    assert len(cases) == len({c.name for c in cases}) == 40
    assert len({c.seed for c in cases}) == 10
    for seed in {c.seed for c in cases}:
        group = [c for c in cases if c.seed == seed]
        assert len(group) == 4
        if isinstance(group[0], api.scenes.WalkerScript):
            assert len({replace(c, target=c.walk, ack=0) for c in group}) == 1
        else:
            assert len({replace(c, name="shared", preparation_delay=0, ack=0) for c in group}) == 1


@pytest.mark.parametrize(
    "kwargs", [{"change": 1.5}, {"walk": -1}, {"target": 5}, {"ack": float("nan")}]
)
def test_bad_crossing(api, kwargs):
    with pytest.raises(ValueError):
        replace(next(api.scenes.walkers()), **kwargs)


def test_hidden_sprint_not_in_observations(api):
    s = next(api.scenes.walkers())
    observations = []
    for case in (s, replace(s, target=3.35)):
        f = api.scenes.WalkerFixture(case, dict(town=s.town, xy=[[0, 0], [80, 0]]))
        try:
            f.prepare_checkpoint()
            observations.append((f.features(), f.actors_at(3)[0].velocity))
        finally:
            f.ex.stop()
    assert observations[0][0] == observations[1][0]
    assert observations[0][1] != observations[1][1]


def test_reserve_margin(api):
    ego = SimpleNamespace(x=0, y=0, width=2, length=4.5, velocity=3)
    actor = SimpleNamespace(x=5.1, y=8, width=0.5, length=0.5, velocity=0.55)
    assert api.reserve.needs_reserve(ego, actor, 0.05)
    actor.x = 18
    assert not api.reserve.needs_reserve(ego, actor, 0.05)
    actor.x = -4
    assert not api.reserve.needs_reserve(ego, actor, 0.05)
    assert api.reserve.needs_reserve(ego, actor, float("nan"))


def test_reserve_brakes_before_delayed_sprint(api):
    s = replace(next(api.scenes.walkers()), target=3.35)
    f = api.scenes.WalkerFixture(s, dict(town=s.town, xy=[[0, 0], [80, 0]]))
    try:
        f.prepare_checkpoint()
        f.intervene("reactive")
        guard = api.reserve.CrossingReserve(f.task.policy, f.ex.pm)
        f.task.policy = guard
        while f.ex.elapsed_sim_time < 2.5:
            f.tick(replan_dt=0.2)
        assert 1.5 < guard.first_hold < s.change
        assert f.task.state == "CANCELLING"
        assert f.task.policy.policy.intent == "reactive"
    finally:
        f.ex.stop()


def test_retreat_must_be_observed_continuously(api):
    guard = api.loop.CrossingProbe()
    ego = SimpleNamespace(x=0, y=0, width=2, length=4.5, velocity=3)
    actor = SimpleNamespace(
        x=4.7, y=8, width=0.5, length=0.5, velocity=0.55, theta=-np.pi / 2, agent_id=2
    )
    guard.observe(ego, actor, 0, 0)
    assert guard.hold
    actor.theta = np.pi / 2
    for i in range(1, 8):
        guard.observe(ego, actor, i * 0.05, i * 0.05)
        assert guard.hold
    # A gap restarts the timer, and repeated use of a sample cannot release it.
    for i in range(10):
        guard.observe(ego, actor, 1 + i * 0.05, 1 + i * 0.05)
        assert guard.hold
    guard.observe(ego, actor, 1.51, 1.45)
    assert guard.hold
    guard.observe(ego, actor, 1.55, 1.5)
    assert not guard.hold


@pytest.mark.parametrize("change", [2.75, 3.25, 3.75])
def test_late_acceleration_after_steady_track(api, change):
    case = api.scenes.WalkerScript("Town06", 94300, 8.3, 8.7, 0.45, 1.2, 3.45, change, 2.8)
    f = api.loop.LoopFixture(case, dict(town=case.town, xy=[[0, 0], [80, 0]]))
    try:
        f.prepare_checkpoint()
        f.intervene("reactive")
        f.enable_probe()
        outcome = f.finish()
        assert outcome["safe_completion"] and outcome["on_time"]
        assert any(e["hold"] and e["time"] < change for e in f.task.probe.events)
    finally:
        f.ex.stop()


@pytest.fixture
def moving_case(api):
    case = next(api.scenes.walkers())
    f = api.loop.LoopFixture(case, dict(town=case.town, xy=[[0, 0], [80, 0]]))
    try:
        f.prepare_checkpoint()
        f.intervene("reactive")
        f.enable_probe()
        for _ in range(4):
            f.tick(replan_dt=0.2)
        x = np.linspace(0, 21, 80)
        source = dict(stamp=1.45, pose=[1.9, 0, 0])
        yield f, np.c_[x, 0.2 * np.sin(np.pi * x / 21) ** 2], source
    finally:
        f.ex.stop()


@pytest.mark.parametrize(
    "condition,reason",
    [
        ("old", "expired"),
        ("future", "expired"),
        ("changed", "tree_hold"),
        ("priority", "tree_hold"),
        ("invalid", "invalid_prediction"),
        ("outside", "outside_corridor"),
    ],
)
def test_live_rejection_preserves_path(api, moving_case, condition, reason):
    f, xy, source = moving_case
    req = f.skills.request_id
    previous = f.ex.local_planner.global_plan
    if condition == "old":
        source["stamp"] = 0.0
    if condition == "future":
        source["stamp"] = 1.9
    if condition == "changed":
        req = "other"
    if condition == "priority":
        f.task.probe.hold = True
    if condition == "invalid":
        xy[0, 0] = float("nan")
    if condition == "outside":
        xy[:, 1] = 3.0
    assert api.moving.apply_prediction(f, xy, source, req) == (reason, 0.0)
    assert f.ex.local_planner.global_plan is previous
    assert f.ex.global_planner.global_plan is previous


def test_live_correction_reaches_controller_without_switch(api, moving_case):
    f, xy, source = moving_case
    ex = f.ex
    route = f.skills._active_route
    controller, planner, req = ex.controller, ex.local_planner, f.skills.request_id
    reason, offset = api.moving.apply_prediction(f, xy, source, req)
    assert reason == "clear" and 0 < offset <= 0.35
    assert np.all(np.array(f.skills._active_route.velocity) <= route.velocity)
    assert np.array_equal(f.skills._active_route.path[:9], route.path[:9])
    f.tick(replan_dt=0.2)
    assert (
        f.skills.request_id == req and ex.controller is controller and ex.local_planner is planner
    )
    path = planner.get_local_plan().path
    assert np.array_equal(path, f.skills._active_route.path[-len(path) :])
    assert np.max(np.asarray(path)[:, 1]) > 0.1
    assert abs(ex._last_cmd.steer) > 1e-6
