"""Moving decisions and admission of optional local path refinements."""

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
    spec = importlib.util.spec_from_file_location("motion_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    name = mod.load_plugin().__name__
    settings = ExecutionSettings.model_dump()
    yield SimpleNamespace(
        **{
            k: importlib.import_module(name + "." + v)
            for k, v in dict(
                scenes="scenarios.motion_choices",
                walkers="scenarios.motion_yield",
                policy="planning.behavior_policy",
                model="planning.transition_choice",
                dp="planning.motion_diffusion",
                rules="scenarios.rule_behavior",
            ).items()
        }
    )
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_design_and_partitions(api):
    s = api.scenes
    assert sum(map(len, s.SPLIT.values())) == len(set().union(*s.SPLIT.values())) == 6
    rows = list(s.cases())
    assert len({r.name for r in rows}) == len(rows) == 112
    for seed in {r.seed for r in rows}:
        group = [r for r in rows if r.seed == seed]
        assert len({replace(r, name="fixed", preparation_delay=0, ack=0) for r in group}) == 1
        assert {(r.preparation_delay, r.ack) for r in group} == {
            (0, 0),
            (0, 1.6),
            (10, 0),
            (10, 1.6),
        }
        assert not group[0].challenge or group[0].town in s.SPLIT["test"]
    assert len({c.name for c in api.walkers.crossings()}) == 48


def observation(api, ready=1):
    return dict(
        dict.fromkeys(api.model.MOTION + api.model.HANDOVER, 1.0),
        ready=ready,
        remaining=40.0,
        age=0.05,
        queue=0 if ready else 10,
    )


def record(api, ready):
    obs = observation(api, ready)
    return dict(
        valid=True,
        outcomes=[
            dict(
                intent=intent,
                features=obs.copy(),
                on_time=bool(ready) == bool(i),
                collision=False,
                outside=False,
                elapsed=21.0,
            )
            for i, intent in enumerate(api.scenes.INTENTS)
        ],
    )


def test_matched_handover_and_request_latch(api):
    rows = [record(api, i) for i in range(2)]
    model = api.model.fit(rows, "motion", "paired", 0.5)
    for i, intent in enumerate(api.scenes.INTENTS):
        tree = api.model.TransitionTree(model)
        assert tree.request(observation(api, i)) == intent
        with pytest.raises(RuntimeError):
            tree.request(observation(api, 1 - i))
    rows[0]["outcomes"][1]["features"]["age"] += 0.1
    with pytest.raises(ValueError):
        api.model.fit(rows, "motion", "paired", 0.5)


def test_future_and_handover_fields_excluded_from_scene(api):
    obs = observation(api)
    changed = dict(obs, ack=1.6, bus_departure=54, challenge=True)
    vector = api.model.vector
    assert vector(obs, "motion", "scene") == vector(changed, "motion", "scene")
    assert vector(obs, "motion", "paired") != vector(changed, "motion", "paired")
    assert vector(obs, "motion", "paired") == vector(
        dict(obs, bus_departure=20), "motion", "paired"
    )
    for bad in (dict(ack=-1.0), dict(ready=2.0), dict(remaining=0.0), dict(traffic_gap=np.nan)):
        with pytest.raises(ValueError):
            vector(dict(obs, **bad), "motion", "paired")


def test_crossing_priorities(api):
    tree = api.model.TransitionTree(None)
    tree.intent = "early"
    a = api.policy.BehaviorAction
    checks = {k: api.policy.ActionAssessment(True, True, "clear") for k in a}
    ctx = api.walkers.CrossingContext(2.0, 2.0, True, approaching=True)
    assert tree.choose(ctx, checks)[0].reason == "anticipatory_yield"
    assert tree.choose(replace(ctx, observed_at=0.0), checks)[0].action == a.WAIT
    assert tree.choose(replace(ctx, blocked=True), checks)[0].action == a.BYPASS
    assert tree.choose(ctx, checks, a.FOLLOW)[0].action == a.FOLLOW
    tree.intent = "wait"
    assert tree.choose(replace(ctx, yield_required=True, blocked=True), checks)[0].action == a.YIELD
    assert tree.choose(replace(ctx, blocked=True), checks)[0].action == a.WAIT


def test_moving_fork_and_context(api):
    s = next(api.walkers.crossings())
    f = api.walkers.CrossingFixture(s, dict(town=s.town, xy=[[0, 0], [80, 0]]))
    try:
        f.prepare_checkpoint()
        assert f.features()["speed"] > 1
        ctx = f.context(f.ex)
        assert ctx.approaching and not ctx.blocked and not ctx.yield_required
        f.intervene("early")
        f.tick(replan_dt=0.2)
        assert f.task.state == "CANCELLING"
        with pytest.raises(ValueError):
            f.intervene("reactive")
    finally:
        f.ex.stop()


def trajectory(api):
    x = np.linspace(0, 30, 121)
    route = api.rules.route_plan(np.c_[x, 0 * x], 3)
    sample = np.c_[np.linspace(0.2, 16, 80), np.full(80, 0.5)]
    return route, sample


def test_bounded_residual_and_rejections(api):
    route, xy = trajectory(api)
    path, peak = api.dp.blend(route, (0, 0, 0), xy)
    assert 0 < peak <= 0.35000001
    np.testing.assert_allclose(path[[0, -1]], np.array(route.path)[[0, -1]], atol=1e-9)
    for bad in (xy[:40], xy[::-1], xy * 0.01, xy + [0, 5], np.full_like(xy, np.nan)):
        with pytest.raises(ValueError):
            api.dp.blend(route, (0, 0, 0), bad)


@pytest.mark.parametrize("event", ["expired", "interrupted", "sample_error"])
def test_late_or_invalid_proposals_never_install(api, event):
    a = api.policy.BehaviorAction
    route, xy = trajectory(api)
    ego = SimpleNamespace(x=0.0, y=0.0, theta=0.0)
    fake = SimpleNamespace(
        task=SimpleNamespace(stopped=lambda _: True),
        skills=SimpleNamespace(active=None, routes={a.FOLLOW: route}),
        ex=SimpleNamespace(pm=SimpleNamespace(ego_vehicle=ego)),
    )

    def sample(*_):
        if event == "sample_error":
            raise TimeoutError
        return xy

    events = []
    policy = api.dp.DiffusionBranch(
        api.model.TransitionTree(None), fake, sample, 0.4, events, api.rules.route_plan
    )
    checks = {k: api.policy.ActionAssessment(True, True, "clear") for k in a}
    decision = policy.choose(api.policy.BehaviorContext(1.0, 1.0, True), checks)[0]
    if event == "sample_error":
        assert decision.action == a.FOLLOW
    else:
        assert decision.action == a.WAIT
        second = policy.choose(
            api.policy.BehaviorContext(1.65, 1.65, True, yield_required=event == "interrupted"),
            checks,
        )[0]
        assert second.action == (a.YIELD if event == "interrupted" else a.FOLLOW)
    assert events[0].get("reason", events[0]["status"]) == event
    assert policy.installed is None and policy.done and fake.skills.routes[a.FOLLOW] is route


def test_refresh_uses_observed_age_and_keeps_expiry(api):
    module = importlib.import_module(api.scenes.__package__ + ".behavior_transfer")
    interval = module.TransferFixture.replan_interval
    assert interval(0.05000000001) == 0.2
    assert interval(0.25) == 0.05
    assert interval(float("nan")) == 0.05
    assert not api.policy.BehaviorContext(1.0, 0.69, True).fresh()


@pytest.mark.parametrize("delay,observed", [(0.8, 1.0), (0.4, 0.8)])
def test_skip_known_late_refinement_without_blocking_reference(api, delay, observed):
    a = api.policy.BehaviorAction
    route, _ = trajectory(api)
    fake = SimpleNamespace(
        task=SimpleNamespace(stopped=lambda _: True),
        skills=SimpleNamespace(active=None, routes={a.FOLLOW: route}),
        ex=None,
    )
    events = []
    policy = api.dp.DiffusionBranch(
        api.model.TransitionTree(None), fake, pytest.fail, delay, events, api.rules.route_plan
    )
    checks = {k: api.policy.ActionAssessment(True, True, "clear") for k in a}
    ctx = api.policy.BehaviorContext(1.0, observed, True)
    assert policy.choose(ctx, checks)[0].action == a.FOLLOW
    assert policy.done and policy.pending is None
    assert events[0]["reason"] == "late_before_sampling"
    assert fake.skills.routes[a.FOLLOW] is route
