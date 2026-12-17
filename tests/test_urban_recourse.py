"""Urban recourse rejects stale/unsafe proposals independently of the learned actor."""

import importlib
import importlib.util
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "urban_recourse_bootstrap", ROOT / "tools/_bootstrap.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    name = loader.load_plugin().__name__
    return NS(
        plan=importlib.import_module(name + ".planning.urban_recourse"),
        task=importlib.import_module(name + ".execution.urban_recourse_task"),
        scene=importlib.import_module(name + ".scenarios.urban_recourse"),
    )


def context(api, **kwargs):
    p = api.plan
    choices = (
        p.RouteChoice("direct", 70, 25, True),
        p.RouteChoice("detour", 160, 55, False),
        p.RouteChoice("wait", 0, 2, False, wait=True),
    )
    return replace(p.UrbanSnapshot(1, "map", 10, 10, 120, 0, True, choices), **kwargs)


def model(api, kind="d3pm"):
    p = api.plan
    width = 8
    weights = dict(
        encoder_weight=np.zeros((len(p.URBAN_FEATURES), width)),
        encoder_bias=np.zeros(width),
        hidden_weight=np.zeros((3 * width + 4, width)),
        hidden_bias=np.zeros(width),
        output_weight=np.zeros((width, 1)),
        output_bias=np.zeros(1),
    )
    return p.UrbanRouteDenoiser(
        weights, dict(schema=1, features=p.URBAN_FEATURES, kind=kind, steps=12, width=width)
    )


@pytest.mark.parametrize("policy", ["rule", "classifier", "diffusion", "adaptive_diffusion"])
def test_blocked_actions_never_selected(api, policy):
    actor = (
        None if policy == "rule" else model(api, "classifier" if policy == "classifier" else "d3pm")
    )
    selection = api.plan.UrbanRecourseSelector(actor, policy=policy, budget=1).choose(context(api))
    assert selection.option in {"detour", "wait"}
    assert api.plan.validate_proposal(selection, context(api)) is None
    if "diffusion" in policy:
        assert selection.trace["denoising_steps"] > 0
        assert selection.trace["diffusion_times"][-1] == 0


@pytest.mark.parametrize(
    "change", [dict(fresh=False), dict(observation_time=9), dict(observation_time=11)]
)
def test_unknown_never_falls_back_to_driving(api, change):
    snapshot = context(api, **change)
    proposal = api.plan.UrbanRecourseSelector(model(api)).choose(snapshot)
    assert proposal.option is None and proposal.source == "hold"
    assert api.plan.fallback_choice(snapshot) is None


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(generation=2), "stale_context"),
        (dict(map_token="other"), "stale_context"),
        (dict(time=13, observation_time=13), "expired_proposal"),
        (dict(fresh=False), "unknown_observation"),
        (dict(remaining=1), "no_longer_feasible"),
    ],
)
def test_commit_rechecks_current_context(api, change, reason):
    proposal = api.plan.UrbanRecourseSelector(policy="rule").choose(context(api))
    assert proposal.option == "detour"
    assert api.plan.validate_proposal(proposal, context(api, **change)) == reason


def test_new_obstacle_invalidates_even_rule_fallback(api):
    old = context(api)
    proposal = api.plan.UrbanRecourseSelector(policy="rule").choose(old)
    current = replace(
        old,
        choices=tuple(replace(c, blocked=True) if c.name == "detour" else c for c in old.choices),
    )
    assert api.plan.validate_proposal(proposal, current) == "no_longer_feasible"


def test_timeout_and_corrupt_votes_are_explicit(api, monkeypatch):
    actor = model(api)
    selector = api.plan.UrbanRecourseSelector(actor)

    def timeout(*args, **kwargs):
        raise TimeoutError("inference_budget")

    monkeypatch.setattr(actor, "generate", timeout)
    proposal = selector.choose(context(api))
    assert proposal.source == "rule_fallback" and proposal.option == "detour"
    assert proposal.trace["fallback_reason"] == "inference_budget"
    monkeypatch.setattr(actor, "generate", lambda *a, **k: (np.array([1.0, 0.0, 0.0]), {}))
    assert selector.choose(context(api)).trace["fallback_reason"] == "invalid_votes"


def test_budget_selects_short_and_full_reverse_schedules(api):
    selector = api.plan.UrbanRecourseSelector(model(api), budget=1)
    clear = context(api)
    assert selector.choose(clear).trace["denoising_steps"] == 2
    close = replace(
        clear,
        choices=(replace(clear.choices[0], blocked=False, travel_seconds=52), *clear.choices[1:]),
    )
    assert selector.choose(close).trace["denoising_steps"] == 12


def test_expired_mission_cannot_drive(api):
    snapshot = context(api, remaining=0)
    assert api.plan.UrbanRecourseSelector(policy="rule").choose(snapshot).option is None


def test_checkpoint_vocabularies_are_not_interchangeable(api):
    from importlib import import_module

    parking = import_module(api.plan.__package__ + ".discrete_diffusion")
    actor = model(api)
    with pytest.raises(ValueError, match="schema"):
        parking.CategoricalDenoiser(actor.weights, actor.metadata)


def test_task_keeps_brake_and_rejects_old_worker_result(api):
    from avlite.c10_perception.c11_perception_model import EgoState
    from avlite.c20_planning.c21_planning_model import GlobalPlan

    route = GlobalPlan(path=[[0, 0], [10, 0]], velocity=[2, 0])
    coordinator = NS(request=lambda *a: pytest.fail("Invalid proposal installed"))
    task = api.task.UrbanRecourseTask(
        coordinator,
        {"detour": route},
        api.plan.UrbanRecourseSelector(policy="rule"),
        deadline=120,
        approach_end=(0, 0),
        map_token="map",
    )
    ego = EgoState()
    holds = []
    ex = NS(
        pm=NS(
            map=object(),
            ego_vehicle=ego,
            simulation_time=10,
            agent_vehicles=[],
            environment_observation=NS(time=10, status="ok"),
        ),
        world=NS(get_ego_state=lambda: ego),
        hold_motion=lambda *a: holds.append(a),
    )
    task.generation = 2
    task.future = Future()
    task.future.set_result(api.plan.RouteProposal(1, "map", 10, "detour", "diffusion", 0.01, {}))
    task.before_replan(ex)
    assert holds and task.selected is None
    assert task.events[-1]["rejection"] == "stale_context"
    task.close()


def test_fixture_has_same_goal_and_longitudinal_detour(api, tmp_path):
    spec, layout = api.scene.prepare_recourse(
        Path(importlib.import_module("avlite").__file__).parent / "data/Town10HD_Opt.xodr", tmp_path
    )
    from avlite.c20_planning.c21_planning_model import GlobalPlan

    routes = [GlobalPlan.from_file(path) for path in layout["routes"].values()]
    assert np.allclose(routes[0].path[-1], routes[1].path[-1])
    assert len(routes[1].path) > len(routes[0].path)
    assert spec.actors[0].speed == 0 and any(a.speed > 0 for a in spec.actors)
    scene = api.scene.UrbanRecourseScenario(
        spec, layout, api.plan.UrbanRecourseSelector(policy="rule")
    )
    assert scene.approach.velocity[-1] == 0


def test_outside_training_domain_uses_explicit_rule_fallback(api):
    proposal = api.plan.UrbanRecourseSelector(model(api)).choose(context(api, remaining=181))
    assert proposal.source == "rule_fallback"
    assert proposal.option == "detour"
    assert proposal.trace["fallback_reason"] == "outside_training_domain"


def test_both_blocked_select_bounded_wait(api):
    old = context(api)
    snapshot = replace(old, choices=tuple(replace(c, blocked=not c.wait) for c in old.choices))
    proposal = api.plan.UrbanRecourseSelector(policy="rule").choose(snapshot)
    assert proposal.option == "wait"
    assert next(c for c in snapshot.choices if c.wait).travel_seconds == 2


def task_context(api):
    from avlite.c10_perception.c11_perception_model import EgoState
    from avlite.c20_planning.c21_planning_model import GlobalPlan

    route = GlobalPlan(path=[[0, 0], [10, 0]], velocity=[2, 0])
    coordinator = NS(request=lambda *a: None, last_result={"status": "selected"})
    task = api.task.UrbanRecourseTask(
        coordinator,
        {"detour": route},
        api.plan.UrbanRecourseSelector(policy="rule"),
        deadline=120,
        approach_end=(0, 0),
        map_token="map",
    )
    ego, holds, releases = EgoState(), [], []
    ex = NS(
        pm=NS(
            map=object(),
            ego_vehicle=ego,
            simulation_time=10,
            agent_vehicles=[],
            environment_observation=NS(time=10, status="ok"),
        ),
        elapsed_sim_time=10,
        world=NS(get_ego_state=lambda: ego),
        local_planner=object(),
        hold_motion=lambda *a: holds.append(a),
        release_motion=lambda *a: releases.append(a),
    )
    return task, ex, holds, releases


def test_pending_handover_cannot_release_motion(api):
    task, ex, holds, releases = task_context(api)
    proposal = task.selector.choose(task.snapshot(ex))
    task._apply(ex, proposal)
    assert not releases and task.selected is None
    assert task.events[-1]["action"] == "handover_rejected"
    task.coordinator.request = lambda *a: setattr(ex, "local_planner", object())
    task._apply(ex, proposal)
    assert releases and task.selected == "detour"
    task.close()


@pytest.mark.parametrize("reason", ["map_changed", "deadline", "tasks_disabled", "reset"])
def test_lifecycle_interruptions_keep_motion_held(api, reason):
    task, ex, holds, releases = task_context(api)
    if reason == "map_changed":
        task.context_map = object()
        task.before_replan(ex)
    elif reason == "deadline":
        ex.pm.simulation_time = 120
        task.before_replan(ex)
    elif reason == "tasks_disabled":
        task.before_step(ex, tasks_enabled=False)
    else:
        task.prepare_reset(ex)
    assert task.phase in {"EXPIRED", "CLOSED"}
    assert task.cancelled.is_set() and holds and not releases
    holds.clear()
    task.before_step(ex)
    assert holds and not releases
    task.close()


def test_watchdog_result_is_discarded_even_if_it_finishes_before_max_age(api, monkeypatch):
    task, ex, holds, releases = task_context(api)
    task.future = Future()
    task.submitted = 0
    proposals = []
    task._apply = lambda ex, proposal: proposals.append(proposal)
    monkeypatch.setattr(api.task.time, "perf_counter", lambda: 1)
    task.before_replan(ex)
    assert len(proposals) == 1 and proposals[0].source == "rule_fallback"
    assert task.worker_expired and task.cancelled.is_set()
    late = api.plan.RouteProposal(0, "map", 10, "detour", "diffusion", 0.2, {})
    task.future.set_result(late)
    task.before_replan(ex)
    assert len(proposals) == 1 and task.future is None
    assert task.events[-1]["action"] == "discarded"
    task.close()
