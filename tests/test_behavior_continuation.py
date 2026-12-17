"""Same-plan continuation, moving checkpoints and observable reactive traffic."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("continuation_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.load_plugin()
    settings = ExecutionSettings.model_dump()
    yield importlib.import_module(plugin.__name__ + ".scenarios.behavior_counterfactuals")
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


def test_transition_matrix_contains_factorial_controls_and_moving_cases(api):
    cases = api.transition_cases()
    assert len(cases) == len({c.name for c in cases}) == 20
    controls = [c for c in cases if not c.moving_checkpoint]
    assert {(c.continuous_bypass, c.reactive_bus) for c in controls} == {
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    }
    assert all(c.settle_seconds == 5 for c in cases)


def test_moving_prefix_has_actual_velocity_and_live_follow_task(api):
    f = api.CounterfactualFixture(api.transition_cases()[-1])
    try:
        checkpoint = f.prepare_checkpoint()
        assert checkpoint["ego"]["velocity"] > 0.1
        assert checkpoint["task"]["pending"]["action"]["name"] == "follow"
        original_plan = f.ex.local_planner
        f.intervene("wait_for_bus")
        assert f.ex.local_planner is original_plan
        for _ in range(80):
            f.tick()
            if f.task.pending and f.task.pending.action.name == "wait":
                break
        assert f.task.stopped(f.ex)
        assert f.task.pending.action.name == "wait"
        assert any(h["state"] == "SKILL_CANCELLED" for h in f.task.history)
    finally:
        f.ex.stop()


def test_reactive_bus_brakes_for_current_ego_without_reading_intent(api):
    case = replace(api.transition_cases()[0], reactive_bus=True)
    f = api.CounterfactualFixture(case)
    try:
        f.bus.velocity = 3
        f.bus_last_time = case.bus_departure
        ego = f.ex.world.get_ego_state()
        ego.x, ego.y = 40, 0
        old_x = f.bus.x
        f.actors_at(case.bus_departure + 0.05)
        assert 0 < f.bus.velocity < 3
        assert old_x < f.bus.x < old_x + 0.15
        assert f.bus_braking_events == 1
        previous = (f.bus.x, f.bus.velocity)
        f.task.policy.intent = "request_bypass"
        f.actors_at(case.bus_departure + 0.05)
        assert (f.bus.x, f.bus.velocity) == previous
    finally:
        f.ex.stop()


def test_continuation_rejects_nonshared_suffix_and_internal_stop(api):
    f = api.CounterfactualFixture(api.counterfactual_cases()[0])
    try:
        with pytest.raises(ValueError, match="suffix"):
            api.PreparationSkills(
                f.skills.routes,
                f.area,
                f.context,
                bypass_continuation_s=60,
            )
    finally:
        f.ex.stop()
    f = api.CounterfactualFixture(replace(api.counterfactual_cases()[0], continuous_bypass=True))
    try:
        route = f.skills.routes[api.BehaviorAction.BYPASS]
        index = min(range(len(route.path)), key=lambda i: abs(route.path[i][0] - 70))
        route.velocity[index] = 0
        with pytest.raises(ValueError, match="internal stop"):
            api.PreparationSkills(
                f.skills.routes,
                f.area,
                f.context,
                bypass_continuation_s=f.skills.bypass_continuation_s,
            )
    finally:
        f.ex.stop()


@pytest.mark.parametrize("guard", ["stale", "yield", "hold", "pose", "ownership"])
def test_continuation_keeps_guards_even_after_reaching_shared_suffix(api, guard):
    f = api.CounterfactualFixture(replace(api.counterfactual_cases()[0], continuous_bypass=True))
    try:
        # Check the reached-suffix contract independently of route following;
        # the native dynamic traversal is exercised in the next test.
        pose = replace(f.ex.ego_state, x=72.0, y=0.0, theta=0.0, velocity=2.0)
        physical = replace(pose)
        world = SimpleNamespace(get_ego_state=lambda: physical)
        ex = SimpleNamespace(
            world=world,
            pm=SimpleNamespace(ego_vehicle=pose),
            global_planner=object(),
            local_planner=object(),
            controller=object(),
            motion_holds={},
        )
        skills = f.skills
        skills.active = api.BehaviorAction.BYPASS
        skills.request_id = "active"
        skills._world, skills._global = world, ex.global_planner
        skills.planner, skills.controller = ex.local_planner, ex.controller
        context = replace(f.context(f.ex), stamp=1.0, observed_at=1.0)
        if guard == "stale":
            context = replace(context, observed_at=0.0)
        elif guard == "yield":
            context = replace(context, yield_required=True)
        elif guard == "hold":
            ex.motion_holds = {"external": "stop"}
        elif guard == "pose":
            physical.y = 1.0
        else:
            ex.controller = object()
        skills.context_source = lambda _: context
        request = SimpleNamespace(request_id="active")
        if guard == "ownership":
            with pytest.raises(ValueError, match="ownership"):
                skills.continue_follow(ex, request)
        else:
            assert not skills.continue_follow(ex, request)
        assert skills.active == api.BehaviorAction.BYPASS
    finally:
        f.ex.stop()


def test_same_plan_continuation_preserves_request_stack_and_motion(api):
    case = api.CounterfactualCase(
        "continuous", 24, 200, 0, continuous_bypass=True, reactive_bus=True
    )
    f = api.CounterfactualFixture(case)
    try:
        f.prepare_checkpoint()
        f.intervene("request_bypass")
        owned = None
        for _ in range(1000):
            f.tick()
            if f.skills.active == api.BehaviorAction.BYPASS and owned is None:
                owned = (
                    f.ex.local_planner,
                    f.ex.controller,
                    f.ex.global_planner,
                    f.task.pending.request_id,
                    f.task.pending.deadline,
                )
            if any(h.get("same_stack") for h in f.task.history):
                break
        assert owned is not None
        assert f.task.reason == "route_clear"
        assert f.task.pending.action.name == "follow"
        assert f.skills.active == api.BehaviorAction.FOLLOW
        assert f.ex.ego_state.velocity > 0.5
        assert (
            f.ex.local_planner,
            f.ex.controller,
            f.ex.global_planner,
            f.task.pending.request_id,
            f.task.pending.deadline,
        ) == owned
        assert not any(r["collision"] for r in f.records)
    finally:
        f.ex.stop()
