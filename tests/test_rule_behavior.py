"""Rule selection, acknowledged transitions and native AVLite execution."""

import importlib
import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from avlite.c10_perception.c11_perception_model import EgoState
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture(scope="module")
def api():
    tools = Path(__file__).parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("rule_test_bootstrap", tools / "_bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    plugin = bootstrap.load_plugin()
    return SimpleNamespace(
        plugin=plugin,
        policy=importlib.import_module(plugin.__name__ + ".planning.behavior_policy"),
        task=importlib.import_module(plugin.__name__ + ".execution.behavior_task"),
        skill=importlib.import_module(plugin.__name__ + ".execution.adaptive_mission"),
        scene=importlib.import_module(plugin.__name__ + ".scenarios.rule_behavior"),
    )


@pytest.fixture(autouse=True)
def settings(api):
    old = ExecutionSettings.model_dump()
    plugin = api.plugin.PluginSettings.model_dump()
    yield
    for name, value in old.items():
        setattr(ExecutionSettings, name, value)
    for name, value in plugin.items():
        setattr(api.plugin.PluginSettings, name, value)


@pytest.mark.parametrize(
    "changes,committed,expected",
    [
        ({}, None, "follow"),
        ({"blocked": True}, None, "bypass"),
        ({"parking_requested": True, "blocked": True}, None, "park"),
        ({"parking_requested": True}, "bypass", "bypass"),
        ({"yield_required": True}, "bypass", "yield"),
        ({"healthy": False, "yield_required": True}, "bypass", "wait"),
        ({"observed_at": -1}, None, "wait"),
        ({"observed_at": 1}, None, "wait"),
    ],
)
def test_priority(api, changes, committed, expected):
    p = api.policy
    context = replace(p.BehaviorContext(0, 0, True), **changes)
    assessment = {a: p.ActionAssessment(True, True, "clear") for a in p.BehaviorAction}
    decision, trace = p.RuleBehaviorPolicy().choose(
        context, assessment, p.BehaviorAction(committed) if committed else None
    )
    assert decision.action.value == expected
    assert trace


@pytest.mark.parametrize("ready,feasible", [(False, True), (True, False), (False, False)])
def test_failed_proposal_waits_with_reason(api, ready, feasible):
    p = api.policy
    decision, _ = p.RuleBehaviorPolicy().choose(
        p.BehaviorContext(0, 0, True, blocked=True),
        {p.BehaviorAction.BYPASS: p.ActionAssessment(ready, feasible, "opposing_traffic")},
    )
    assert decision.action == p.BehaviorAction.WAIT and decision.reason == "opposing_traffic"


@pytest.fixture
def lifecycle(api):
    p = api.policy

    class Skills(api.task.BehaviorSkills):
        def __init__(self):
            self.view = p.BehaviorContext(0, 0, True)
            self.calls, self.result = [], None

        def context(self, ex):
            return self.view

        def assess(self, ex, action, context):
            return p.ActionAssessment(True, True, "clear")

        def start(self, ex, request):
            self.calls.append(("start", request.action.name))

        def poll(self, ex, request):
            return self.result

        def cancel(self, ex, request):
            assert api.task.RuleBehaviorTask.stopped(ex)
            self.calls.append(("cancel", request.action.name))

    ego = EgoState()
    world_ego = EgoState()
    ex = SimpleNamespace(
        pm=SimpleNamespace(ego_vehicle=ego, map=None),
        world=SimpleNamespace(get_ego_state=lambda: world_ego),
        elapsed_sim_time=0,
        motion_holds={},
    )
    ex.hold_motion = lambda owner, reason: ex.motion_holds.update({owner: reason})
    ex.release_motion = lambda owner: ex.motion_holds.pop(owner, None)
    skills = Skills()
    task = api.task.RuleBehaviorTask(skills, action_timeout=2)
    task.before_step(ex)
    return ex, task, skills, world_ego


def cycle(ex, task):
    task.before_step(ex)
    task.before_replan(ex)
    task.execute(ex)


def test_start_runs_only_at_task_boundary(lifecycle):
    ex, task, skills, _ = lifecycle
    task.before_replan(ex)
    assert task.state == "STARTING" and not skills.calls and ex.motion_holds
    task.execute(ex)
    assert skills.calls == [("start", "follow")] and not ex.motion_holds


def test_cancel_waits_for_world_and_perception(lifecycle):
    ex, task, skills, world = lifecycle
    cycle(ex, task)
    ex.pm.ego_vehicle.velocity = world.velocity = 1
    task.cancel(ex)
    task.before_step(ex)
    assert ex.motion_holds and skills.calls == [("start", "follow")]
    ex.pm.ego_vehicle.velocity = 0
    task.before_step(ex)
    assert task.state != "CANCELLED"
    world.velocity = 0
    task.before_step(ex)
    assert task.state == "CANCELLED" and skills.calls[-1] == ("cancel", "follow")
    cycle(ex, task)
    assert len(skills.calls) == 2 and ex.motion_holds


def test_yield_interrupts_then_resumes_commitment(lifecycle, api):
    ex, task, skills, world = lifecycle
    skills.view = replace(skills.view, blocked=True)
    cycle(ex, task)
    ex.pm.ego_vehicle.velocity = world.velocity = 1
    skills.view = replace(skills.view, yield_required=True)
    cycle(ex, task)
    assert task.state == "CANCELLING" and ex.motion_holds
    assert skills.calls == [("start", "bypass")]
    ex.pm.ego_vehicle.velocity = world.velocity = 0
    cycle(ex, task)
    assert skills.calls[-2:] == [("cancel", "bypass"), ("start", "yield")]
    skills.view = replace(skills.view, blocked=False, yield_required=False)
    cycle(ex, task)
    assert skills.calls[-2:] == [("cancel", "yield"), ("start", "bypass")]
    assert task.committed == api.policy.BehaviorAction.BYPASS


@pytest.mark.parametrize("problem", ["stale_result", "failed", "timeout", "map", "clock"])
def test_failure_latches_stop(lifecycle, api, problem):
    ex, task, skills, _ = lifecycle
    cycle(ex, task)
    if problem == "stale_result":
        skills.result = api.skill.SkillReport("old-request", "success")
    elif problem == "failed":
        skills.result = api.skill.SkillReport(task.pending.request_id, "failure")
    elif problem == "timeout":
        ex.elapsed_sim_time = 3
        skills.view = replace(skills.view, stamp=3, observed_at=3)
    elif problem == "map":
        ex.pm.map = object()
    else:
        ex.elapsed_sim_time = -1
    cycle(ex, task)
    assert task.state == "BLOCKED" and ex.motion_holds
    assert skills.calls == [("start", "follow")]


def test_disabled_tasks_cancel_without_rearming(lifecycle):
    ex, task, skills, _ = lifecycle
    cycle(ex, task)
    task.before_step(ex, tasks_enabled=False)
    assert task.state == "CANCELLED" and ex.motion_holds
    cycle(ex, task)
    assert skills.calls == [("start", "follow"), ("cancel", "follow")]


def test_stale_observations_hold_even_without_replanning(lifecycle):
    ex, task, skills, _ = lifecycle
    cycle(ex, task)
    ex.elapsed_sim_time = 0.5
    task.before_step(ex)
    assert ex.motion_holds


def test_follow_can_transition_to_parking(lifecycle, api):
    ex, task, skills, _ = lifecycle
    cycle(ex, task)
    skills.result = api.skill.SkillReport(task.pending.request_id, "success")
    skills.view = replace(skills.view, parking_requested=True)
    cycle(ex, task)
    assert skills.calls[-2:] == [("cancel", "follow"), ("start", "park")]


@pytest.mark.parametrize("entry", ["coordinator", "dispatcher"])
@pytest.mark.parametrize("accepted", [True, False])
def test_race_feedback_only_after_path_selection(api, entry, accepted):
    spec = importlib.util.spec_from_file_location(
        "rule_feedback_demo", Path(__file__).parents[1] / "tools/coordinator_demo.py"
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    ex, _ = demo.create_stack("race")
    try:
        ex.task_runner.notify(demo.ExecutionStarted())
        if entry == "dispatcher":
            ex.local_planner = api.plugin.PlannerDispatcher(
                ex.local_planner.global_plan, ex.pm, ex.local_planner.source_setting
            )
        pipeline = ex.local_planner
        original = pipeline._path.plan_path

        def path(plan):
            result = original(plan)
            result.behavior_state = "OVERTAKE" if accepted else "FOLLOW"
            result.race_leader = 7
            return result

        pipeline._path.plan_path = path
        pipeline.replan(ex.pm)
        assert pipeline._behavioral.passing_id == (7 if accepted else None)
    finally:
        ex.stop()


def test_native_wait_bypass_yield_resume_follow(api):
    result = api.scene.RuleBehaviorFixture().run()
    assert result["passed"], {k: v for k, v in result.items() if k != "telemetry"}


def test_native_cancel_while_moving(api):
    scene = api.scene.RuleBehaviorFixture()
    try:
        for _ in range(800):
            scene.tick()
            if scene.ex.ego_state.velocity > 1:
                break
        assert scene.ex.ego_state.velocity > 1
        scene.task.cancel(scene.ex)
        for _ in range(100):
            scene.tick()
            if scene.task.state == "CANCELLED":
                break
        assert scene.task.state == "CANCELLED" and abs(scene.ex.ego_state.velocity) <= 0.02
        point = (scene.ex.ego_state.x, scene.ex.ego_state.y)
        for _ in range(20):
            scene.tick()
        assert (scene.ex.ego_state.x, scene.ex.ego_state.y) == pytest.approx(point, abs=0.01)
    finally:
        scene.ex.stop()


@pytest.mark.parametrize("yaw,steer", [(0.0, 0.6), (1.3, -0.6), (-2.0, 0.7)])
def test_braking_at_standstill_does_not_rotate(api, yaw, steer):
    from avlite.c10_perception.c11_perception_model import PerceptionModel
    from avlite.c30_control.c31_control_model import ControlCommand
    from avlite.c40_execution.c49_settings import ExecutionSettingsSchema

    ego = EgoState(x=2, y=3, theta=yaw)
    world = api.plugin.PlanningBasicSim(
        ego,
        pm=PerceptionModel(ego_vehicle=ego),
        setting=ExecutionSettingsSchema(c46_npc_control=False),
    )
    command = ControlCommand(steer=steer, acceleration=-3)
    for _ in range(200):
        world.control_ego_state(command, 0.05)
    state = world.get_ego_state()
    assert (state.x, state.y, state.theta, state.velocity) == pytest.approx((2, 3, yaw, 0))
    assert command.acceleration == -3


def test_stale_live_observation_stops_actual_vehicle(api):
    scene = api.scene.RuleBehaviorFixture()
    try:
        for _ in range(800):
            scene.tick()
            if scene.ex.ego_state.velocity > 1:
                break
        assert scene.ex.ego_state.velocity > 1
        for _ in range(100):
            scene.tick(perceive=False)
        assert abs(scene.ex.ego_state.velocity) <= 0.02
        assert scene.task.pending.action.name == "wait"
        assert scene.task.reason == "observation_unavailable"
        assert not any(r["collision"] or r["outside"] for r in scene.records)
    finally:
        scene.ex.stop()


def test_native_adapter_refuses_lost_ownership(api):
    scene = api.scene.RuleBehaviorFixture()
    try:
        scene.tick()
        scene.ex.global_planner = type(scene.ex.global_planner)(None)
        scene.tick()
        assert scene.task.state == "BLOCKED"
        assert "ownership" in scene.task.reason and scene.ex.motion_holds
    finally:
        scene.ex.stop()


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_native_parking_modes(api, tmp_path, mode):
    import sys

    tools = str(Path(__file__).parents[1] / "tools")
    sys.path.insert(0, tools)
    try:
        spec = importlib.util.spec_from_file_location(
            "rule_parking_test", Path(tools) / "check_rule_behavior.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        result = runner.run_parking(runner.prepare(tmp_path / "profiles")[mode])
        assert result["passed"], {k: v for k, v in result.items() if k != "telemetry"}
    finally:
        sys.path.remove(tools)
