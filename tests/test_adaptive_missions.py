"""Belief updates, complete-mission decisions and executor lifecycle checks."""

import importlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from avlite.c40_execution.c43_task_strategy import TaskRunner


@pytest.fixture(scope="module")
def api():
    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("adaptive_bootstrap", tools / "_bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    plugin = bootstrap.load_plugin()
    scenario = importlib.import_module(plugin.__name__ + ".scenarios.task_recovery")
    return SimpleNamespace(p=plugin, s=scenario)


def test_learned_joint_belief_changes_other_action_predictions(api):
    truth = api.s.recovery_model()
    model = api.p.MissionModel.fit(truth.hypotheses, truth.actions, api.s.training_data(truth))
    _, posterior = model.observe(model.prior, "check_access", "closed")
    assert posterior[1] > 0.8
    before, _ = model.observe(model.prior, "park_near", "success")
    after, _ = model.observe(posterior, "park_near", "success")
    assert before > 0.6 and after < 0.2
    independent = api.s.independent_model(model)
    _, unchanged = independent.observe(independent.prior, "check_access", "closed")
    assert unchanged == (1.0,)


def test_training_prior_counts_episodes_not_report_frequency(api):
    p = api.p
    action = p.MissionAction("try", "execute", 1, ("success", "failure"), goal="g")
    model = p.MissionModel.fit(
        ("a", "b"),
        (action,),
        (
            p.TrainingEpisode("a", (("try", "success"),) * 100),
            p.TrainingEpisode("b", (("try", "failure"),)),
        ),
    )
    assert model.prior == (0.5, 0.5)
    with pytest.raises(ValueError, match="cover"):
        p.MissionModel.fit(("a", "b"), (action,), ())


def test_model_round_trip_and_schema_rejection(api, tmp_path):
    model = api.s.recovery_model()
    path = tmp_path / "model.json"
    model.save(path)
    assert api.p.MissionModel.load(path) == model
    data = json.loads(path.read_text())
    data["likelihoods"][0][0] = [1, 1]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="distribution"):
        api.p.MissionModel.load(path)


def test_impossible_evidence_does_not_reset_to_prior(api):
    model = api.s.recovery_model()
    model = replace(
        model, likelihoods=tuple(tuple((1.0, 0.0) for _ in model.hypotheses) for _ in model.actions)
    )
    with pytest.raises(ValueError, match="support"):
        model.observe(model.prior, "check_bay", "clear")


def test_whole_mission_avoids_locally_successful_dead_end(api):
    p = api.p
    actions = (
        p.MissionAction("quick_drop", "execute", 1, ("success",), goal="drop", provides=("east",)),
        p.MissionAction("long_drop", "execute", 2, ("success",), goal="drop", provides=("west",)),
        p.MissionAction("east_park", "execute", 6, ("success",), goal="park", requires=("east",)),
        p.MissionAction("west_park", "execute", 1, ("success",), goal="park", requires=("west",)),
    )
    model = p.MissionModel(("world",), (1.0,), actions, (((1.0,),),) * 4)
    planner = p.ContingentTaskPlanner(model, ("drop", "park"))
    assert planner.choose(remaining=3).action == "long_drop"
    assert planner.choose(remaining=2).action is None
    assert p.ContingentTaskPlanner(model, ("drop",)).choose(remaining=3).action == "quick_drop"


def test_diagnostics_have_decision_value_not_information_bonus(api):
    model = api.s.recovery_model()
    planner = api.p.ContingentTaskPlanner(model, ("dropoff", "park"))
    decision = planner.choose(remaining=5)
    assert model.actions[model.index(decision.action)].kind == "inspect"
    independent = api.p.ContingentTaskPlanner(api.s.independent_model(model), ("dropoff", "park"))
    assert (
        decision.completion_probability
        > independent.choose(remaining=5).completion_probability + 0.2
    )
    # A diagnostic consumes the remaining time needed for execution.
    short = planner.choose(remaining=3)
    assert model.actions[model.index(short.action)].kind == "execute"
    # When the condition is known, checks have no mission value.
    known = planner.choose((0, 0, 1, 0), remaining=5)
    assert known.action == "alternate_solver"


@pytest.mark.parametrize("remaining", [float("nan"), float("inf"), -1])
def test_invalid_deadline(api, remaining):
    with pytest.raises(ValueError):
        api.p.ContingentTaskPlanner(api.s.recovery_model(), ("park",)).choose(remaining=remaining)


def make_runtime(api, *, deadline=5):
    model = api.s.recovery_model()
    task = api.p.AdaptiveMissionTask()
    ex = SimpleNamespace(elapsed_sim_time=0.0, call_tasks=True, world=object())
    ex.holds = {}
    ex.hold_motion = lambda owner, reason: ex.holds.__setitem__(owner, reason)
    ex.release_motion = lambda owner: ex.holds.pop(owner, None)
    ex.dispatch_task = lambda t, event=None: t.execute(ex, event)
    ex.task_runner = TaskRunner([task], ex)
    skills = api.s.SimulatedMissionSkills(model, "solver_limit", "test:runtime")
    task.configure(ex, api.p.ContingentTaskPlanner(model, ("dropoff", "park")), skills, deadline)
    return ex, task, skills


def test_search_budget_failure_holds_and_dispatches_nothing(api):
    ex, task, _ = make_runtime(api)
    task.planner.max_states = 1
    ex.task_runner.step(ex)
    assert task.state == "BLOCKED" and task.pending is None
    assert task in ex.holds


def test_stale_feedback_and_timeout_do_not_teach_a_false_cause(api):
    ex, task, skills = make_runtime(api)
    ex.task_runner.step(ex)
    prior = task.belief
    skills.poll = lambda ex, request: api.p.SkillReport("old_request", "occupied")
    ex.task_runner.step(ex)
    assert task.belief == prior and task.pending is not None
    ex.elapsed_sim_time = task.pending.deadline + 0.1
    ex.task_runner.step(ex)
    assert task.state == "BLOCKED" and task.reason == "skill_timeout"
    assert task.belief == prior and task in ex.holds


@pytest.mark.parametrize("fault", ["world", "clock", "disabled"])
def test_execution_boundary_faults_cancel_and_hold(api, fault):
    ex, task, skills = make_runtime(api)
    ex.task_runner.step(ex)
    cancelled = []
    skills.cancel = lambda ex, request: cancelled.append(request.request_id)
    if fault == "world":
        ex.world = object()
    if fault == "clock":
        ex.elapsed_sim_time = -1
    task.before_step(ex, tasks_enabled=fault != "disabled")
    assert task.state == "BLOCKED" and task.pending is None
    assert len(cancelled) == 1 and task in ex.holds


def test_cancellation_failure_retains_ownership_until_retry(api):
    ex, task, skills = make_runtime(api)
    ex.task_runner.step(ex)
    original = skills.cancel

    def broken(ex, request):
        raise RuntimeError("still running")

    skills.cancel = broken
    task.cancel(ex)
    assert task.state == "BLOCKED" and task.pending is not None and task in ex.holds
    with pytest.raises(RuntimeError, match="Cancel"):
        task.reset()
    skills.cancel = original
    task.cancel(ex)
    task.reset()
    assert task.state == "IDLE" and not ex.holds


def test_result_requires_requested_vocabulary(api):
    ex, task, skills = make_runtime(api)
    ex.task_runner.step(ex)
    skills.poll = lambda ex, request: api.p.SkillReport(request.request_id, "hidden_cause_label")
    ex.task_runner.step(ex)
    assert task.state == "BLOCKED" and not task.completed


def test_nonfinite_clock_blocks_with_serializable_trace(api):
    ex, task, _ = make_runtime(api)
    ex.task_runner.step(ex)
    ex.elapsed_sim_time = float("nan")
    task.before_step(ex)
    assert task.state == "BLOCKED" and task.reason == "invalid_simulation_clock"
    json.dumps(task.history, allow_nan=False)


def test_parking_inspection_keeps_unknown_distinct_from_free(api, monkeypatch):
    p = api.p
    skills = p.ParkingMissionSkills()
    monkeypatch.setattr(p.PluginSettings, "parking_active_observation", False)
    monkeypatch.setattr(p.PluginSettings, "parking_lidar_occupancy", False)
    monkeypatch.setattr(
        skills.parking,
        "parking_spaces",
        lambda: {"spaces": {"bay": {"types": ["perpendicular_forward"]}}},
    )
    monkeypatch.setattr(skills.parking, "space_statuses", lambda ex, mode: {})
    started = []
    monkeypatch.setattr(skills.parking, "start_parking", lambda *a, **kw: started.append(True))
    ex, _, _ = make_runtime(api)
    pose = SimpleNamespace(x=0, y=0, theta=0, velocity=0)
    ex.pm = SimpleNamespace(ego_vehicle=pose)
    ex.world = SimpleNamespace(get_ego_state=lambda: pose)
    inspection = p.MissionAction(
        "inspect",
        "inspect",
        1,
        ("free", "occupied", "unknown"),
        target="bay",
        strategy="perpendicular_forward",
    )
    request = p.SkillRequest("inspection", inspection, 0, 1)
    skills.start(ex, request)
    assert skills.poll(ex, request) is None and skills in ex.holds
    ex.elapsed_sim_time = 1
    assert skills.poll(ex, request).outcome == "unknown"
    skills.cancel(ex, request)
    parking = p.MissionAction(
        "park",
        "execute",
        100,
        ("success", "failure"),
        goal="parked",
        target="bay",
        strategy="perpendicular_forward",
    )
    request = p.SkillRequest("parking", parking, 1, 101)
    skills.start(ex, request)
    assert skills.poll(ex, request).outcome == "failure"
    assert not started and skills in ex.holds
    skills.cancel(ex, request)


def test_held_out_recovery_experiment_and_reproducibility(api):
    _, result = api.s.campaign(range(4), training_count=80)
    rates = result["summary"]
    assert rates["learned"]["completed"] > rates["independent"]["completed"]
    assert all(r["state"] in {"COMPLETE", "BLOCKED"} for r in result["runs"])
    _, repeated = api.s.campaign(range(4), training_count=80)
    assert result == repeated


def test_independent_control_preserves_marginals_and_removes_check_value(api):
    truth = api.s.recovery_model()
    control = api.s.decorrelated_truth(truth)
    assert control.hypotheses == truth.hypotheses
    for action in truth.actions:
        for outcome in action.outcomes:
            before, _ = truth.observe(truth.prior, action.name, outcome)
            after, posterior = control.observe(control.prior, action.name, outcome)
            assert before == pytest.approx(after)
            assert posterior == pytest.approx(control.prior)
    decision = api.p.ContingentTaskPlanner(control, ("dropoff", "park")).choose(remaining=5)
    assert control.actions[control.index(decision.action)].kind == "execute"
    _, report = api.s.campaign(range(2), training_count=30, correlated=False)
    assert report["training_episodes"] == 120
    assert all(row["runs"] == 8 for row in report["summary"].values())


@pytest.mark.parametrize("mode,occupied_first", [(0, False), (1, False), (2, False), (0, True)])
def test_physical_parking_skill_through_avlite(api, tmp_path, mode, occupied_first):
    """Real approach, body checks and directional parking in the AVLite stack."""
    tools = Path(__file__).resolve().parents[1] / "tools"
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(
            "adaptive_parking_check", tools / "check_adaptive_parking.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
    finally:
        sys.path.remove(str(tools))
    profiles = runner.prepare(tmp_path / "profiles")
    report = runner.run_case(profiles[mode], occupied_first=occupied_first)
    assert report["passed"], (report["reason"], report["history"])
    assert report["collisions"] == report["boundary_violations"] == 0
