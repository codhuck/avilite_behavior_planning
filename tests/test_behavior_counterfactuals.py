"""Causal observation boundary, guarded interventions and checkpoint isolation."""

import importlib
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from avlite.c40_execution.c49_settings import ExecutionSettings


@pytest.fixture
def api():
    path = Path(__file__).parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("counterfactual_bootstrap", path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    plugin = bootstrap.load_plugin()
    settings = ExecutionSettings.model_dump()
    yield importlib.import_module(plugin.__name__ + ".scenarios.behavior_counterfactuals")
    for key, value in settings.items():
        setattr(ExecutionSettings, key, value)


@pytest.mark.parametrize(
    "change",
    [
        {"speed": float("nan")},
        {"preparation_delay": -1},
        {"decision_time": 9},
        {"traffic_start": 0},
        {"horizon": 3},
    ],
)
def test_reject_bad_case(api, change):
    with pytest.raises(ValueError):
        replace(api.counterfactual_cases()[0], **change)


def test_grid_is_declared_not_selected_by_outcome(api):
    cases = api.counterfactual_cases()
    assert len(cases) == len({c.name for c in cases}) == 18
    assert cases == api.counterfactual_cases()
    assert {c.preparation_delay for c in cases} == {0, 4}


def test_future_departure_not_in_features(api):
    f = api.CounterfactualFixture(api.counterfactual_cases()[0])
    try:
        f.prepare_checkpoint()
        features = f.features()
        f.spec = replace(f.spec, bus_departure=40, horizon=80)
        assert features == f.features()
        assert not {"bus_departure", "preparation_delay", "horizon"}.intersection(features)
        assert features["active_action"] == "wait"
    finally:
        f.ex.stop()


def test_preparation_gates_only_bypass_and_cannot_start_early(api):
    f = api.CounterfactualFixture(api.counterfactual_cases()[1])
    try:
        f.prepare_checkpoint()
        assert not f.features()["bypass_ready"]
        f.intervene("request_bypass")
        start = f.ex.elapsed_sim_time
        for _ in range(4):
            row = f.tick()
            assert row["action"] == "wait"
            assert row["speed"] == 0
        context = replace(f.context(f.ex), stamp=start + 4)
        assert f.skills.assess(f.ex, api.BehaviorAction.BYPASS, context).ready
    finally:
        f.ex.stop()


def test_intervention_keeps_yield_and_feasibility_guards(api):
    model = importlib.import_module(api.__package__.rsplit(".", 1)[0] + ".planning.behavior_policy")
    policy = api.InterventionPolicy()
    policy.intent = "request_bypass"
    assessments = {a: api.ActionAssessment(True, True, "ready") for a in api.BehaviorAction}
    ctx = model.BehaviorContext(1, 1, True, blocked=True, yield_required=True)
    assert policy.choose(ctx, assessments)[0].action == api.BehaviorAction.YIELD
    ctx = replace(ctx, yield_required=False)
    assessments[api.BehaviorAction.BYPASS] = api.ActionAssessment(True, False, "conflict")
    assert policy.choose(ctx, assessments)[0].action == api.BehaviorAction.WAIT
    policy.intent = "wait_for_bus"
    assert (
        policy.choose(replace(ctx, yield_required=True), assessments)[0].action
        == api.BehaviorAction.YIELD
    )


def test_reject_second_intervention(api):
    f = api.CounterfactualFixture(api.counterfactual_cases()[0])
    try:
        f.prepare_checkpoint()
        f.intervene("wait_for_bus")
        with pytest.raises(ValueError):
            f.intervene("request_bypass")
    finally:
        f.ex.stop()


def test_wait_releases_from_observed_bus_motion(api):
    f = api.CounterfactualFixture(api.counterfactual_cases()[0])
    try:
        f.prepare_checkpoint()
        f.intervene("wait_for_bus")
        f.ex.pm.agent_vehicles = f.actors_at(f.spec.bus_departure)
        ctx = f.context(f.ex)
        assert not ctx.blocked
        assessments = {a: api.ActionAssessment(True, True, "ready") for a in api.BehaviorAction}
        assert f.task.policy.choose(ctx, assessments)[0].action == api.BehaviorAction.FOLLOW
    finally:
        f.ex.stop()


@pytest.fixture
def runner(monkeypatch):
    tools = Path(__file__).parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    spec = importlib.util.spec_from_file_location(
        "counterfactual_runner_test", tools / "check_behavior_counterfactuals.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_winner_cannot_reward_fast_collision(runner):
    fast = dict(valid=True, safe_completion=False, elapsed=2, intent="request_bypass")
    slow = dict(valid=True, safe_completion=True, elapsed=40, intent="wait_for_bus")
    assert runner.winner([fast, slow]) == "wait_for_bus"
    assert runner.winner([fast, dict(slow, safe_completion=False)]) is None
    assert runner.winner([dict(fast, safe_completion=True, elapsed=40), slow]) == "tie"


def test_checkpoint_fork_preserves_repeat_and_parent(api, runner, tmp_path):
    case = replace(api.counterfactual_cases()[0], horizon=9)
    result = runner.run_case(case, tmp_path)
    assert result["valid"], result["checks"]
    assert all(result["checks"].values())
    assert len(list(tmp_path.glob("wait_for_bus-*.json"))) == 2
    assert len(list(tmp_path.glob("request_bypass-*.json"))) == 2
    # A short horizon is a retained negative outcome, not an invalid experiment.
    assert not any(r["safe_completion"] for r in result["outcomes"])


@pytest.fixture
def exporter():
    path = Path(__file__).parents[1] / "tools/summarize_behavior_counterfactuals.py"
    spec = importlib.util.spec_from_file_location("counterfactual_export_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("finished,valid", [(0, True), (1, False)])
def test_export_refuses_missing_or_unreproducible_data(exporter, tmp_path, finished, valid):
    (tmp_path / "summary.json").write_text(
        json.dumps(dict(finished=finished, total=1, cases=[dict(valid=valid)]))
    )
    with pytest.raises(ValueError):
        exporter.summarize(tmp_path)


def test_export_keeps_hidden_variation_but_not_as_features(api, exporter, tmp_path):
    cases = []
    for departure, winner in [(8, "request_bypass"), (16, "wait_for_bus")]:
        case = replace(api.counterfactual_cases()[0], bus_departure=departure)
        outcomes = [
            dict(
                features=dict(ego=[0, 0, 0, 0], bypass_ready=True),
                intent=intent,
                completed=True,
                safe_completion=True,
                collision=False,
                outside=False,
                elapsed=30,
                timeout=False,
            )
            for intent in ("wait_for_bus", "request_bypass")
        ]
        cases.append(dict(case=asdict(case), valid=True, outcomes=outcomes, winner=winner))
    (tmp_path / "summary.json").write_text(json.dumps(dict(finished=2, total=2, cases=cases)))
    report, rows = exporter.summarize(tmp_path)
    assert len(rows) == 4  # Two interventions per case; repeated runs are not added.
    assert report["feature_states_with_conflicting_hindsight_winners"] == 1
    assert {r["split"] for r in rows} == {"pilot_only"}
    assert len({r["split_group"] for r in rows}) == 1
    assert all("bus_departure" not in r["features"] for r in rows)
