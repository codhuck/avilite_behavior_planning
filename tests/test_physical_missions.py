"""Matched BasicSim rollouts, learned recovery and explicit mission contracts."""

import copy
import importlib
import importlib.util
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def api():
    path = Path(__file__).resolve().parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("physical_bootstrap", path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    p = bootstrap.load_plugin()
    modules = {
        key: importlib.import_module(p.__name__ + "." + name)
        for key, name in {
            "physics": "scenarios.mission_physics",
            "experiment": "scenarios.mission_experiment",
            "extensions": "scenarios.mission_extensions",
            "evidence": "missions.evidence",
            "grounding": "missions.grounding",
            "policy": "missions.policy",
        }.items()
    }
    return SimpleNamespace(p=p, **modules)


@pytest.fixture(scope="module")
def training(api):
    # Real branch collection, not canned model labels or ignored local logs.
    batches = [
        api.experiment.collect_checkpoint(api.physics.ShuttleEpisode(layout, seed, schedule))
        for layout in api.experiment.TRAIN_LAYOUTS
        for seed, schedule in enumerate(((("A", -1),), (("A", -1), ("G", -1), ("N", -1))))
    ]
    return batches, api.p.CompletionModel.fit(batches)


def test_training_uses_matched_physics_and_no_cause_labels(api, training, tmp_path):
    batches, model = training
    for batch in batches:
        assert {r["checkpoint"] for r in batch["branches"].values()} == {batch["checkpoint"]}
        assert not any(
            r["collisions"] or r["boundary_violations"] for r in batch["branches"].values()
        )
        assert set(batch["branches"]) == set(api.evidence.PLAN_KEYS)
    assert "blocked_until" not in json.dumps(batches)
    assert "cause" not in json.dumps(batches)
    assert set(model.metadata["training_maps"]).isdisjoint(
        m.name for m in api.experiment.TEST_LAYOUTS
    )
    before = model.predict("B:N:early", {}, "joint_raw")
    after = model.predict("B:N:early", {"gate:early": False}, "joint_raw")
    assert after < before - 0.3
    assert model.predict("B:N:early", {}, "independent") == model.predict(
        "B:N:early", {"gate:early": False}, "independent"
    )
    assert model.metadata["regularization"]["method"] == "leave_one_training_map_out_brier"
    path = tmp_path / "completion.json"
    model.save(path)
    restored = api.p.CompletionModel.load(path)
    assert restored.predict("C:F:early", {"gate:early": False}) == model.predict(
        "C:F:early", {"gate:early": False}
    )
    assert restored.joint_weight == model.joint_weight
    with pytest.raises(ValueError, match="evidence"):
        model.predict("B:N:early", {"hidden_cause": True})


@pytest.mark.parametrize("fault", ["duplicate", "identity", "missing", "collision", "label"])
def test_bad_counterfactual_batches_are_rejected(api, training, fault):
    batches = copy.deepcopy(training[0])
    if fault == "duplicate":
        batches.append(batches[0])
    elif fault == "identity":
        batches[0]["branches"]["B:N:early"]["checkpoint"] = "different physical prefix"
    elif fault == "missing":
        del batches[0]["branches"]["B:N:early"]
    elif fault == "collision":
        batches[0]["branches"]["B:N:early"]["collisions"] = 1
    else:
        batches[0]["outcomes"]["B:N:early"] = "yes"
    with pytest.raises(ValueError):
        api.p.CompletionModel.fit(batches)


def test_independence_intervention_preserves_each_resource_marginal(api):
    layout = api.experiment.TEST_LAYOUTS[0]
    a = api.experiment.episodes(layout, 16, regime="correlated", namespace="test")
    b = api.experiment.episodes(layout, 16, regime="independent", namespace="test")
    for resource in layout.sites:
        assert Counter(dict(e.blocked_until).get(resource) for e in a) == Counter(
            dict(e.blocked_until).get(resource) for e in b
        )
    assert [e.blocked_until for e in a] != [e.blocked_until for e in b]


def test_native_task_replans_after_observed_failure_on_new_layout(api, training):
    model = training[1]
    episode = api.physics.ShuttleEpisode(
        api.experiment.TEST_LAYOUTS[0], 90, (("A", -1), ("G", -1), ("N", -1))
    )
    report = api.experiment.run_policy(episode, model, method="fixed", budget=130)
    assert report["success"], report["reason"]
    assert len(report["decisions"]) >= 2
    assert report["decisions"][0]["result"]["reason"] == "unavailable"
    assert report["decisions"][-1]["result"]["park"] == "F"
    assert report["collisions"] == report["boundary_violations"] == 0
    assert abs(report["telemetry"][-1]["speed"]) <= 0.02
    with pytest.raises(ValueError, match="training"):
        api.experiment.run_policy(replace(episode, layout=api.experiment.TRAIN_LAYOUTS[0]), model)


def test_wait_rechecks_temporary_closure_and_replays_same_checkpoint(api):
    episode = api.physics.ShuttleEpisode(api.experiment.TEST_LAYOUTS[1], 22, (("A", -1), ("G", 25)))
    with api.physics.ShuttleSimulation(episode) as sim:
        first = sim.checkpoint()
        failed = sim.continue_mission("B", "N", deadline=sim.checkpoint_time + 130)
        assert not failed["success"] and failed["reason"] == "unavailable"
    with api.physics.ShuttleSimulation(episode) as sim:
        assert sim.checkpoint() == first
        result = sim.continue_mission("B", "N", wait=20, deadline=sim.checkpoint_time + 130)
        assert result["success"], result["reason"]
        assert result["collisions"] == result["boundary_violations"] == 0


def runtime(api, training):
    ex = SimpleNamespace(elapsed_sim_time=10.0, call_tasks=True, holds={})
    ex.world = SimpleNamespace(get_ego_state=lambda: SimpleNamespace(velocity=0.0))
    ex.hold_motion = lambda owner, reason: ex.holds.__setitem__(owner, reason)
    ex.release_motion = lambda owner: ex.holds.pop(owner, None)

    class Port(api.p.MissionExecutionPort):
        starts = 0
        cancelled = False
        report = None

        @property
        def layout(self):
            return api.experiment.TEST_LAYOUTS[0]

        def state(self):
            return api.p.MissionState((0, 0), ex.elapsed_sim_time, 10)

        def start(self, candidate, deadline, request_id):
            self.starts += 1
            self.request_id = request_id

        def poll(self):
            return self.report

        def cancel(self):
            self.cancelled = True

    port = Port()
    task = api.p.RecoveryMissionTask()
    task.configure(ex, training[1], port, api.p.MissionContract(("B", "C"), ("N", "F"), 140))
    return ex, task, port


def test_search_exhaustion_does_not_dispatch_partial_plan(api, training):
    ex, task, port = runtime(api, training)
    task.planner.max_nodes = 1
    task.execute(ex)
    assert task.state == "BLOCKED" and port.starts == 0
    assert task in ex.holds


def test_known_closed_access_is_not_retried_under_another_parking_name(api, training):
    ex, task, port = runtime(api, training)
    for method in ("fixed", "independent", "topology", "joint_raw", "joint"):
        planner = api.p.RecoveryPlanner(training[1], method)
        decision = planner.choose(port.layout, port.state(), task.contract, {"gate:early": False})
        assert decision.candidate is not None
        assert not (decision.candidate.drop == "B" and decision.candidate.key.endswith(":early"))


@pytest.mark.parametrize("fault", ["disabled", "clock", "nonfinite", "world", "deadline"])
def test_executor_faults_cancel_and_hold(api, training, fault):
    ex, task, port = runtime(api, training)
    task.execute(ex)
    assert task.state == "RUNNING"
    if fault == "disabled":
        ex.call_tasks = False
    elif fault == "clock":
        ex.elapsed_sim_time = 0
    elif fault == "nonfinite":
        ex.elapsed_sim_time = float("nan")
    elif fault == "world":
        ex.world = object()
    else:
        ex.elapsed_sim_time = 141
    task.execute(ex)
    assert task.state == "BLOCKED" and port.cancelled
    assert task in ex.holds and task.pending is None


def test_stale_results_do_not_complete_or_update_belief(api, training):
    ex, task, port = runtime(api, training)
    task.execute(ex)
    port.report = {"request_id": "old-request", "success": True}
    task.execute(ex)
    assert task.state == "RUNNING" and task.history == {} and port.starts == 1
    task.cancel()
    assert port.cancelled and task in ex.holds
    ex.world.get_ego_state = lambda: SimpleNamespace(velocity=1)
    with pytest.raises(ValueError, match="standstill"):
        task.reset()
    ex.world.get_ego_state = lambda: SimpleNamespace(velocity=0)
    task.reset()
    assert task.state == "IDLE" and task not in ex.holds


def test_failed_cancellation_retains_ownership(api, training):
    ex, task, port = runtime(api, training)
    task.execute(ex)

    def fail():
        raise RuntimeError("port disconnected")

    port.cancel = fail
    task.cancel()
    assert task.state == "BLOCKED" and task.pending is not None and task in ex.holds
    with pytest.raises(ValueError, match="Cancel"):
        task.reset()


def proposal(api, training):
    layout = api.experiment.TEST_LAYOUTS[0]
    state = api.p.MissionState((0, 0), 10, 10)
    contract = api.p.MissionContract(("B",), ("N",), 110)
    history = {"gate:early": False}
    broker = api.p.ContractBroker(api.p.RecoveryPlanner(training[1]))
    offers = broker.propose(layout, state, contract, history, reply_budget=35)
    assert offers
    assert broker.active_contract == contract
    assert all(p.changes != (0, 0, 0) and p.probability_after_reply >= 0.8 for p in offers)
    return broker, offers, layout, state, history, contract


def test_offer_requires_explicit_reply_and_revalidation(api, training):
    broker, offers, layout, state, history, original = proposal(api, training)
    with pytest.raises(TypeError, match="explicitly"):
        broker.respond(offers[0].id, "yes", layout, state, history)
    with pytest.raises(ValueError, match="Unknown"):
        broker.respond("stale", True, layout, state, history)
    chosen = broker.respond(offers[0].id, True, layout, replace(state, now=44), history)
    assert chosen.candidate and broker.active_contract != original
    with pytest.raises(ValueError, match="consumed"):
        broker.respond(offers[0].id, True, layout, state, history)


@pytest.mark.parametrize("reply", ["decline", "expired", "changed_evidence"])
def test_invalid_or_declined_offer_cannot_change_contract(api, training, reply):
    broker, offers, layout, state, history, original = proposal(api, training)
    if reply == "decline":
        assert broker.respond(offers[0].id, False, layout, state, history) is None
    else:
        if reply == "expired":
            state = replace(state, now=46)
        else:
            history = {key: False for key in api.evidence.EVIDENCE_KEYS}
        with pytest.raises(ValueError, match="expired|feasible"):
            broker.respond(offers[0].id, True, layout, state, history)
    assert broker.active_contract == original and not broker.pending


def test_physical_negotiation_accounts_for_reply_delay_and_decline(api, training):
    layout = api.experiment.TEST_LAYOUTS[0]
    aware = api.extensions.negotiation_case(layout, training[1], 35, aware=True)
    naive = api.extensions.negotiation_case(layout, training[1], 35, aware=False)
    declined = api.extensions.negotiation_case(layout, training[1], 2, accept=False)
    assert aware["success"], aware["reason"]
    assert not naive["success"]
    assert declined["state"] == "CANCELLED" and not declined["accepted"]
    assert not declined["decisions"]
    assert all(abs(row["speed"]) <= 0.02 for row in declined["telemetry"] if row["time"] > 10)
    for result in (aware, naive, declined):
        assert result["collisions"] == result["boundary_violations"] == 0


def test_early_credit_changes_with_terminal_goal_and_trains_risk(api, tmp_path):
    train = [
        api.extensions.credit_case(layout, park, 130)
        for layout in api.experiment.TRAIN_LAYOUTS
        for park in ("N", "F")
    ]
    model = api.p.DecisionRiskModel.fit([row for case in train for row in case["training_rows"]])
    layout = api.experiment.TEST_LAYOUTS[0]
    near = api.extensions.credit_case(layout, "N", 140)
    far = api.extensions.credit_case(layout, "F", 140)
    assert near["last_recoverable_decision"] == 0
    assert near["original"]["drop"] == "C" and not near["original"]["success"]
    assert far["original"]["success"] and far["last_recoverable_decision"] is None
    for row in near["training_rows"] + far["training_rows"]:
        assert (model.predict(row["features"]) >= 0.5) == row["loses_reachability"]
    path = tmp_path / "risk.json"
    model.save(path)
    restored = api.p.DecisionRiskModel.load(path)
    assert restored.predict(near["training_rows"][0]["features"]) == model.predict(
        near["training_rows"][0]["features"]
    )
    with pytest.raises(ValueError, match="failed"):
        api.p.find_last_recoverable(("C",), (("B",),), lambda *args: {}, original_failed=False)


@pytest.mark.parametrize(
    "schedule", [(("X", -1),), (("G", -2),), (("G", float("nan")),), (("G", 1), ("G", 2))]
)
def test_invalid_world_config_rejected_before_executor_setup(api, schedule):
    with pytest.raises(ValueError):
        api.physics.ShuttleEpisode(api.experiment.TEST_LAYOUTS[0], 1, schedule)


def test_invalid_mission_state(api):
    with pytest.raises(ValueError, match="checkpoint"):
        api.p.MissionState((0, 0), 0, 1)
    with pytest.raises(ValueError, match="finite"):
        api.p.MissionState((float("nan"), 0), 1, 0)
