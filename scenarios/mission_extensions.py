"""Physical tests for early decision credit and delayed passenger responses."""

import json
from dataclasses import asdict
from pathlib import Path

from ..execution.recovery_mission import RecoveryMissionTask
from ..missions.contracts import ContractBroker
from ..missions.credit import DecisionRiskModel, decision_features, find_last_recoverable
from ..missions.grounding import MissionContract, route_operations
from ..missions.policy import RecoveryPlanner
from .mission_experiment import TEST_LAYOUTS, TRAIN_LAYOUTS, run_policy
from .mission_physics import ShuttleEpisode, ShuttleMissionPort, ShuttleSimulation


def credit_case(layout, park="N", budget=100):
    episode = ShuttleEpisode(layout, 0, (("A", -1),))
    results, prefixes = {}, {}

    def replay(prefix, alternative, index):
        with ShuttleSimulation(episode) as sim:
            base = sim.checkpoint()
            if index == 0:
                result = sim.continue_mission(
                    alternative, park, deadline=sim.checkpoint_time + budget
                )
                checkpoint = base
            else:
                operations = route_operations(layout, None, prefix[0], park)
                cut = next(i for i, op in enumerate(operations) if op == ("service", prefix[0]))
                status = sim.run_operations(operations[: cut + 1], sim.checkpoint_time + budget)
                if status != "COMPLETE":
                    raise RuntimeError("Chosen prefix did not complete its drop-off")
                checkpoint = sim.fingerprint()
                result = sim.continue_mission(
                    prefix[0], alternative, deadline=sim.checkpoint_time + budget
                )
            expected = prefixes.setdefault(index, checkpoint)
            if checkpoint != expected:
                raise RuntimeError("Early-decision alternatives changed their shared prefix")
            result = dict(result, checkpoint=checkpoint, telemetry=sim.trace[::5] + sim.trace[-1:])
            if result["collisions"] or result["boundary_violations"]:
                raise RuntimeError("Early-credit branch failed its physical safety audit")
            results[(index, alternative)] = result
            return result

    # The failed trace chooses C, then tries the requested parking area.
    original = replay((), "C", 0)
    audit = None
    if not original["success"]:
        audit = find_last_recoverable(
            ("C", park), (("B", "C"), (park,)), replay, original_failed=True
        )
    else:
        replay((), "B", 0)
    alternatives = [results[(0, d)] for d in ("B", "C")]
    rescue_exists = any(r["success"] for r in alternatives)
    rows = []
    if rescue_exists:
        for drop, result in zip(("B", "C"), alternatives):
            # A successful subtask followed by mission failure, with a verified
            # earlier alternative that could complete the same contract.
            lost = result["drop"] == drop and not result["success"]
            rows.append(
                dict(
                    map=layout.name,
                    park=park,
                    budget=budget,
                    drop=drop,
                    features=list(decision_features(layout, drop, park, budget)),
                    loses_reachability=bool(lost),
                )
            )
    return dict(
        map=layout.name,
        park=park,
        budget=budget,
        original=original,
        last_recoverable_decision=None if audit is None else audit.last_recoverable_decision,
        alternatives=[] if audit is None else list(audit.alternatives),
        training_rows=rows,
    )


def credit_study(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train = [
        credit_case(layout, park, budget)
        for layout in TRAIN_LAYOUTS
        for park in ("N", "F")
        for budget in (100, 130)
    ]
    rows = [row for case in train for row in case["training_rows"]]
    model = DecisionRiskModel.fit(rows)
    test = [
        credit_case(layout, park, budget)
        for layout in TEST_LAYOUTS
        for park in ("N", "F")
        for budget in (110, 140)
    ]
    predictions = [
        dict(row, probability=model.predict(row["features"]))
        for case in test
        for row in case["training_rows"]
    ]
    correct = sum((r["probability"] >= 0.5) == r["loses_reachability"] for r in predictions)
    model.save(output / "risk-model.json")
    report = dict(
        training=train,
        evaluation=test,
        predictions=predictions,
        accuracy=correct / len(predictions),
        evaluated_decisions=len(predictions),
        limitations="Small designed one-way layouts; geometry alone can detect this failure.",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def negotiation_case(layout, model, delay=10.0, *, aware=True, accept=True):
    # Same physical closure for both response-time policies. The gate observation
    # is measured at the stopped checkpoint; no condition label enters planning.
    episode = ShuttleEpisode(layout, 917, (("A", -1), ("G", -1), ("N", -1)))
    with ShuttleSimulation(episode) as sim:
        sim.checkpoint()
        sim.run_operations([("inspect", ("G",))], sim.checkpoint_time + 5)
        observation = sim.task.events[-1]["result"]
        history = {"gate:early": observation == "free"}
        contract = MissionContract(("B",), ("N",), sim.checkpoint_time + 100)
        if aware:
            task = RecoveryMissionTask()
            task.configure(
                sim.ex,
                model,
                ShuttleMissionPort(sim),
                contract,
                negotiate=True,
                reply_budget=delay + 0.3,
                initial_history=history,
            )
            sim.ex.task_runner.tasks.append(task)
            reply_time = None
            offered = []
            submitted = False
            for _ in range(2500):
                sim.tick()
                if task.state == "WAITING_APPROVAL" and reply_time is None:
                    offered = [asdict(p) for p in task.offers]
                    reply_time = sim.ex.elapsed_sim_time + delay
                if (
                    task.state == "WAITING_APPROVAL"
                    and not submitted
                    and sim.ex.elapsed_sim_time >= reply_time
                ):
                    task.submit_response(task.offers[0].id, accept)
                    submitted = True
                if (
                    task.state in {"COMPLETE", "BLOCKED", "CANCELLED"}
                    and abs(sim.ex.world.get_ego_state().velocity) <= 0.02
                ):
                    break
            result = dict(
                success=task.state == "COMPLETE",
                state=task.state,
                reason=task.reason,
                offered=offered,
                accepted=accept and submitted,
                decisions=task.decisions,
                contract=asdict(task.contract),
            )
        else:
            # Ablation only: commit to a proposal calculated without reply time.
            # This intentionally does NOT bypass the production broker's checks.
            # It is a separate baseline executor modelling the omitted safeguard.
            broker = ContractBroker(RecoveryPlanner(model))
            offers = broker.propose(layout, sim.observed_state(), contract, history, reply_budget=0)
            if not offers:
                result = dict(success=False, reason="no_offer", offered=[])
            else:
                offer = offers[0]
                sim.run_operations([("wait", delay)], sim.ex.elapsed_sim_time + delay + 2)
                chosen = offer.proposed_first_action.split(":")
                execution = sim.continue_mission(
                    chosen[0], chosen[1], deadline=offer.contract.deadline
                )
                result = dict(
                    execution,
                    offered=[asdict(offer)],
                    accepted=True,
                    contract=asdict(offer.contract),
                )
        return dict(
            result,
            map=layout.name,
            delay=delay,
            aware=aware,
            collisions=sim.collisions,
            boundary_violations=sim.boundary_violations,
            telemetry=sim.trace[::5] + sim.trace[-1:],
        )


def extensions_study(output, model):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    print("Extensions: replay earlier decisions and fit the risk model", flush=True)
    credit = credit_study(output / "credit")
    print("Extensions: physical passenger-response comparisons", flush=True)
    negotiations = [
        negotiation_case(layout, model, delay, aware=aware)
        for layout in TEST_LAYOUTS
        for delay in (0, 15, 35)
        for aware in (False, True)
    ]
    declined = negotiation_case(TEST_LAYOUTS[0], model, 2, accept=False)
    print("Extensions: change the terminal parking goal in the same world", flush=True)
    goal_changes = []
    for layout in TEST_LAYOUTS:
        episode = ShuttleEpisode(layout, 55, (("A", -1), ("G", 25)))
        for park in ("N", "F"):
            trial = run_policy(
                episode,
                model,
                probe_gate=True,
                contract_factory=lambda sim, p=park: MissionContract(
                    ("B", "C"), (p,), sim.checkpoint_time + 100
                ),
            )
            goal_changes.append(trial)
    report = dict(
        credit_accuracy=credit["accuracy"],
        credit_decisions=credit["evaluated_decisions"],
        negotiations=negotiations,
        declined=declined,
        goal_changes=goal_changes,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if any(
        r["collisions"] or r["boundary_violations"]
        for r in [*negotiations, declined, *goal_changes]
    ):
        raise RuntimeError("Mission extension failed its physical safety audit")
    return report
