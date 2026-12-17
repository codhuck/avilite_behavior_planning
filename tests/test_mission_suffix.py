"""Causal recourse, latent evidence and immutable mission diffusion suffixes."""

import importlib
import importlib.util
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def api():
    path = Path(__file__).resolve().parents[1] / "tools/_bootstrap.py"
    spec = importlib.util.spec_from_file_location("suffix_bootstrap", path)
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    p = bootstrap.load_plugin()
    return SimpleNamespace(
        p=p,
        **{
            k: importlib.import_module(p.__name__ + "." + v)
            for k, v in {
                "rec": "planning.mission_recourse",
                "seq": "planning.mission_diffusion",
                "bench": "scenarios.mission_suffix",
                "source": "scenarios.task_recovery",
            }.items()
        },
    )


def diagnostic_model(api, informative=True):
    p = api.p
    actions = (
        p.MissionAction("observe", "inspect", 0.5, ("a", "b")),
        p.MissionAction("finish_a", "execute", 1.5, ("success", "failure"), goal="done"),
        p.MissionAction("finish_b", "execute", 1.5, ("success", "failure"), goal="done"),
    )
    signal = ((1.0, 0.0), (0.0, 1.0)) if informative else ((0.5, 0.5),) * 2
    return p.MissionModel(
        ("a", "b"),
        (0.5, 0.5),
        actions,
        (signal, ((1.0, 0.0), (0.0, 1.0)), ((0.0, 1.0), (1.0, 0.0))),
    )


def test_cannot_use_unobserved_hidden_condition(api):
    model = diagnostic_model(api, False)
    ev = api.rec.RecourseEvaluator(model, ("done",))
    scores = ev.scores(
        list(itertools.permutations(range(3))), model.prior, frozenset(), (0, 0, 0), 2
    )
    observe = next(s for s in scores if s.action == 0)
    assert observe.probability == pytest.approx(0.5)  # clairvoyant max would be 1
    assert len({c[1] for c in observe.report_choices}) == 1


def test_report_branches_match_exact_and_respect_deadline(api):
    model = diagnostic_model(api)
    ev = api.rec.RecourseEvaluator(model, ("done",))
    scores = ev.scores(
        list(itertools.permutations(range(3))), model.prior, frozenset(), (0, 0, 0), 2
    )
    observe = next(s for s in scores if s.action == 0)
    assert observe.probability == 1
    assert len({c[1] for c in observe.report_choices}) == 2
    assert (
        api.p.ContingentTaskPlanner(model, ("done",)).choose(remaining=2).completion_probability
        == 1
    )
    scores = ev.scores([(0, 1, 2)], model.prior, frozenset(), (0, 0, 0), 1)
    assert next(s for s in scores if s.action == 0).probability == 0


def test_unlabelled_latent_fit_and_missing_data(api):
    actions = diagnostic_model(api).actions
    rows = np.asarray([[0, 0, 1], [1, 1, 0]] * 100)
    model, _ = api.rec.fit_shared_outcomes(actions, rows, components=2, seed=7)
    _, b = model.observe(model.prior, "observe", "a")
    before, _ = model.observe(model.prior, "finish_a", "success")
    after, _ = model.observe(b, "finish_a", "success")
    assert after > before + 0.3
    rows[::2, 2] = -1
    learned, _ = api.rec.fit_shared_outcomes(actions, rows, components=2, seed=7)
    assert np.isfinite(api.rec.joint_log_likelihood(learned, rows))
    rows[:, 2] = -1
    with pytest.raises(ValueError, match="observed branches"):
        api.rec.fit_shared_outcomes(actions, rows)
    with pytest.raises(ValueError, match="vocabulary"):
        api.rec.fit_shared_outcomes(actions, np.full((100, 3), 7))


def actor(api, n=3, kind="diffusion"):
    c, w = n * 8 + 2 * n * n + 2, 16
    weights = dict(
        w1=np.zeros((c + n * n + 4, w)),
        b1=np.zeros(w),
        w2=np.zeros((w, w)),
        b2=np.zeros(w),
        w3=np.zeros((w, n * n)),
        b3=np.zeros(n * n),
        center=np.zeros(c),
        scale=np.ones(c),
    )
    return api.seq.MissionSequenceModel(
        weights, dict(schema=1, actions=n, width=w, steps=4, kind=kind)
    )


@pytest.mark.parametrize("kind", ["diffusion", "ar"])
def test_permutations_keep_prefix_and_run_reverse_chain(api, kind):
    model = actor(api, kind=kind)
    context = np.zeros_like(model.weights["center"])
    orders, audit = model.sample(context, prefix=(2,), count=16, seed=17)
    assert all(sorted(o) == [0, 1, 2] and o[0] == 2 for o in orders)
    assert audit["reverse_steps"] == ([4, 3, 2, 1] if kind == "diffusion" else [])
    assert np.array_equal(orders, model.sample(context, prefix=(2,), count=16, seed=17)[0])
    with pytest.raises(ValueError, match="prefix"):
        model.sample(context, prefix=(2, 2))


def test_repair_keeps_executed_tasks_and_uses_observation(api):
    model = diagnostic_model(api)
    planner = api.seq.DiffusionMissionPlanner(model, ("done",), actor(api), samples=32)
    assert planner.choose(remaining=2).action == "observe"
    _, b = model.observe(model.prior, "observe", "b")
    assert planner.choose(b, attempts=(1, 0, 0), remaining=1.5).action == "finish_b"
    assert planner.audit[-1]["frozen_prefix"] == [0]
    assert planner.audit[-1]["order"][0] == 0
    assert planner.choose(b, completed=("done",), attempts=(1, 0, 1), remaining=0).action is None
    with pytest.raises(ValueError, match="resetting"):
        planner.choose(remaining=2)


def test_invalid_state_and_budget_fail_closed(api):
    model = diagnostic_model(api)
    ev = api.rec.RecourseEvaluator(model, ("done",), max_states=1)
    with pytest.raises(api.p.PlanningBudgetExceeded):
        ev.scores([(0, 1, 2)], model.prior, frozenset(), (0, 0, 0), 2)
    with pytest.raises(ValueError, match="permutation"):
        ev.validate([(0, 0, 1)], model.prior, (), (0, 0, 0), 2)
    with pytest.raises(ValueError, match="remaining"):
        ev.validate([(0, 1, 2)], model.prior, (), (0, 0, 0), float("nan"))


def test_native_task_runner_executes_diffusion_strategy(api):
    model = api.source.recovery_model()
    planner = api.seq.DiffusionMissionPlanner(model, api.bench.GOALS, actor(api, n=9), samples=32)
    result = api.bench.run_native(model, planner, 31, 8)
    assert result["state"] == "COMPLETE", result["reason"]
    assert all(row["proposal"] == "diffusion" for row in result["planning"])


def test_unavailable_inspection_is_not_dispatched_or_marked_executed(api):
    model = diagnostic_model(api)
    planner = api.seq.DiffusionMissionPlanner(model, ("done",), actor(api), samples=16)
    decision = planner.choose(remaining=2, unavailable=(0,))
    assert decision.action in {"finish_a", "finish_b"}
    assert planner.executed == []
    assert planner.audit[-1]["unavailable"] == [0]
    with pytest.raises(ValueError, match="unavailable"):
        planner.choose(remaining=2, unavailable=(9,))


def test_empty_budget_cannot_dispatch_even_if_proposals_exist(api):
    model = diagnostic_model(api)
    planner = api.seq.DiffusionMissionPlanner(
        model, ("done",), actor(api), samples=16, planning_budget_ms=0.000001
    )
    with pytest.raises(api.p.PlanningBudgetExceeded, match="budget"):
        planner.choose(remaining=2)


def test_priority_recourse_never_exceeds_exact_reference(api):
    base = api.source.recovery_model()
    for seed in range(4):
        model, remaining = api.bench.context_model(base, 81000 + seed)
        planner = api.seq.DiffusionMissionPlanner(
            model, api.bench.GOALS, proposal="random", samples=16
        )
        result = planner.choose(remaining=remaining)
        exact = api.p.ContingentTaskPlanner(model, api.bench.GOALS).choose(remaining=remaining)
        assert result.completion_probability <= exact.completion_probability + 1e-9


def test_causal_recourse_dominates_its_own_fixed_bank(api):
    model = api.source.recovery_model()
    ev = api.rec.RecourseEvaluator(model, api.bench.GOALS)
    rng = np.random.default_rng(55)
    orders = [tuple(rng.permutation(9)) for _ in range(8)]
    fixed = max(ev.fixed(o, model.prior, (), (0,) * 9, 5)[0] for o in orders)
    repaired = max(s.probability for s in ev.scores(orders, model.prior, (), (0,) * 9, 5))
    assert repaired >= fixed - 1e-12


def test_retained_report_suffix_is_a_lower_bound_for_new_sampling(api):
    base = api.source.recovery_model()
    planner = api.seq.DiffusionMissionPlanner(base, api.bench.GOALS, proposal="random", samples=4)
    first = planner.choose(remaining=7)
    i = base.index(first.action)
    for report in base.actions[i].outcomes:
        mass, posterior = base.observe(base.prior, first.action, report)
        if mass == 0:
            continue
        continuation = api.seq.DiffusionMissionPlanner(
            base, api.bench.GOALS, proposal="random", samples=4, seed=916
        )
        continuation.recourse_tails = planner.recourse_tails
        done = ()
        if base.actions[i].goal and report == base.actions[i].success:
            done = (base.actions[i].goal, *base.actions[i].provides)
        result = continuation.choose(
            posterior,
            completed=done,
            attempts=tuple(int(k == i) for k in range(9)),
            remaining=7 - base.actions[i].duration,
        )
        audit = continuation.audit[-1]
        assert audit["retained_evaluations"] > 0
        assert result.completion_probability >= audit["retained_floor"] - 1e-10
        assert audit["candidate_count"] <= 4
        assert all(order[0] == i for order in audit["recourse_tails"])
