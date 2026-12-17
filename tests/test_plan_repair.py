"""Repair contracts: partial edits, observed conflicts and measured handover."""

import importlib
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box


@pytest.fixture(scope="module")
def api():
    # The numerical modules can be tested without importing plugin registries.
    root = Path(__file__).resolve().parents[1]
    name = "isolated_plan_repair"
    package = type(sys)(name)
    package.__path__ = [str(root)]
    sys.modules[name] = package
    planning = type(sys)(name + ".planning")
    planning.__path__ = [str(root / "planning")]
    sys.modules[planning.__name__] = planning
    yield SimpleNamespace(
        **{
            key: importlib.import_module(name + ".planning." + module)
            for key, module in dict(
                contract="plan_repair",
                motion="repair_motion",
                moving="moving_handover",
                model="repair_model",
                search="repair_search",
                text_patch="plan_patch",
            ).items()
        }
    )
    for key in tuple(sys.modules):
        if key == name or key.startswith(name + "."):
            del sys.modules[key]


@pytest.fixture
def repair_request(api):
    plan = api.contract.BehaviorPlan(0)
    state = api.moving.MotionState(0, 0, 0, 0, 8)
    motion = api.motion.build_motion(plan, state)
    obs = api.moving.MotionObservation(0, "plan-repair", "map", ())
    conflict = api.contract.RepairConflict(api.contract.CheckStatus.CONFLICT, "blocked", 2)
    return api.contract.RepairRequest("test", 1, plan, motion, state, obs, conflict, 1.0, 0.4)


def test_repair_preserves_committed_prefix_and_unmasked_actions(api, repair_request):
    mask = api.contract.repair_mask(repair_request, "dependency")
    assert mask == (False, True, True, True)
    changed = repair_request.behavior.patch((1, 2, 1, 0), mask, repair_request.anchor)
    new = api.motion.compile_repair(repair_request, changed)
    prefix = repair_request.active.samples[
        repair_request.active.samples[:, 0] < repair_request.anchor.stamp
    ]
    np.testing.assert_array_equal(new.samples[: len(prefix)], prefix)
    assert changed.goal == repair_request.behavior.goal
    with pytest.raises(ValueError, match="retained"):
        repair_request.behavior.patch((0, 2, 1, 0), mask, repair_request.anchor)


def test_started_lane_change_cannot_be_rewritten(api, repair_request):
    state = repair_request.active.at(6.0)
    later = replace(
        repair_request, state=state, observation=replace(repair_request.observation, stamp=6.0)
    )
    assert not api.contract.repair_mask(later, "full")[0]
    with pytest.raises(ValueError, match="committed"):
        later.behavior.patch((2, 2, 0, 0), (True,) * 4, later.anchor)


def test_downstream_conflict_is_found_before_reaching_it(api, repair_request):
    obstacle = api.moving.ActorTrack("queue", box(172, -32, 178, -28), 0, 0)
    obs = replace(repair_request.observation, tracks=(obstacle,))
    check = api.motion.geometric_check(
        repair_request.active, repair_request.behavior, obs, api.motion.road_geometry()
    )
    assert check.status == api.contract.CheckStatus.CONFLICT
    assert check.action == 3 and check.actor == "queue" and check.stamp > 10


def test_install_rechecks_new_obstacle_not_only_old_snapshot(api, repair_request):
    plan = repair_request.behavior.patch((1, 2, 0, 1), (True,) * 4, repair_request.anchor)
    new = api.motion.compile_repair(repair_request, plan)
    state = new.at(0.2)
    kwargs = dict(current_version=0, current_generation=1)
    road = api.motion.road_geometry()
    obs = replace(repair_request.observation, stamp=0.2)
    assert (
        api.motion.validate_install(repair_request, plan, new, state, obs, road, **kwargs).status
        == api.contract.CheckStatus.ACCEPTED
    )
    actor = api.moving.ActorTrack(
        "new_queue", box(plan.exit_x - 2, -35, plan.exit_x + 2, -30), 0, 0
    )
    check = api.motion.validate_install(
        repair_request, plan, new, state, replace(obs, tracks=(actor,)), road, **kwargs
    )
    assert check.status == api.contract.CheckStatus.CONFLICT


@pytest.mark.parametrize("version,generation", [(1, 1), (0, 2)])
def test_old_result_cannot_replace_newer_plan(api, repair_request, version, generation):
    plan = repair_request.behavior.patch(
        repair_request.behavior.tokens, (True,) * 4, repair_request.anchor
    )
    new = api.motion.compile_repair(repair_request, plan)
    check = api.motion.validate_install(
        repair_request,
        plan,
        new,
        new.at(0.2),
        replace(repair_request.observation, stamp=0.2),
        api.motion.road_geometry(),
        current_version=version,
        current_generation=generation,
    )
    assert check.reason == "superseded_request"


def test_unknown_and_exhausted_are_not_infeasibility(api, repair_request):
    road = api.motion.road_geometry()
    result = api.search.solve_repair(replace(repair_request, observation=None), road)
    assert result.status == api.contract.CheckStatus.UNKNOWN
    actor = api.moving.ActorTrack("wall", box(50, -100, 60, 100), 0, 0)
    blocked = replace(
        repair_request, observation=replace(repair_request.observation, tracks=(actor,))
    )
    result = api.search.solve_repair(blocked, road, policy="current")
    assert result.status == api.contract.CheckStatus.EXHAUSTED
    assert result.behavior is None


def test_cancellation_never_installs_a_candidate(api, repair_request):
    result = api.search.solve_repair(
        repair_request, api.motion.road_geometry(), cancelled=lambda: True
    )
    assert result.status == api.contract.CheckStatus.TIMEOUT and result.motion is None


@pytest.fixture
def weights():
    rng = np.random.default_rng(44)
    shapes = dict(
        center=(43,),
        scale=(43,),
        encoder_weight=(43, 8),
        encoder_bias=(8,),
        decoder_weight=(40, 8),
        decoder_bias=(8,),
        output_weight=(8, 12),
        output_bias=(12,),
        scope_weight=(8, 3),
        scope_bias=(3,),
    )
    data = {k: rng.normal(0, 0.1, size=s).astype(np.float32) for k, s in shapes.items()}
    data["scale"] = np.ones(43, dtype=np.float32)
    return data


@pytest.mark.parametrize("kind", ["diffusion", "ar"])
def test_masked_generation_preserves_slots_and_is_reproducible(api, weights, kind):
    model = api.model.RepairModel(weights, dict(schema=1, kind=kind, steps=8, features=43, width=8))
    args = (np.zeros(43), (1, 2, 0, 1), (False, True, False, True))
    first = model.sample(*args, seed=11)
    assert first == model.sample(*args, seed=11)
    assert all(row[0] == 1 and row[2] == 0 for row in first)
    with pytest.raises(TimeoutError):
        model.sample(*args, cancelled=lambda: True)


def test_deadline_rejects_same_spatial_path_after_window(api, repair_request):
    plan = repair_request.behavior.patch(
        repair_request.behavior.tokens, (True,) * 4, repair_request.anchor
    )
    new = api.motion.compile_repair(repair_request, plan)
    check = api.motion.validate_install(
        repair_request,
        plan,
        new,
        new.at(1.1),
        replace(repair_request.observation, stamp=1.1),
        api.motion.road_geometry(),
        current_version=0,
        current_generation=1,
    )
    assert check.reason == "missed_window"


def test_adaptive_requires_matching_model_calibration(api, weights, repair_request):
    model = api.model.RepairModel(
        weights, dict(schema=1, kind="diffusion", steps=8, features=43, width=8)
    )
    model.digest = "expected"
    with pytest.raises(ValueError, match="calibration"):
        api.search.solve_repair(
            repair_request,
            api.motion.road_geometry(),
            policy="adaptive",
            model=model,
            calibration={"model_digest": "other"},
        )


def test_compiler_feedback_repairs_downstream_exit_without_undoing_return(api, repair_request):
    class Proposal:
        kind, steps, digest = "diffusion", 8, "test"

        def scopes(self, features):
            return np.array([0.0, 1.0, 0.0])

        def sample(self, features, old, mask, **kwargs):
            # The first proposed later return leaves too little room for the
            # original exit. Feedback must retain that return and repair exit.
            if old == (1, 2, 0, 0):
                return [(1, 2, 2, 0)]
            assert old == (1, 2, 2, 0)
            assert mask == (False, True, False, True)
            return [(1, 2, 2, 1)]

    result = api.search.solve_repair(
        repair_request, api.motion.road_geometry(), policy="diffusion", model=Proposal()
    )
    assert result.status == api.contract.CheckStatus.ACCEPTED
    assert result.behavior.tokens == (1, 2, 2, 1)
    assert result.diagnostics["feedback"][0]["action"] == 3


def test_destination_is_a_target_on_a_continuing_road(api, repair_request):
    x, y = repair_request.behavior.goal
    assert api.motion.road_geometry().covers(box(x - 2.25, y - 0.9, x + 3.1, y + 0.9))
    assert not api.motion.road_geometry().covers(box(x - 2.25, y + 2.6, x + 2.25, y + 4))


def test_supplied_scope_bypasses_learned_selector(api, repair_request):
    class Proposal:
        kind, steps, digest = "diffusion", 8, "test"

        def scopes(self, features):
            raise AssertionError("Supplied scope must bypass the learned selector")

        def sample(self, features, old, mask, **kwargs):
            assert mask == (False, False, True, False)
            return [old]

    result = api.search.solve_repair(
        repair_request,
        api.motion.road_geometry(),
        policy="diffusion",
        model=Proposal(),
        scope_override="current",
        feedback_rounds=0,
    )
    assert result.status == api.contract.CheckStatus.ACCEPTED
    assert result.diagnostics["feedback"] == []
    assert result.diagnostics["scope"] == "current"


def test_no_feedback_ablation_cannot_silently_expand_scope(api, repair_request):
    class Proposal:
        kind, steps, digest = "diffusion", 8, "test"
        calls = 0

        def scopes(self, features):
            return np.array([0.0, 1.0, 0.0])

        def sample(self, features, old, mask, **kwargs):
            self.calls += 1
            return [(1, 2, 2, 0)]

    model = Proposal()
    result = api.search.solve_repair(
        repair_request,
        api.motion.road_geometry(),
        policy="diffusion",
        model=model,
        feedback_rounds=0,
    )
    assert result.status == api.contract.CheckStatus.EXHAUSTED
    assert model.calls == 1 and result.diagnostics["feedback"] == []


def test_text_patch_preserves_context_and_handles_variable_length(api):
    patch = api.text_patch
    source = "prefix α OLD middle BAD suffix ω"
    a, b = source.index("OLD"), source.index("BAD")
    repair = patch.TextRepair(
        source, (patch.RepairSpan("a", a, a + 3, 2), patch.RepairSpan("b", b, b + 3, 1)), "blocked"
    )
    assert repair.canvas_lengths == (4, 2)
    assert repair.contexts() == ("prefix α ", " middle ", " suffix ω")
    assert repair.apply({"a": "longer replacement", "b": ""}, source_digest=repair.digest) == (
        "prefix α longer replacement middle  suffix ω"
    )
    with pytest.raises(ValueError, match="Stale"):
        repair.apply({"a": "new", "b": "new"}, source_digest="other")
    with pytest.raises(ValueError, match="exactly"):
        repair.apply({"a": "new"}, source_digest=repair.digest)


@pytest.mark.parametrize("spans", [((0, 4), (3, 5)), ((4, 5), (0, 2)), ((0, 8),)])
def test_text_patch_rejects_ambiguous_spans(api, spans):
    patch = api.text_patch
    with pytest.raises(ValueError):
        patch.TextRepair(
            "abcdef", tuple(patch.RepairSpan(str(i), a, b, 1) for i, (a, b) in enumerate(spans)), ""
        )


def test_deletion_marker_only_trims_its_own_canvas(api):
    trim = api.text_patch.trim_canvas
    assert trim((3, 9, 4, 5), delete_token=9, capacity=4) == (3,)
    assert trim((9, 4), delete_token=9, capacity=4) == ()
    assert trim((3, 4), delete_token=9, capacity=4) == (3, 4)
    with pytest.raises(ValueError, match="exceeds"):
        trim((3, 4, 5), delete_token=9, capacity=2)
