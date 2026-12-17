"""Categorical diffusion math, neural export, masks and learned action ownership."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def math_api():
    path = Path(__file__).resolve().parents[1] / "planning/discrete_diffusion.py"
    spec = importlib.util.spec_from_file_location("standalone_diffusion_math", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_model(api, kind="d3pm"):
    rng = np.random.default_rng(11)
    width = 16
    shapes = {
        "encoder_weight": (len(api.FEATURES), width),
        "encoder_bias": (width,),
        "hidden_weight": (width * 3 + 4, width),
        "hidden_bias": (width,),
        "output_weight": (width, 1),
        "output_bias": (1,),
    }
    weights = {k: rng.normal(0, 0.15, s).astype(np.float32) for k, s in shapes.items()}
    return api.CategoricalDenoiser(
        weights, dict(schema=1, features=api.FEATURES, kind=kind, width=width, steps=12)
    )


def test_reverse_transition_matches_full_matrix_mixture(math_api):
    api = math_api
    cumulative, beta = api.schedule(12)
    clean = np.array([[0.2, 0.5, 0, 0.3]])
    mask = np.array([[True, True, False, True]])
    noisy = np.array([1])
    for t in (1, 2, 7, 12):
        active = np.flatnonzero(mask[0])
        identity, uniform = np.eye(3), np.ones((3, 3)) / 3
        previous = cumulative[t - 1] * identity + (1 - cumulative[t - 1]) * uniform
        current = cumulative[t] * identity + (1 - cumulative[t]) * uniform
        transition = (1 - beta[t - 1]) * identity + beta[t - 1] * uniform
        expected = sum(
            clean[0, index] * previous[i] * transition[:, 1] / current[i, 1]
            for i, index in enumerate(active)
        )
        actual = api.reverse_posterior(
            clean, noisy, mask, cumulative[t - 1], cumulative[t], beta[t - 1]
        )
        np.testing.assert_allclose(actual[0, active], expected, atol=1e-12)
        assert actual[0, 2] == 0
        assert actual.sum() == pytest.approx(1)
    assert cumulative[-1] == 0 and beta[-1] == 1
    np.testing.assert_allclose(
        api.reverse_posterior(clean, noisy, mask, 1, cumulative[1], beta[0]), clean
    )


def test_real_reverse_chains_are_seeded_and_keep_invalid_actions_out(math_api):
    model = random_model(math_api)
    x = np.random.default_rng(22).normal(size=(6, len(math_api.FEATURES))).astype(np.float32)
    mask = np.array([True, False, True, True, False, True])
    first, trace = model.generate(x, mask, rng=np.random.default_rng(42), draws=48)
    second, trace2 = model.generate(x, mask, rng=np.random.default_rng(42), draws=48)
    np.testing.assert_array_equal(first, second)
    assert trace == trace2 and trace["denoising_steps"] == 12
    chains = np.asarray(trace["chains"])
    assert chains.shape == (48, 13)
    assert mask[chains].all()
    assert np.any(chains[:, 0] != chains[:, -1])
    assert np.count_nonzero(first) >= 2
    assert first[~mask].sum() == 0
    with pytest.raises(ValueError):
        model.generate(x, np.zeros(6, bool), rng=np.random.default_rng(0))


def test_denoiser_equivariance_to_candidate_order(math_api):
    model = random_model(math_api)
    rng = np.random.default_rng(9)
    x = rng.normal(size=(3, 5, len(math_api.FEATURES))).astype(np.float32)
    mask = np.ones((3, 5), bool)
    tokens = np.array([0, 2, 4])
    times = np.array([0.2, 0.5, 1.0])
    before = model.logits_encoded(model.encode(x, mask), mask, tokens, times)
    permutation = np.array([3, 1, 4, 0, 2])
    new_tokens = np.argsort(permutation)[tokens]
    after = model.logits_encoded(model.encode(x[:, permutation], mask), mask, new_tokens, times)
    np.testing.assert_allclose(before[:, permutation], after, atol=1e-6)


def test_checkpoint_is_nonpickle_and_validated(math_api, tmp_path):
    model = random_model(math_api)
    path = tmp_path / "model.npz"
    np.savez_compressed(path, **model.weights, metadata=np.array(json.dumps(model.metadata)))
    restored = math_api.CategoricalDenoiser.load(path)
    assert restored.digest and restored.steps == 12
    with pytest.raises(ValueError):
        math_api.CategoricalDenoiser(
            {**model.weights, "encoder_bias": np.zeros(300)}, model.metadata
        )
    with pytest.raises(ValueError):
        math_api.CategoricalDenoiser(model.weights, {**model.metadata, "features": ["unknown"]})
    with pytest.raises(FileNotFoundError):
        math_api.CategoricalDenoiser.load(tmp_path / "absent.npz")


def test_budget_interrupts_reverse_process(math_api):
    model = random_model(math_api)
    x = np.zeros((4, len(math_api.FEATURES)), np.float32)
    calls = []

    def budget():
        calls.append(1)
        if len(calls) > 3:
            raise TimeoutError("budget")

    with pytest.raises(TimeoutError):
        model.generate(x, np.ones(4, bool), rng=np.random.default_rng(0), check_budget=budget)
    assert len(calls) == 4


def test_direct_classifier_has_no_diffusion_steps(math_api):
    model = random_model(math_api, "classifier")
    votes, trace = model.generate(
        np.zeros((3, len(math_api.FEATURES)), np.float32),
        np.ones(3, bool),
        rng=np.random.default_rng(0),
    )
    assert trace["denoising_steps"] == 0 and trace["chains"] == []
    assert votes.sum() == pytest.approx(1)


def test_skip_transitions_reach_clean_time_and_match_collapsed_forward_kernel(math_api):
    model = random_model(math_api)
    x = np.zeros((5, len(math_api.FEATURES)), np.float32)
    mask = np.array([True, False, True, True, False])
    votes, trace = model.generate(x, mask, rng=np.random.default_rng(5), draws=64, transitions=2)
    assert trace["diffusion_times"] == [12, 6, 0]
    assert np.asarray(trace["chains"]).shape == (64, 3)
    assert mask[np.asarray(trace["chains"])].all()
    assert votes[~mask].sum() == 0
    clean = np.array([[0.2, 0.3, 0.5]])
    active = np.ones_like(clean, bool)
    alpha, _ = math_api.schedule(12)
    for now, previous in [(12, 6), (6, 0)]:
        beta = 1 - alpha[now] / alpha[previous]
        qprev = alpha[previous] * np.eye(3) + (1 - alpha[previous]) / 3
        qnow = alpha[now] * np.eye(3) + (1 - alpha[now]) / 3
        jump = (1 - beta) * np.eye(3) + beta / 3
        expected = sum(clean[0, i] * qprev[i] * jump[:, 1] / qnow[i, 1] for i in range(3))
        actual = math_api.reverse_posterior(clean, [1], active, alpha[previous], alpha[now], beta)
        np.testing.assert_allclose(actual[0], expected, atol=1e-12)


def test_guidance_changes_clean_distribution_without_unmasking_actions(math_api):
    model = random_model(math_api)
    x = np.zeros((4, len(math_api.FEATURES)), np.float32)
    mask = np.array([True, True, False, True])
    votes, _ = model.generate(
        x,
        mask,
        rng=np.random.default_rng(4),
        draws=64,
        transitions=2,
        log_guidance=np.array([-40, 0, 100, -40]),
    )
    assert votes[1] == 1 and votes[2] == 0
    with pytest.raises(ValueError):
        model.generate(x, mask, rng=np.random.default_rng(0), transitions=0)
    with pytest.raises(ValueError):
        model.generate(x, mask, rng=np.random.default_rng(0), log_guidance=[float("nan")] * 4)


def test_packaged_models_and_grouped_data_have_matching_provenance(math_api):
    import hashlib

    root = Path(__file__).resolve().parents[1]
    data = root / "data/behavior_diffusion/dataset.npz"
    manifest = json.loads(data.with_suffix(".json").read_text())
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    assert digest == manifest["dataset_sha256"]
    groups = [set(s["geometry_ids"]) for s in manifest["splits"].values()]
    assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :])
    for kind in ("d3pm", "classifier"):
        model = math_api.CategoricalDenoiser.load(root / f"models/behavior_diffusion/{kind}.npz")
        assert model.metadata["kind"] == kind
        assert model.metadata["dataset_sha256"] == digest
    with np.load(data, allow_pickle=False) as arrays:
        for split in ("train", "validation", "test"):
            x, mask, target = (arrays[f"{split}_{k}"] for k in ("x", "mask", "target"))
            assert x.shape[-1] == len(math_api.FEATURES)
            assert np.isfinite(x).all() and mask.any(axis=1).all()
            assert np.all(target[~mask] == 0)
            np.testing.assert_allclose(target.sum(axis=1), 1, atol=1e-6)


def test_trained_weights_change_generated_decisions(math_api):
    root = Path(__file__).resolve().parents[1]
    trained = math_api.CategoricalDenoiser.load(root / "models/behavior_diffusion/d3pm.npz")
    empty = math_api.CategoricalDenoiser(
        {k: np.zeros_like(v) for k, v in trained.weights.items()}, trained.metadata
    )
    differences = []
    with np.load(root / "data/behavior_diffusion/dataset.npz", allow_pickle=False) as data:
        for x, mask in zip(data["test_x"][:12], data["test_mask"][:12]):
            p, _ = trained.generate(x, mask, rng=np.random.default_rng(21))
            q, _ = empty.generate(x, mask, rng=np.random.default_rng(21))
            differences.append(np.max(abs(p - q)))
    assert np.mean(differences) > 0.15


def test_posterior_estimator_integrates_last_draw_but_retains_real_chains(math_api):
    base = random_model(math_api)
    model = math_api.CategoricalDenoiser(
        base.weights, dict(base.metadata, selection_estimator="posterior_mean")
    )
    x = np.random.default_rng(20).normal(size=(5, len(math_api.FEATURES))).astype(np.float32)
    mask = np.array([True, False, True, True, True])
    score, trace = model.generate(x, mask, rng=np.random.default_rng(5), draws=8, transitions=1)
    chains = np.asarray(trace["chains"])
    encoded = model.encode(np.broadcast_to(x, (8, *x.shape)), np.broadcast_to(mask, (8, len(mask))))
    expected = math_api.probabilities(
        model.logits_encoded(encoded, mask, chains[:, 0], np.ones(8)), mask
    ).mean(axis=0)
    np.testing.assert_allclose(score, expected, atol=1e-7)
    np.testing.assert_allclose(
        trace["sample_frequencies"], np.bincount(chains[:, -1], minlength=5) / 8
    )
    assert trace["selection_estimator"] == "posterior_mean"
    assert score[1] == 0 and score.sum() == pytest.approx(1)
    assert not np.allclose(score, trace["sample_frequencies"])
    assert trace["diffusion_times"] == [12, 0]


def test_cached_context_encoding_matches_repeated_encoding(math_api):
    model = random_model(math_api)
    x = np.random.default_rng(21).normal(size=(5, len(math_api.FEATURES))).astype(np.float32)
    mask = np.array([True, True, False, True, True])
    once = model.encode(x[None], mask[None])
    repeated = model.encode(
        np.broadcast_to(x, (24, *x.shape)), np.broadcast_to(mask, (24, len(mask)))
    )
    for single, batch in zip(once, repeated):
        np.testing.assert_allclose(np.broadcast_to(single, batch.shape), batch, atol=1e-7)
    direct = random_model(math_api, "classifier")
    a, _ = direct.generate(x, mask, rng=np.random.default_rng(2), draws=1)
    b, _ = direct.generate(x, mask, rng=np.random.default_rng(3), draws=128)
    np.testing.assert_array_equal(a, b)


def test_unknown_selection_estimator_is_rejected(math_api):
    model = random_model(math_api)
    with pytest.raises(ValueError, match="estimator"):
        math_api.CategoricalDenoiser(
            model.weights, dict(model.metadata, selection_estimator="rerank_by_test_success")
        )
