"""Reduce categorical diffusion estimator variance; select only on validation."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import torch
    import train_diffusion_behavior as original
    from torch import nn

    def posterior_targets(target, mask, noisy, cumulative):
        """Exact p(clean | noisy, time, known teacher), integrating label draws."""
        likelihood = (1 - cumulative[:, None]) / mask.sum(dim=1, keepdim=True)
        likelihood = likelihood.expand_as(target).clone()
        likelihood[torch.arange(len(target)), noisy] += cumulative
        posterior = target * likelihood
        return posterior / posterior.sum(dim=1, keepdim=True)

    def export(model, metadata, center, scale):
        weights = original.tensors(model)
        weights["encoder_weight"] /= scale[:, None]
        weights["encoder_bias"] -= center @ weights["encoder_weight"]
        return weights, original.math_api.CategoricalDenoiser(weights, metadata)

    def fit(data, metadata, seed, epochs):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed + 1)
        model = original.Denoiser(metadata["width"])
        kind = metadata["kind"]
        x, mask, target = [data["train_" + k] for k in ("x", "mask", "target")]
        center = x[mask].mean(axis=0)
        scale = np.maximum(x[mask].std(axis=0), 0.1)
        xx = torch.from_numpy((x - center) / scale)
        mm, yy = torch.from_numpy(mask), torch.from_numpy(target)
        cumulative = torch.tensor(
            original.math_api.schedule(metadata["steps"])[0], dtype=torch.float32
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
        best_key, best_weights, best_metadata = None, None, None
        history = []
        for epoch in range(1, epochs + 1):
            losses = []
            for idx in torch.randperm(len(xx), generator=generator).split(96):
                features, valid, teacher = xx[idx], mm[idx], yy[idx]
                _, noisy, t = original.corrupt(
                    teacher, valid, cumulative, metadata["steps"], generator
                )
                logits = model(features, valid, noisy, t.float() / metadata["steps"], kind)
                if kind == "d3pm":
                    posterior = posterior_targets(teacher, valid, noisy, cumulative[t])
                    conditional_loss = -(posterior * logits.log_softmax(1)).sum(1).mean()
                    terminal_noisy = torch.multinomial(
                        valid.float(), 1, generator=generator
                    ).flatten()
                    terminal = model(features, valid, terminal_noisy, torch.ones(len(idx)), kind)
                    prior_loss = -(teacher * terminal.log_softmax(1)).sum(1).mean()
                    loss = (conditional_loss + 0.5 * prior_loss) / 1.5
                else:
                    loss = -(teacher * logits.log_softmax(1)).sum(1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(float(loss.detach()))
            if epoch != 1 and epoch % 20 and epoch != epochs:
                continue
            info = dict(
                metadata,
                seed=seed,
                best_epoch=epoch,
                input_normalization="train-only; folded into encoder weights",
                feature_center=center.tolist(),
                feature_scale=scale.tolist(),
                objective="exact conditional clean posterior plus 0.5 terminal prior"
                if kind == "d3pm"
                else "direct teacher cross entropy",
                selection_estimator="posterior_mean" if kind == "d3pm" else "sample_frequency",
            )
            weights, exported = export(model, info, center, scale)
            validations = [original.evaluate(exported, data, "validation", s) for s in (6301, 6302)]
            near = float(np.mean([r["near_optimal_action_rate"] for r in validations]))
            success = float(np.mean([r["measured_branch_success_rate"] for r in validations]))
            regret = float(
                np.mean([r["mean_surrogate_regret_on_success"] or 0 for r in validations])
            )
            key = (near, success, -regret)
            history.append(
                dict(
                    epoch=epoch,
                    training_loss=float(np.mean(losses)),
                    validation=validations,
                    selection_key=key,
                )
            )
            if best_key is None or key > best_key:
                best_key, best_weights, best_metadata = key, weights, info
            print(seed, kind, metadata["width"], epoch, "validation", key, flush=True)
        exported = original.math_api.CategoricalDenoiser(best_weights, best_metadata)
        # Check the final training network export separately from best checkpoint selection.
        final_weights, final_model = export(model, info, center, scale)
        features, valid = data["validation_x"][:8], data["validation_mask"][:8]
        noisy = valid.argmax(axis=1)
        t = np.full(8, 0.5, np.float32)
        with torch.no_grad():
            reference = model(
                torch.from_numpy((features - center) / scale),
                torch.from_numpy(valid),
                torch.from_numpy(noisy),
                torch.from_numpy(t),
                kind,
            ).numpy()
        encoded = final_model.encode(features, valid)
        actual = (
            final_model.logits_encoded(encoded, valid, noisy, t)
            if kind == "d3pm"
            else final_model._classifier_logits(encoded)
        )
        parity = float(np.max(abs(reference[valid] - actual[valid])))
        probability_error = float(
            np.max(
                abs(
                    original.math_api.probabilities(reference, valid)
                    - original.math_api.probabilities(actual, valid)
                )
            )
        )
        if (
            not np.allclose(reference[valid], actual[valid], rtol=1e-5, atol=5e-5)
            or probability_error > 1e-5
        ):
            raise ValueError(
                f"Folded export mismatch: logits={parity}, probabilities={probability_error}"
            )
        return (
            best_weights,
            best_metadata,
            dict(
                history=history,
                selection_key=best_key,
                numpy_max_logit_error=parity,
                numpy_max_probability_error=probability_error,
            ),
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=160)
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--seeds", type=int, nargs="+", default=[4401, 4402, 4403])
        args = parser.parse_args()
        if not 20 <= args.epochs <= 1000 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Invalid epochs or repeated seeds")
        manifest = json.loads(args.data.with_suffix(".json").read_text())
        digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
        if digest != manifest["dataset_sha256"]:
            raise ValueError("Data digest mismatch")
        fitted = [set(manifest["splits"][s]["geometry_ids"]) for s in ("train", "validation")]
        if fitted[0] & fitted[1]:
            raise ValueError("Fitting split leakage")
        # Deliberately do not load any old test arrays or evaluate old test metrics.
        with np.load(args.data, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files if k.startswith(("train_", "validation_"))}
        args.output.mkdir(parents=True, exist_ok=args.resume)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        metadata = dict(
            schema=1,
            features=list(original.math_api.FEATURES),
            steps=12,
            dataset_sha256=digest,
            teacher=manifest["teacher"],
            split_geometry_ids={s: manifest["splits"][s] for s in ("train", "validation")},
            training_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        report = dict(
            protocol="3 seeds; shared data and normalization; checkpoint and seed chosen on validation only; no test access",
            torch=torch.__version__,
            models={},
            selected={},
        )
        previous = args.output / "training.json"
        if args.resume:
            report = json.loads(previous.read_text())
        report.setdefault("training_source_versions", []).append(metadata["training_tool_sha256"])
        for label, kind, width in (
            ("d3pm", "d3pm", 32),
            ("classifier", "classifier", 32),
            ("classifier64", "classifier", 64),
        ):
            candidates = []
            for seed in args.seeds:
                name = f"{label}-{seed}.npz"
                if name in report["models"]:
                    saved = original.math_api.CategoricalDenoiser.load(args.output / name)
                    metrics = report["models"][name]
                    if (
                        saved.digest != metrics["checkpoint_sha256"]
                        or saved.metadata["dataset_sha256"] != digest
                        or saved.metadata["seed"] != seed
                        or saved.metadata["width"] != width
                        or saved.metadata["kind"] != kind
                        or max(h["epoch"] for h in metrics["history"]) != args.epochs
                    ):
                        raise ValueError("Resume artifacts or experiment settings mismatch")
                    candidates.append((tuple(metrics["selection_key"]), name))
                    continue
                weights, info, metrics = fit(
                    data, dict(metadata, kind=kind, width=width), seed, args.epochs
                )
                name = f"{label}-{seed}.npz"
                np.savez_compressed(
                    args.output / name, **weights, metadata=np.array(json.dumps(info))
                )
                metrics["checkpoint_sha256"] = hashlib.sha256(
                    (args.output / name).read_bytes()
                ).hexdigest()
                report["models"][name] = metrics
                candidates.append((tuple(metrics["selection_key"]), name))
                (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
            _, selected = max(candidates, key=lambda c: c[0])
            (args.output / f"{label}.npz").write_bytes((args.output / selected).read_bytes())
            report["selected"][label] = selected
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")

    if __name__ == "__main__":
        main()
