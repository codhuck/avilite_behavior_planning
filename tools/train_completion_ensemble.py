"""Train a small completion ensemble on a frozen, audited outcome collection."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import torch
    import train_usability as baseline
    from torch import nn

    def fit_ensemble(source, output, seeds=(7201, 7202, 7203)):
        data = json.loads(source.read_text())
        baseline.dataset_api.validate_outcomes(data)
        arrays = {}
        for split in ("train", "validation", "test"):
            rows = [r for r in data["records"] if r["split"] == split]
            arrays[split] = (
                np.asarray([r["features"] for r in rows], np.float32),
                np.asarray([r["success"] for r in rows], np.float32),
            )
        tx, ty = arrays["train"]
        center, scale = tx.mean(axis=0), np.maximum(tx.std(axis=0), 0.1)
        batches = {
            s: (torch.from_numpy((x - center) / scale), torch.from_numpy(y))
            for s, (x, y) in arrays.items()
        }
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        models, histories, epochs = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(len(baseline.math_api.FEATURES), 16), nn.Tanh(), nn.Linear(16, 1)
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.05)
            best, best_loss, best_epoch = None, float("inf"), 0
            history = []
            x, y = batches["train"]
            vx, vy = batches["validation"]
            for epoch in range(1, 401):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(x).flatten(), y * 0.95 + 0.025
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                with torch.no_grad():
                    val = float(
                        nn.functional.binary_cross_entropy_with_logits(model(vx).flatten(), vy)
                    )
                history.append(dict(epoch=epoch, loss=float(loss.detach()), validation=val))
                if val < best_loss:
                    best_loss, best_epoch = val, epoch
                    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if epoch - best_epoch >= 60:
                    break
            model.load_state_dict(best)
            model.eval()
            models.append(model)
            histories.append(history)
            epochs.append(best_epoch)
        with torch.no_grad():
            val_logits = torch.stack(
                [model(batches["validation"][0]).flatten() for model in models]
            )
            temperature = min(
                [0.75, 1, 1.5, 2, 3],
                key=lambda t: float(
                    nn.functional.binary_cross_entropy(
                        torch.sigmoid(val_logits / t).mean(dim=0), batches["validation"][1]
                    )
                ),
            )
        weights = {}
        for name, index in (("hidden", 0), ("output", 2)):
            weights[name + "_weight"] = np.stack(
                [m[index].weight.detach().numpy().T for m in models]
            )
            weights[name + "_bias"] = np.stack([m[index].bias.detach().numpy() for m in models])
        metadata = dict(
            schema=2,
            features=baseline.math_api.FEATURES,
            width=16,
            ensemble_seeds=list(seeds),
            best_epochs=epochs,
            temperature=temperature,
            feature_center=center.tolist(),
            feature_scale=scale.tolist(),
            deadline_bounds=[float(tx[:, 2].min() * 120), float(tx[:, 2].max() * 120)],
            label="forced_action_mission_complete",
            splits=data["splits"],
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            observation_source=data["observation_source"],
            training="train-only normalization; label smoothing 0.05; AdamW decay 0.05",
            limitation="initialization disagreement is not calibrated uncertainty or a safety bound",
        )
        path = output / "usability.npz"
        np.savez_compressed(path, **weights, metadata=np.array(json.dumps(metadata)))
        exported = baseline.api.UsabilityModel.load(path)
        report = dict(
            schema=2,
            metadata=metadata,
            history=histories,
            metrics={},
            members={},
            model_sha256=exported.digest,
        )
        with torch.no_grad():
            reference = torch.sigmoid(val_logits / temperature).numpy()
        error = float(np.max(abs(exported.predict_members(arrays["validation"][0]) - reference)))
        if error > 1e-5:
            raise ValueError("Ensemble NumPy export mismatch")
        report["numpy_probability_error"] = error
        for split, (x, y) in arrays.items():
            predictions = exported.predict_members(x)
            report["metrics"][split] = baseline.metrics(predictions.mean(axis=0), y)
            report["metrics"][split]["train_prior_brier"] = float(np.mean((ty.mean() - y) ** 2))
            report["members"][split] = [baseline.metrics(p, y) for p in predictions]
        return exported, report

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--outcomes", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--actor", type=Path, default=baseline.ROOT / "models/behavior_diffusion/d3pm.npz"
        )
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        model, report = fit_ensemble(args.outcomes, args.output)
        actor = baseline.math_api.CategoricalDenoiser.load(args.actor)
        classifier = baseline.math_api.CategoricalDenoiser.load(
            args.actor.parent / "classifier.npz"
        )
        baseline.calibrate_budgets(actor, model, args.outcomes, args.output)
        report["measured_action_replay"] = baseline.measured_action_replay(
            args.outcomes, actor, classifier, model
        )
        (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["metrics"], indent=2), flush=True)
