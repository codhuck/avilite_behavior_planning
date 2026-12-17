"""Fit full-rollout usability and calibrate finite diffusion budgets on validation only."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    import time
    import types
    from pathlib import Path

    import numpy as np
    import torch
    from torch import nn

    ROOT = Path(__file__).resolve().parents[1]
    package = types.ModuleType("offline_temporal_planning")
    package.__path__ = [str(ROOT / "planning")]
    sys.modules[package.__name__] = package
    math_api = importlib.import_module(package.__name__ + ".discrete_diffusion")
    api = importlib.import_module(package.__name__ + ".usability")
    dataset_api = importlib.import_module(package.__name__ + ".usability_dataset")

    def metrics(prob, labels):
        prob, labels = np.asarray(prob), np.asarray(labels)
        ece = 0.0
        for lo in np.linspace(0, 0.9, 10):
            members = (prob >= lo) & (prob < lo + 0.1 + (1e-6 if lo > 0.89 else 0))
            if members.any():
                ece += members.mean() * abs(prob[members].mean() - labels[members].mean())
        return dict(
            attempts=len(labels),
            positives=int(labels.sum()),
            brier=float(np.mean((prob - labels) ** 2)),
            accuracy=float(np.mean((prob >= 0.5) == labels)),
            ece=float(ece),
        )

    def fit(source, output, seed=7201):
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        data = json.loads(source.read_text())
        dataset_api.validate_outcomes(data)
        groups = [set(data["splits"][s]) for s in ("train", "validation", "test")]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
            raise ValueError("Geometry split leakage")
        batches = {}
        for split in ("train", "validation", "test"):
            rows = [r for r in data["records"] if r["split"] == split]
            if not rows:
                raise ValueError("Incomplete outcome collection")
            batches[split] = (
                torch.tensor([r["features"] for r in rows]),
                torch.tensor([float(r["success"]) for r in rows]),
            )
        model = nn.Sequential(nn.Linear(len(math_api.FEATURES), 16), nn.Tanh(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
        best, best_epoch, best_loss = None, 0, float("inf")
        history = []
        x, y = batches["train"]
        vx, vy = batches["validation"]
        for epoch in range(1, 401):
            logits = model(x).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            with torch.no_grad():
                validation = float(
                    nn.functional.binary_cross_entropy_with_logits(model(vx).flatten(), vy)
                )
            history.append(dict(epoch=epoch, loss=float(loss.detach()), validation=validation))
            if validation < best_loss:
                best_loss, best_epoch = validation, epoch
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= 60:
                break
        model.load_state_dict(best)
        with torch.no_grad():
            vl = model(vx).flatten()
            temperatures = [0.5, 0.75, 1, 1.5, 2, 3]
            temperature = min(
                temperatures,
                key=lambda t: float(nn.functional.binary_cross_entropy_with_logits(vl / t, vy)),
            )
        weights = {
            f"{name}_{key}": (
                layer.weight.detach().numpy().T.copy()
                if key == "weight"
                else layer.bias.detach().numpy().copy()
            )
            for name, layer in (("hidden", model[0]), ("output", model[2]))
            for key in ("weight", "bias")
        }
        metadata = dict(
            schema=1,
            features=math_api.FEATURES,
            width=16,
            deadline_bounds=[float(x[:, 2].min() * 120), float(x[:, 2].max() * 120)],
            temperature=temperature,
            label="forced_action_mission_complete",
            seed=seed,
            best_epoch=best_epoch,
            splits=data["splits"],
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            observation_source=data["observation_source"],
            limitation="small single-option forward-parking dataset; narrow measured runtime range",
        )
        path = output / "usability.npz"
        np.savez_compressed(path, **weights, metadata=np.array(json.dumps(metadata)))
        exported = api.UsabilityModel.load(path)
        report = dict(
            schema=1, metadata=metadata, history=history, metrics={}, model_sha256=exported.digest
        )
        with torch.no_grad():
            parity = float(
                np.max(
                    abs(
                        exported.predict(vx.numpy())
                        - torch.sigmoid(model(vx).flatten() / temperature).numpy()
                    )
                )
            )
        if parity > 1e-5:
            raise ValueError("Usability NumPy export mismatch")
        report["numpy_probability_error"] = parity
        prior = float(y.mean())
        for split, (xx, yy) in batches.items():
            report["metrics"][split] = metrics(exported.predict(xx.numpy()), yy.numpy())
            report["metrics"][split]["train_prior_brier"] = float(
                np.mean((prior - yy.numpy()) ** 2)
            )
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        return exported, report

    def calibrate_budgets(actor, usability, dataset, output):
        data = json.loads(dataset.read_text())
        dataset_api.validate_outcomes(data)
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != usability.metadata["source_sha256"]:
            raise ValueError("Completion model and budget outcomes mismatch")
        groups = {}
        for record in data["records"]:
            if record["split"] == "validation":
                groups.setdefault(record["geometry_id"], []).append(record)
        contexts = []
        excluded_support = excluded_nominal = 0
        for geometry, group in sorted(groups.items()):
            group = sorted(group, key=lambda r: r["action_index"])
            xx = np.asarray([r["features"] for r in group], np.float32)
            mm = (xx[:, 21] <= xx[:, 2]) & (xx[:, 0] * 20 >= (xx[:, 1] * 3) ** 2 / 3)
            low, high = usability.metadata["deadline_bounds"]
            if not mm.any():
                excluded_nominal += 1
            elif not low - 1e-4 <= float(xx[0, 2] * 120) <= high + 1e-4:
                excluded_support += 1
            else:
                contexts.append((geometry, xx, mm, group))
        if not contexts:
            raise ValueError("No admissible validation action groups")
        budgets = [(2, 8), (6, 16), (12, 24), (12, 48)]
        rows = []
        for i, (geometry, xx, mm, group) in enumerate(contexts):
            guide = 2 * np.log(np.clip(usability.predict(xx), 1e-5, 1))
            p = math_api.probabilities(guide, mm)
            entropy = float(-(p[mm] * np.log(p[mm] + 1e-12)).sum() / np.log(max(2, mm.sum())))
            bucket = int(np.searchsorted([0.5, 0.8], entropy))
            for repeat in range(5):
                for steps, draws in budgets[i % len(budgets) :] + budgets[: i % len(budgets)]:
                    start = time.perf_counter()
                    votes, _ = actor.generate(
                        xx,
                        mm,
                        rng=np.random.default_rng(9031 + i * 100 + repeat),
                        transitions=steps,
                        draws=draws,
                        log_guidance=guide,
                    )
                    elapsed = time.perf_counter() - start
                    chosen = int(np.argmax(votes))
                    success = bool(group[chosen]["success"])
                    utility = float(success)
                    rows.append(
                        dict(
                            geometry=geometry,
                            repeat=repeat,
                            action_index=group[chosen]["action_index"],
                            bucket=bucket,
                            entropy=entropy,
                            steps=steps,
                            draws=draws,
                            seconds=elapsed,
                            utility=utility,
                            success=bool(success),
                        )
                    )
        edges = np.quantile([r["entropy"] for r in rows], [1 / 3, 2 / 3]).tolist()
        if not 0 < edges[0] < edges[1] < 1 or edges[1] - edges[0] < 1e-3:
            edges = [0.5, 0.8]
        for row in rows:
            row["bucket"] = int(np.searchsorted(edges, row["entropy"]))
        table = []
        for bucket in range(3):
            for steps, draws in budgets:
                rr = [
                    r
                    for r in rows
                    if r["steps"] == steps and r["draws"] == draws and r["bucket"] == bucket
                ]
                pooled = len({r["geometry"] for r in rr}) < 3
                if pooled:
                    rr = [r for r in rows if r["steps"] == steps and r["draws"] == draws]
                table.append(
                    dict(
                        bucket=bucket,
                        steps=steps,
                        draws=draws,
                        count=len(rr),
                        independent_geometries=len({r["geometry"] for r in rr}),
                        pooled=pooled,
                        expected_utility=float(np.mean([r["utility"] for r in rr])),
                        p95_seconds=float(np.quantile([r["seconds"] for r in rr], 0.95)),
                    )
                )
        report = dict(
            schema=1,
            actor_sha256=actor.digest,
            usability_sha256=usability.digest,
            dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
            geometry_ids=[c[0] for c in contexts],
            excluded_nominally_infeasible_groups=excluded_nominal,
            excluded_deadline_support_groups=excluded_support,
            split="validation",
            sampling_repeats=5,
            timing="sampling only; five repeats per geometry, rotated budget order",
            supervision="measured forced-action mission completion",
            entropy_edges=edges,
            guidance_strength=2,
            table=table,
            measurements=rows,
        )
        (output / "budgets.json").write_text(json.dumps(report, indent=2) + "\n")

    def measured_action_replay(outcomes, actor, classifier, usability):
        """Select among already executed counterfactuals; not a new closed-loop run."""
        data = json.loads(outcomes.read_text())
        dataset_api.validate_outcomes(data)
        rows = data["records"]
        groups = {}
        for r in rows:
            if r["split"] == "test":
                groups.setdefault(r["geometry_id"], []).append(r)
        report = {}
        for label, model, strength in (
            ("diffusion", actor, 0),
            ("classifier", classifier, 0),
            ("guided_diffusion", actor, 2),
            ("guided_classifier", classifier, 2),
        ):
            decisions = []
            for i, (geometry, group) in enumerate(sorted(groups.items())):
                group = sorted(group, key=lambda r: r["action_index"])
                x = np.asarray([r["features"] for r in group], np.float32)
                mask = (x[:, 21] <= x[:, 2]) & (x[:, 0] * 20 >= (x[:, 1] * 3) ** 2 / 3)
                if not mask.any():
                    decisions.append(
                        dict(
                            geometry=geometry,
                            action=None,
                            success=False,
                            reason="no_nominal_action",
                        )
                    )
                    continue
                votes, _ = model.generate(
                    x,
                    mask,
                    rng=np.random.default_rng(419 + i),
                    draws=24,
                    log_guidance=strength * np.log(np.clip(usability.predict(x), 1e-5, 1)),
                )
                winner = int(np.argmax(votes))
                decisions.append(
                    dict(
                        geometry=geometry,
                        action=group[winner]["action_index"],
                        success=group[winner]["success"],
                        reason=group[winner]["reason"],
                    )
                )
            report[label] = dict(
                groups=len(decisions),
                completed=sum(r["success"] for r in decisions),
                decisions=decisions,
            )
        return report

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--outcomes", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--actor", type=Path, default=ROOT / "models/behavior_diffusion/d3pm.npz"
        )
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        usability, report = fit(args.outcomes, args.output)
        actor = math_api.CategoricalDenoiser.load(args.actor)
        calibrate_budgets(actor, usability, args.outcomes, args.output)
        classifier = math_api.CategoricalDenoiser.load(args.actor.parent / "classifier.npz")
        report["measured_action_replay"] = measured_action_replay(
            args.outcomes, actor, classifier, usability
        )
        (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["metrics"], indent=2), flush=True)
