"""Train matched mission sequence proposals and an unlabelled shared outcome model."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    from pathlib import Path

    import numpy as np
    import torch
    from _bootstrap import load_plugin
    from torch import nn

    plugin = load_plugin()
    rec = importlib.import_module(plugin.__name__ + ".planning.mission_recourse")
    seq = importlib.import_module(plugin.__name__ + ".planning.mission_diffusion")
    bench = importlib.import_module(plugin.__name__ + ".scenarios.mission_suffix")
    source = importlib.import_module(plugin.__name__ + ".scenarios.task_recovery")

    class Network(nn.Module):
        def __init__(self, context, n, width):
            super().__init__()
            self.n = n
            self.layers = nn.Sequential(
                nn.Linear(context + n * n + 4, width),
                nn.Tanh(),
                nn.Linear(width, width),
                nn.Tanh(),
                nn.Linear(width, n * n),
            )

        def forward(self, context, tokens, t):
            hot = nn.functional.one_hot(tokens.clamp(min=0), self.n).float()
            hot[tokens < 0] = 0
            tt = t[:, None]
            timing = torch.cat([tt, tt**2, torch.sin(torch.pi * tt), torch.cos(torch.pi * tt)], 1)
            return self.layers(torch.cat([context, hot.flatten(1), timing], 1)).reshape(
                -1, self.n, self.n
            )

    def fit(dataset, output, seed, kind, epochs):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n, steps, width = dataset["train_y"].shape[1], 8, 128
        center = dataset["train_x"].mean(0)
        scale = np.maximum(dataset["train_x"].std(0), 0.1)
        x = torch.tensor((dataset["train_x"] - center) / scale)
        y = torch.tensor(dataset["train_y"])
        prefixes = torch.tensor(dataset["train_prefix"])
        model = Network(x.shape[1], n, width)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        alpha = torch.tensor(seq.schedule(steps)[0], dtype=torch.float32)
        best, best_weights, history = float("inf"), None, []
        vx = torch.tensor((dataset["validation_x"] - center) / scale)
        vy = torch.tensor(dataset["validation_y"])
        vp = torch.tensor(dataset["validation_prefix"])
        positions = torch.arange(n)[None, :]
        # Fixed validation corruption, selected before training and never test data.
        vrng = torch.Generator().manual_seed(551)
        vt = torch.randint(1, steps + 1, (len(vx),), generator=vrng)
        indices = vp[:, None] + (torch.rand(vy.shape, generator=vrng) * (n - vp[:, None])).long()
        vn = torch.gather(vy, 1, indices)
        keep = torch.rand(vy.shape, generator=vrng) < alpha[vt, None]
        vn = torch.where(keep | (positions < vp[:, None]), vy, vn)
        for epoch in range(epochs):
            losses = []
            for ids in torch.randperm(len(x)).split(128):
                xx, yy, pp = x[ids], y[ids], prefixes[ids]
                if kind == "diffusion":
                    t = torch.randint(1, steps + 1, (len(ids),))
                    indices = pp[:, None] + (torch.rand(yy.shape) * (n - pp[:, None])).long()
                    noisy = torch.gather(yy, 1, indices)
                    keep = torch.rand(yy.shape) < alpha[t, None]
                    noisy = torch.where(keep | (positions < pp[:, None]), yy, noisy)
                    logits = model(xx, noisy, t.float() / steps)
                    loss_tokens = nn.functional.cross_entropy(
                        logits.transpose(1, 2), yy, reduction="none"
                    )
                    mask = positions >= pp[:, None]
                    loss = (loss_tokens * mask).sum() / mask.sum()
                else:
                    position = torch.tensor([rng.integers(int(p), n) for p in pp])
                    noisy = torch.where(positions < position[:, None], yy, -1)
                    logits = model(xx, noisy, position.float() / n)
                    loss = nn.functional.cross_entropy(
                        logits[torch.arange(len(ids)), position],
                        yy[torch.arange(len(ids)), position],
                    )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(float(loss.detach()))
            if epoch % 10 and epoch != epochs - 1:
                continue
            with torch.no_grad():
                if kind == "diffusion":
                    logits = model(vx, vn, vt.float() / steps)
                    tokenloss = nn.functional.cross_entropy(
                        logits.transpose(1, 2), vy, reduction="none"
                    )
                    mask = positions >= vp[:, None]
                    validation = float((tokenloss * mask).sum() / mask.sum())
                else:
                    losses_v = []
                    for position in range(n):
                        ids = vp <= position
                        if not ids.any():
                            continue
                        noisy = torch.where(positions < position, vy[ids], -1)
                        logits = model(vx[ids], noisy, torch.full((int(ids.sum()),), position / n))[
                            :, position
                        ]
                        losses_v.append(nn.functional.cross_entropy(logits, vy[ids, position]))
                    validation = float(torch.stack(losses_v).mean())
            history.append(
                dict(epoch=epoch + 1, train=float(np.mean(losses)), validation=validation)
            )
            if validation < best:
                best = validation
                best_weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
            print(seed, kind, epoch + 1, round(validation, 4), flush=True)
        weights = {"center": center, "scale": scale}
        for i, layer in enumerate((0, 2, 4), 1):
            weights[f"w{i}"] = best_weights[f"layers.{layer}.weight"].T
            weights[f"b{i}"] = best_weights[f"layers.{layer}.bias"]
        metadata = dict(
            schema=1,
            actions=n,
            steps=steps,
            width=width,
            kind=kind,
            seed=seed,
            validation_loss=best,
            training_examples=len(x),
            selection="validation cross entropy; no test access",
        )
        exported = seq.MissionSequenceModel(weights, metadata)
        model.load_state_dict({k: torch.tensor(v) for k, v in best_weights.items()})
        with torch.no_grad():
            expected = model(vx[:4], vn[:4], vt[:4].float() / steps).numpy()
        actual = exported.logits(
            dataset["validation_x"][:4], vn[:4].numpy(), vt[:4].numpy() / steps
        )
        error = float(np.max(abs(expected - actual)))
        if error > 1e-4:
            raise RuntimeError("NumPy export mismatch")
        metadata["export_max_error"] = error
        np.savez_compressed(output / f"{kind}-{seed}.npz", metadata=json.dumps(metadata), **weights)
        return dict(seed=seed, kind=kind, history=history, metadata=metadata)

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--contexts", type=int, default=240)
        parser.add_argument("--epochs", type=int, default=100)
        parser.add_argument("--seeds", type=int, nargs="+", default=[7101, 7102, 7103])
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(4)
        truth = source.recovery_model()
        train = bench.branch_records(truth, 2048, "shared-mode-train-v1")
        validation = bench.branch_records(truth, 512, "shared-mode-validation-v1")
        models = []
        for k in (1, 2, 4, 6):
            for seed in (101, 102, 103):
                model, history = rec.fit_shared_outcomes(
                    truth.actions, train, components=k, seed=seed
                )
                score = rec.joint_log_likelihood(model, validation)
                models.append(
                    (
                        score,
                        model,
                        dict(
                            k=k,
                            seed=seed,
                            validation_log_likelihood=score,
                            training_final_log_likelihood=history[-1],
                        ),
                    )
                )
        _, model, _ = max(models, key=lambda v: v[0])
        model.save(args.output / "shared-model.json")
        np.savez_compressed(args.output / "branches.npz", train=train, validation=validation)
        (args.output / "latent-selection.json").write_text(
            json.dumps([v[2] for v in models], indent=2)
        )
        dataset = {}
        for split, count, offset in (
            ("train", args.contexts, 10000),
            ("validation", max(40, args.contexts // 4), 20000),
        ):
            examples, groups = [], []
            for i in range(count):
                public, _ = bench.context_model(model, offset + i)
                rows = bench.teacher_examples(public, offset + i)
                examples.extend(rows)
                groups.extend([offset + i] * len(rows))
                if i % 40 == 0:
                    print(split, i, "examples", len(examples), flush=True)
            dataset[split + "_x"] = np.stack([row[0] for row in examples])
            dataset[split + "_y"] = np.asarray([row[1] for row in examples], dtype=np.int64)
            dataset[split + "_prefix"] = np.asarray([row[2] for row in examples], dtype=np.int64)
            dataset[split + "_groups"] = np.asarray(groups)
        np.savez_compressed(args.output / "sequences.npz", **dataset)
        results = []
        for seed in args.seeds:
            for kind in ("diffusion", "ar"):
                results.append(fit(dataset, args.output, seed, kind, args.epochs))
        (args.output / "training.json").write_text(json.dumps(results, indent=2))
        for kind in ("diffusion", "ar"):
            selected = min(
                (r for r in results if r["kind"] == kind),
                key=lambda r: r["metadata"]["validation_loss"],
            )
            (args.output / f"{kind}.npz").write_bytes(
                (args.output / f"{kind}-{selected['seed']}.npz").read_bytes()
            )
        print("Saved", args.output, flush=True)

    if __name__ == "__main__":
        main()
