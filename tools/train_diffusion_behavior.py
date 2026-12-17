"""Train a conditional categorical diffusion policy and a matched classifier.

Requires PyTorch only for this tool. The exported NPZ models run with NumPy in
AVLite; no CUDA dependency or unsafe pickle loading is added to plugin startup.
"""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib.util
    import json
    import time
    from pathlib import Path

    import numpy as np
    import torch
    from torch import nn

    ROOT = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "diffusion_math", ROOT / "planning/discrete_diffusion.py"
    )
    math_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(math_api)

    class Denoiser(nn.Module):
        def __init__(self, width=32, features=None):
            super().__init__()
            self.encoder = nn.Linear(
                len(math_api.FEATURES) if features is None else features, width
            )
            self.hidden = nn.Linear(width * 3 + 4, width)
            self.output = nn.Linear(width, 1)

        def forward(self, x, mask, noisy, t, kind):
            h = self.encoder(x).tanh()
            pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            if kind == "d3pm":
                selected = h[torch.arange(len(x)), noisy]
                t = t[:, None]
                timing = torch.cat([t, t * t, (torch.pi * t).sin(), (torch.pi * t).cos()], 1)
            else:
                selected = torch.zeros_like(pooled)
                timing = torch.zeros((len(x), 4))
            context = torch.cat([pooled, selected, timing], 1)
            z = torch.cat([h, context[:, None, :].expand(-1, x.shape[1], -1)], -1)
            return self.output(self.hidden(z).tanh())[..., 0].masked_fill(~mask, -1e9)

    def tensors(model):
        return {
            f"{name}_{kind}": (
                getattr(model, name).weight.detach().numpy().T.copy()
                if kind == "weight"
                else getattr(model, name).bias.detach().numpy().copy()
            )
            for name in ("encoder", "hidden", "output")
            for kind in ("weight", "bias")
        }

    def corrupt(target, mask, cumulative, steps, generator):
        clean = torch.multinomial(target, 1, generator=generator).squeeze(1)
        t = torch.randint(1, steps + 1, (len(target),), generator=generator)
        random = torch.multinomial(mask.float(), 1, generator=generator).squeeze(1)
        retain = torch.rand(len(target), generator=generator) < cumulative[t]
        return clean, torch.where(retain, clean, random), t

    def train(data, kind, metadata, epochs, seed, model_class=None):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed + 1)
        model = Denoiser(metadata["width"], len(metadata["features"]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
        cumulative = torch.tensor(math_api.schedule(metadata["steps"])[0], dtype=torch.float32)
        batches = {
            s: tuple(torch.from_numpy(data[f"{s}_{k}"]) for k in ("x", "mask", "target"))
            for s in ("train", "validation")
        }
        best_loss, best, best_epoch = float("inf"), None, 0
        history = []
        vx, vm, vy = batches["validation"]
        vg = torch.Generator().manual_seed(992)
        vc, vn, vt = corrupt(vy, vm, cumulative, metadata["steps"], vg)
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            x, mask, target = batches["train"]
            order = torch.randperm(len(x), generator=generator)
            losses = []
            for indices in order.split(96):
                xx, mm, yy = x[indices], mask[indices], target[indices]
                clean, noisy, t = corrupt(yy, mm, cumulative, metadata["steps"], generator)
                logits = model(xx, mm, noisy, t.float() / metadata["steps"], kind)
                loss = (
                    nn.functional.cross_entropy(logits, clean)
                    if kind == "d3pm"
                    else -(yy * logits.log_softmax(1)).sum(1).mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(float(loss.detach()))
            with torch.no_grad():
                logits = model(vx, vm, vn, vt.float() / metadata["steps"], kind)
                validation = float(
                    nn.functional.cross_entropy(logits, vc)
                    if kind == "d3pm"
                    else -(vy * logits.log_softmax(1)).sum(1).mean()
                )
            history.append(
                dict(epoch=epoch, training_loss=float(np.mean(losses)), validation_loss=validation)
            )
            if validation < best_loss:
                best_loss, best_epoch = validation, epoch
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch % 20 == 0:
                print(
                    kind,
                    epoch,
                    "loss",
                    round(float(np.mean(losses)), 4),
                    "validation",
                    round(validation, 4),
                    flush=True,
                )
            if epoch - best_epoch >= 40:
                break
        model.load_state_dict(best)
        weights = tensors(model)
        info = dict(metadata, kind=kind, best_epoch=best_epoch, seed=seed)
        exported = (model_class or math_api.CategoricalDenoiser)(weights, info)
        # Check the exact implementation used by AVLite against the training network.
        with torch.no_grad():
            expected = model(
                vx[:8], vm[:8], vn[:8], vt[:8].float() / metadata["steps"], kind
            ).numpy()
        encoded = exported.encode(vx[:8].numpy(), vm[:8].numpy())
        actual = (
            exported.logits_encoded(
                encoded, vm[:8].numpy(), vn[:8].numpy(), vt[:8].numpy() / metadata["steps"]
            )
            if kind == "d3pm"
            else exported._classifier_logits(encoded)
        )
        parity = float(np.max(abs(expected[vm[:8].numpy()] - actual[vm[:8].numpy()])))
        if parity > 5e-5:
            raise ValueError(f"NumPy export differs from training network: {parity}")
        return (
            weights,
            info,
            dict(
                history=history,
                best_validation_loss=best_loss,
                best_epoch=best_epoch,
                wall_seconds=time.perf_counter() - started,
                numpy_max_logit_error=parity,
            ),
        )

    def evaluate(model, data, split, seed):
        rng = np.random.default_rng(seed)
        selected, supported, regret, timings, entropies = [], [], [], [], []
        for x, mask, target, cost in zip(
            *(data[f"{split}_{key}"] for key in ("x", "mask", "target", "cost"))
        ):
            started = time.perf_counter()
            votes, _ = model.generate(x, mask, rng=rng, draws=24)
            timings.append(time.perf_counter() - started)
            index = int(np.argmax(votes))
            selected.append(cost[index] < 1e3)
            supported.append(target[index] > 0)
            if cost[index] < 1e3:
                regret.append(float(cost[index] - cost.min()))
            positive = votes[votes > 0]
            entropies.append(float(-(positive * np.log(positive)).sum()))
        return dict(
            contexts=len(selected),
            measured_branch_success_rate=float(np.mean(selected)),
            near_optimal_action_rate=float(np.mean(supported)),
            mean_surrogate_regret_on_success=None if not regret else float(np.mean(regret)),
            median_inference_seconds=float(np.median(timings)),
            p95_inference_seconds=float(np.quantile(timings, 0.95)),
            mean_proposal_entropy=float(np.mean(entropies)),
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=160)
        parser.add_argument("--seed", type=int, default=1027)
        args = parser.parse_args()
        if not 1 <= args.epochs <= 2000:
            parser.error("Invalid epoch count")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        manifest = json.loads(args.data.with_suffix(".json").read_text())
        sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
        if sha != manifest["dataset_sha256"]:
            raise ValueError("Dataset digest mismatch")
        groups = [set(s["geometry_ids"]) for s in manifest["splits"].values()]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
            raise ValueError("Geometry leakage between splits")
        args.output.mkdir(parents=True, exist_ok=False)
        with np.load(args.data, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        metadata = dict(
            schema=1,
            features=list(math_api.FEATURES),
            width=32,
            steps=12,
            dataset_sha256=sha,
            teacher=manifest["teacher"],
            split_geometry_ids=manifest["splits"],
            training_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        report = dict(
            torch=torch.__version__,
            device="cpu",
            seed=args.seed,
            dataset_sha256=sha,
            splits=manifest["splits"],
            models={},
        )
        for kind in ("d3pm", "classifier"):
            weights, info, metrics = train(data, kind, metadata, args.epochs, args.seed)
            path = args.output / f"{kind}.npz"
            np.savez_compressed(path, **weights, metadata=np.array(json.dumps(info)))
            model = math_api.CategoricalDenoiser.load(path)
            metrics["validation"] = evaluate(model, data, "validation", args.seed + 7)
            metrics["test"] = evaluate(model, data, "test", args.seed + 8)
            metrics["checkpoint_sha256"] = model.digest
            report["models"][kind] = metrics
            (args.output / "training.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(kind, metrics["test"], flush=True)

    if __name__ == "__main__":
        main()
