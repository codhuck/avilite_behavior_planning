"""Train masked D3PM and AR repairs on exactly the same geometric targets.

PyTorch is optional at runtime. Checkpoints are selected using validation only;
the saved test split is not opened by this training program.
"""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self, width=64):
            super().__init__()
            self.encoder = nn.Linear(43, width)
            self.decoder = nn.Linear(width + 32, width)
            self.output = nn.Linear(width, 12)
            self.scope = nn.Linear(width, 3)

        def forward(self, x, noisy, old, mask, t):
            def hot(a):
                h = nn.functional.one_hot(a.clamp(min=0), 3).float()
                h[a < 0] = 0
                return h.flatten(1)

            h = torch.tanh(self.encoder(x))
            tt = t[:, None]
            timing = torch.cat((tt, tt**2, torch.sin(torch.pi * tt), torch.cos(torch.pi * tt)), 1)
            z = torch.cat((h, hot(noisy), hot(old), mask.float(), timing), 1)
            return self.output(torch.tanh(self.decoder(z))).reshape(-1, 4, 3), self.scope(h)

    def corruption(y, old, mask, kind, generator):
        if kind == "diffusion":
            t = torch.randint(1, 9, (len(y),), generator=generator)
            alpha = torch.cos(torch.linspace(0, torch.pi / 2, 9)) ** 2
            alpha[-1] = 0
            keep = torch.rand(y.shape, generator=generator) < alpha[t, None]
            noisy = torch.where(keep, y, torch.randint(0, 3, y.shape, generator=generator))
            return torch.where(mask, noisy, old), t / 8, mask
        ranks = torch.rand(y.shape, generator=generator).masked_fill(~mask, -1)
        pos = ranks.argmax(1)
        before = torch.arange(4)[None, :] < pos[:, None]
        noisy = torch.where(~mask, old, torch.where(before, y, -1))
        selected = (torch.arange(4)[None, :] == pos[:, None]) & mask
        return noisy, pos.float() / 4, selected

    def fit(data, output, kind, seed, epochs, digest):
        torch.manual_seed(seed)
        center = data["train_x"].mean(0)
        scale = np.maximum(data["train_x"].std(0), 0.1)
        tensors = {}
        for split in ("train", "validation"):
            tensors[split] = tuple(
                torch.as_tensor(
                    (data[split + "_x"] - center) / scale if key == "x" else data[split + "_" + key]
                )
                for key in ("x", "old", "mask", "y", "scope")
            )
        model = Network()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        generator = torch.Generator().manual_seed(seed + 1)
        vx, vo, vm, vy, vs = tensors["validation"]
        vn, vt, vl = corruption(vy, vo, vm, kind, torch.Generator().manual_seed(551))
        best, weights, history = float("inf"), None, []
        for epoch in range(epochs):
            x, old, mask, y, scope = tensors["train"]
            for ids in torch.randperm(len(x), generator=generator).split(128):
                noisy, t, loss_mask = corruption(y[ids], old[ids], mask[ids], kind, generator)
                logits, scope_logits = model(x[ids], noisy, old[ids], mask[ids], t)
                loss = nn.functional.cross_entropy(logits.transpose(1, 2), y[ids], reduction="none")
                loss = (loss * loss_mask).sum() / loss_mask.sum().clamp(
                    min=1
                ) + 0.3 * nn.functional.cross_entropy(scope_logits, scope[ids])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            if epoch % 10 == 0 or epoch == epochs - 1:
                with torch.no_grad():
                    logits, sl = model(vx, vn, vo, vm, vt)
                    losses = nn.functional.cross_entropy(
                        logits.transpose(1, 2), vy, reduction="none"
                    )
                    validation = float(
                        (losses * vl).sum() / vl.sum().clamp(min=1)
                        + 0.3 * nn.functional.cross_entropy(sl, vs)
                    )
                    accuracy = float((sl.argmax(1) == vs).float().mean())
                history.append(
                    dict(epoch=epoch, validation_loss=validation, scope_accuracy=accuracy)
                )
                if validation < best:
                    best = validation
                    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        arrays = dict(center=center, scale=scale)
        for layer in ("encoder", "decoder", "output", "scope"):
            arrays[layer + "_weight"] = weights[layer + ".weight"].T
            arrays[layer + "_bias"] = weights[layer + ".bias"]
        metadata = dict(
            schema=1,
            kind=kind,
            features=43,
            width=64,
            steps=8,
            seed=seed,
            data_sha256=digest,
            validation_loss=best,
            supervision="finite geometric repair teacher; no physical outcome training",
        )
        np.savez_compressed(output / f"{kind}-{seed}.npz", metadata=json.dumps(metadata), **arrays)
        (output / f"{kind}-{seed}.json").write_text(json.dumps(history, indent=2) + "\n")
        print(kind, seed, "best validation loss", best, flush=True)

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=150)
        parser.add_argument("--seeds", type=int, nargs="+", default=[71, 72, 73])
        args = parser.parse_args()
        if args.epochs < 1:
            parser.error("epochs must be positive")
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(2)
        digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
        with np.load(args.data, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files if k.startswith(("train_", "validation_"))}
        for seed in args.seeds:
            for kind in ("diffusion", "ar"):
                fit(data, args.output, kind, seed, args.epochs, digest)

    if __name__ == "__main__":
        main()
