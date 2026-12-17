"""Train urban D3PM and a matched classifier on an explicit routing surrogate.

This is supervised initialization, not learning from CARLA success labels and
not evidence that diffusion beats graph search. No episode IDs are features.
"""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    from pathlib import Path

    import numpy as np
    import torch
    from _bootstrap import load_plugin
    from train_diffusion_behavior import train

    def dataset(api, seed, count):
        rng = np.random.default_rng(seed)
        xs, masks, targets = [], [], []
        for _ in range(count):
            remaining = float(rng.uniform(20, 180))
            options = []
            for i in range(3):
                length = float(rng.uniform(20, 600))
                turns = float(rng.uniform(0, 10))
                speed = float(rng.uniform(3, 10))
                options.append(
                    api.RouteChoice(
                        str(i),
                        length,
                        length / speed + 2 * turns + 5,
                        bool(rng.random() < 0.35),
                        float(rng.integers(0, 6)),
                        float(rng.uniform(5, 30)),
                        turns,
                    )
                )
            options.append(api.RouteChoice("wait", 0, 2, False, wait=True))
            rng.shuffle(options)
            snapshot = api.UrbanSnapshot(0, "training", 1, 1, remaining, 0, True, tuple(options))
            x, mask = api.route_inputs(snapshot)
            cost = np.array([api.route_cost(c) for c in options])
            cost[~mask] = np.inf
            target = np.zeros(len(options), dtype=np.float32)
            target[np.argmin(cost)] = 1
            xs.append(x)
            masks.append(mask)
            targets.append(target)
        return np.array(xs), np.array(masks), np.array(targets)

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=100)
        parser.add_argument("--seed", type=int, default=1207)
        args = parser.parse_args()
        if not 1 <= args.epochs <= 500:
            parser.error("epochs must be in [1, 500]")
        api = importlib.import_module(load_plugin().__name__ + ".planning.urban_recourse")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        args.output.mkdir(parents=True, exist_ok=False)
        data = {}
        for split, offset, size in (("train", 0, 2400), ("validation", 1, 400), ("test", 2, 400)):
            for key, value in zip(("x", "mask", "target"), dataset(api, args.seed + offset, size)):
                data[f"{split}_{key}"] = value
        path = args.output / "contexts.npz"
        np.savez_compressed(path, **data)
        metadata = dict(
            schema=1,
            features=list(api.URBAN_FEATURES),
            steps=12,
            width=32,
            selection_estimator="posterior_mean",
            domain="urban_route_recourse",
            teacher="minimum observed route ETA + density/turn costs; wait penalty 180; no CARLA outcomes",
            dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            training_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            torch_version=torch.__version__,
        )
        report = dict(metadata=metadata, models={})
        for kind in ("d3pm", "classifier"):
            weights, info, metrics = train(
                data, kind, metadata, args.epochs, args.seed, model_class=api.UrbanRouteDenoiser
            )
            checkpoint = args.output / (kind + ".npz")
            np.savez_compressed(checkpoint, **weights, metadata=np.array(json.dumps(info)))
            model = api.UrbanRouteDenoiser.load(checkpoint)
            correct, elapsed = [], []
            import time

            for x, mask, target in zip(data["test_x"], data["test_mask"], data["test_target"]):
                started = time.perf_counter()
                votes, _ = model.generate(x, mask, rng=np.random.default_rng(args.seed), draws=32)
                elapsed.append(time.perf_counter() - started)
                correct.append(int(np.argmax(votes)) == int(np.argmax(target)))
            metrics.update(
                heldout_surrogate_agreement=float(np.mean(correct)),
                p95_inference_seconds=float(np.quantile(elapsed, 0.95)),
                checkpoint_sha256=model.digest,
            )
            report["models"][kind] = metrics
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
            print(kind, metrics["heldout_surrogate_agreement"], flush=True)

    if __name__ == "__main__":
        main()
