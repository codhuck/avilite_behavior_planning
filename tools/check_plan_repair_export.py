"""Check exported NumPy inference against the trained PyTorch architecture."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import sys
    import types
    from pathlib import Path

    import numpy as np
    import torch
    from train_plan_repair import Network

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--models", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        # Numerical inference has no AVLite or CARLA imports. Load that package
        # alone so this check can run in the optional training environment.
        name = "repair_export_check"
        package = types.ModuleType(name)
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "planning")]
        sys.modules[name] = package
        runtime = importlib.import_module(name + ".repair_model")
        records = []
        for path in sorted(args.models.glob("*.npz")):
            model = runtime.RepairModel.load(path)
            net = Network()
            weights = model.weights
            net.load_state_dict(
                {
                    layer + suffix: torch.tensor(
                        weights[layer + key].T.copy()
                        if key == "_weight"
                        else weights[layer + key].copy()
                    )
                    for layer in ("encoder", "decoder", "output", "scope")
                    for suffix, key in ((".weight", "_weight"), (".bias", "_bias"))
                }
            )
            rng = np.random.default_rng(2026)
            x = rng.normal(size=(32, 43)).astype(np.float32)
            old = rng.integers(0, 3, (32, 4))
            noisy = rng.integers(-1, 3, (32, 4))
            mask = rng.random((32, 4)) > 0.5
            t = rng.random(32).astype(np.float32)
            with torch.no_grad():
                logits, scopes = net(
                    torch.tensor((x - weights["center"]) / weights["scale"]),
                    torch.tensor(noisy),
                    torch.tensor(old),
                    torch.tensor(mask),
                    torch.tensor(t),
                )
            actual = model.logits(model.encode(x), noisy, old, mask, t)
            actual_scope = model.encode(x) @ weights["scope_weight"] + weights["scope_bias"]
            np.testing.assert_allclose(actual, logits.numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(actual_scope, scopes.numpy(), atol=1e-5, rtol=1e-5)
            records.append(
                dict(
                    model=path.name,
                    sha256=model.digest,
                    logit_max_error=float(np.max(abs(actual - logits.numpy()))),
                    scope_max_error=float(np.max(abs(actual_scope - scopes.numpy()))),
                )
            )
        if not records:
            raise RuntimeError("No checkpoints found")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(records, stream, indent=2)
        print(json.dumps(records, indent=2))

    if __name__ == "__main__":
        main()
