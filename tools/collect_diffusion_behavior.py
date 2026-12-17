"""Collect native AVLite parking outcomes and grouped diffusion training data."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").exists():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--counts", type=int, nargs=3, default=[96, 24, 24])
        parser.add_argument("--contexts", type=int, nargs=3, default=[2400, 400, 400])
        parser.add_argument("--existing-branches", type=Path)
        args = parser.parse_args()
        if min(args.counts) < 4 or max(args.counts) > 1000 or min(args.contexts) < 1:
            parser.error("Invalid dataset sizes")
        plugin = load_plugin()
        module = importlib.import_module(plugin.__name__ + ".scenarios.diffusion_data")
        if args.existing_branches:
            records = json.loads(args.existing_branches.read_text())["records"]
            args.output.mkdir(parents=True, exist_ok=False)
        else:
            records = module.collect_branches(args.output, counts=tuple(args.counts))
        module.build_dataset(records, args.output / "dataset.npz", contexts=tuple(args.contexts))
        print(args.output / "dataset.npz", flush=True)

    if __name__ == "__main__":
        main()
