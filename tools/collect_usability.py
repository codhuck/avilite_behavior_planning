"""Collect complete action outcomes, rather than analytic mission-cost labels."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--branches", type=Path, default=ROOT / "data/behavior_diffusion/branches.json"
        )
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--fresh", action="store_true", help="Freeze and run unseen geometries")
        parser.add_argument("--counts", type=int, nargs=3, default=[24, 12, 12])
        parser.add_argument("--seed", type=int, default=8127)
        args = parser.parse_args()
        p = load_plugin()
        module = importlib.import_module(p.__name__ + ".scenarios.usability_data")
        if args.fresh:
            module.collect_fresh_usability(args.output, tuple(args.counts), args.seed)
        else:
            module.collect_usability(args.branches, args.output)
