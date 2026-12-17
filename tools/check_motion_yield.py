"""Compare early and reactive yielding from matching moving checkpoints."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import random
    from collections import Counter
    from pathlib import Path

    from check_behavior_counterfactuals import np, plugin, run_case, save
    from collect_motion_choices import read, scenes, sha
    from train_motion_choices import choice, evaluate

    walkers = importlib.import_module(plugin.__name__ + ".scenarios.motion_yield")

    def run(spec, root, matrix):
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        folder = root / spec.name
        folder.mkdir(exist_ok=True)
        path = matrix / (spec.town + ".json")
        if sha(path) != read(matrix / "manifest.json")["maps"][spec.town]["geometry"]:
            raise ValueError("Changed geometry")
        lane = read(path)
        r = run_case(
            spec, folder, lambda s: walkers.CrossingFixture(s, lane), intents=("early", "reactive")
        )
        save(folder / "result.json", r)
        if not r["valid"]:
            raise RuntimeError(f"Invalid fork in {spec.name}")
        print(spec.name, r["winner"], [round(o["elapsed"], 2) for o in r["outcomes"]], flush=True)
        return r

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--matrix", type=Path, required=True)
        ap.add_argument("--output", type=Path, required=True)
        ap.add_argument("--case", choices=[s.name for s in walkers.crossings()])
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output
        root.mkdir(parents=True)
        rows = {
            split: [
                run(s, root, args.matrix)
                for s in walkers.crossings()
                if s.town in towns and (not args.case or args.case == s.name)
            ]
            for split, towns in scenes.SPLIT.items()
        }
        if args.case:
            return
        models = {}
        for mode in ("scene", "direct", "paired"):
            models[mode] = max(
                (choice.fit(rows["train"], "crosswalk", mode, p) for p in (0.5, 5.0, 50.0)),
                key=lambda m: (evaluate(rows["validation"], m)[0]["utility"], m["penalty"]),
            )
        save(root / "models.json", models)
        report = {}
        for name, model in {**models, "early": "early", "reactive": "reactive"}.items():
            metrics, decisions = evaluate(rows["test"], model)
            report[name] = dict(metrics=metrics, decisions=decisions)
            print(name, metrics, Counter(decisions))
        save(root / "report.json", report)

    if __name__ == "__main__":
        main()
