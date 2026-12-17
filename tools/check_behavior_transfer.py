"""Build the map split and replay paired alternatives in separate Linux processes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import random
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, np, plugin, run_case, save, source_files

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_transfer")

    def collect(folder, name):
        spec = next(case for case in scenes.matrix() if case.name == name)
        lane = json.loads((folder / (spec.town + ".json")).read_text())
        out = folder / name
        out.mkdir()
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        # Use the existing exact fork/replay checker with this fixture's intent names.
        result = run_case(
            spec, out, lambda s: scenes.TransferFixture(s, lane), intents=scenes.INTENTS
        )
        save(out / "result.json", result)
        if not result["valid"]:
            raise RuntimeError(f"Invalid replay in {name}")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--maps", type=Path)
        parser.add_argument("--workers", type=int, default=4)
        parser.add_argument("--case")
        args = parser.parse_args()
        logging.basicConfig(level=logging.ERROR)
        root = args.output.resolve()
        if args.case:
            collect(root, args.case)
            return
        if not args.maps or not 1 <= args.workers <= 12:
            parser.error("Supply --maps and 1 to 12 workers")
        root.mkdir(parents=True)

        def sha(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        sources = {str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)}
        maps = {}
        for towns in scenes.SPLITS.values():
            for town in towns:
                path = args.maps / (town + ".xodr")
                target = root / (town + ".json")
                save(target, scenes.extract_lane(path))
                maps[town] = dict(source=sha(path), lane=sha(target))
        cases = {c.name: asdict(c) for c in scenes.matrix()}
        save(
            root / "manifest.json",
            dict(
                source_hashes=sources,
                maps=maps,
                cases=cases,
                splits=scenes.SPLITS,
                intents=scenes.INTENTS,
                repeats=2,
            ),
        )

        def job(name):
            cmd = [sys.executable, __file__, "--output", str(root), "--case", name]
            with (root / (name + ".log")).open("x") as f:
                code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(name, code, flush=True)
            return code

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            failures = sum(code != 0 for code in pool.map(job, cases))
        if failures:
            raise SystemExit(f"{failures} invalid cases")
        save(
            root / "summary.json",
            [json.loads((root / name / "result.json").read_text()) for name in cases],
        )

    if __name__ == "__main__":
        main()
