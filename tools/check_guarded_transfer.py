"""Replay departures with the same layouts and observations but an extra gap check."""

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
    from check_behavior_transfer import scenes

    guarded = importlib.import_module(plugin.__name__ + ".scenarios.guarded_transfer")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(path):
        return json.loads(path.read_text())

    def collect(matrix, root, spec):
        path = matrix / (spec.town + ".json")
        if sha(path) != read(matrix / "manifest.json")["maps"][spec.town]["lane"]:
            raise ValueError("Unexpected lane geometry")
        original = read(matrix / spec.name / "result.json")
        if not original["valid"] or original["case"] != asdict(spec):
            raise ValueError("Unexpected reference case")
        lane = read(path)
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        out = root / spec.name
        out.mkdir()
        result = run_case(
            spec, out, lambda s: guarded.GuardedTransferFixture(s, lane), intents=scenes.INTENTS
        )
        save(out / "result.json", result)
        if not result["valid"] or any(
            a["intent"] != b["intent"] or a["features"] != b["features"]
            for a, b in zip(original["outcomes"], result["outcomes"], strict=True)
        ):
            raise ValueError(f"Unmatched departure {spec.name}")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--matrix", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
        parser.add_argument("--case")
        args = parser.parse_args()
        logging.basicConfig(level=logging.ERROR)
        root, matrix = args.output.resolve(), args.matrix.resolve()
        cases = {c.name: c for c in scenes.matrix() if c.family == "exit"}
        if args.case:
            collect(matrix, root, cases[args.case])
            return
        if not cases:
            raise ValueError("Missing departure cases")
        original = read(matrix / "manifest.json")
        for path, expected in original["source_hashes"].items():
            if sha(ROOT / path) != expected:
                raise ValueError(f"Simulation source changed: {path}")
        root.mkdir(parents=True)
        save(
            root / "manifest.json",
            dict(
                reference=sha(matrix / "manifest.json"),
                cases=list(cases),
                repeats=2,
                intents=scenes.INTENTS,
                source_hashes={str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)},
            ),
        )

        def job(name):
            cmd = [
                sys.executable,
                __file__,
                "--matrix",
                str(matrix),
                "--output",
                str(root),
                "--case",
                name,
            ]
            with (root / (name + ".log")).open("x") as f:
                code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(name, code, flush=True)
            return code

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            failures = sum(code != 0 for code in pool.map(job, cases))
        if failures:
            raise SystemExit(f"{failures} invalid departures")
        save(root / "summary.json", [read(root / name / "result.json") for name in cases])

    if __name__ == "__main__":
        main()
