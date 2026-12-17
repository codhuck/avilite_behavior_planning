"""Collect paired continuations and repeat one complete traffic group per split."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import random
    import subprocess
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import (
        ROOT,
        digest,
        fork_run,
        np,
        plugin,
        save,
        source_files,
    )

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.motion_choices")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(p):
        return json.loads(p.read_text())

    def collect(root, s):
        random.seed(s.seed)
        np.random.seed(s.seed)
        p = root / s.name
        p.mkdir(exist_ok=True)
        fixture = scenes.MotionFixture(s, read(root / (s.town + ".json")))
        try:
            snap = fixture.prepare_checkpoint()
            token = digest(snap)
            save(p / "checkpoint.json", snap)
            data = []
            repeats = 2 if s.seed in (73100, 73131, 73144) else 1
            for action in scenes.INTENTS:
                rows = [
                    fork_run(fixture, action, p / f"{action}-{i}.json", timeout=180)
                    for i in range(repeats)
                ]
                if any(
                    not r["valid"] or r["checkpoint_hash"] != token or r != rows[0] for r in rows
                ):
                    raise ValueError("Invalid continuation or repeat")
                data.append({k: v for k, v in rows[0].items() if k not in ("history", "telemetry")})
            if (
                data[0]["features"] != data[1]["features"]
                or data[0]["rng_hash"] != data[1]["rng_hash"]
                or token != digest(fixture.checkpoint())
            ):
                raise ValueError("Checkpoint changed")
            save(
                p / "result.json", dict(case=asdict(s), valid=True, repeats=repeats, outcomes=data)
            )
        finally:
            fixture.ex.stop()

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--output", type=Path, required=True)
        ap.add_argument("--maps", type=Path)
        ap.add_argument("--workers", type=int, default=6, choices=range(1, 13))
        ap.add_argument("--case")
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        spec = {s.name: s for s in scenes.cases()}
        if args.case:
            collect(root, spec[args.case])
            return
        if not args.maps:
            ap.error("Supply --maps")
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "manifest.json"
        if not manifest.exists():
            maps = {}
            for group in scenes.SPLIT.values():
                for town in group:
                    path = args.maps / (town + ".xodr")
                    target = root / (town + ".json")
                    save(target, scenes.segment(path))
                    maps[town] = dict(raw=sha(path), geometry=sha(target))
            save(
                manifest,
                dict(
                    maps=maps,
                    split=scenes.SPLIT,
                    cases={k: asdict(v) for k, v in spec.items()},
                    sources={str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)},
                ),
            )
        meta = read(manifest)
        if any(sha(ROOT / p) != h for p, h in meta["sources"].items()) or any(
            sha(root / (t + ".json")) != v["geometry"] for t, v in meta["maps"].items()
        ):
            raise ValueError("Source or geometry changed, use a new directory")

        def job(name):
            if (root / name / "result.json").exists():
                return 0
            before = time.monotonic()
            with (root / (name + ".log")).open("a") as f:
                code = subprocess.call(
                    [sys.executable, __file__, "--output", str(root), "--case", name],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            print(name, code, round(time.monotonic() - before, 1), flush=True)
            return code

        with ThreadPoolExecutor(args.workers) as pool:
            errors = sum(x != 0 for x in pool.map(job, spec))
        if errors:
            raise SystemExit(f"{errors} invalid cases")
        save(root / "summary.json", [read(root / name / "result.json") for name in spec])

    if __name__ == "__main__":
        main()
