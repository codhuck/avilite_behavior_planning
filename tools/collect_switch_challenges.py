"""Fork two AVLite continuations per condition. Keep failures and verify matched prefixes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import random
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, digest, fork_run, np, plugin, save, winner
    from collect_motion_choices import read, scenes, sha

    challenges = importlib.import_module(plugin.__name__ + ".scenarios.switch_challenges")

    def design():
        return {s.name: s for s in (*challenges.walkers(), *challenges.buses())}

    def collect(root, s):
        random.seed(s.seed)
        np.random.seed(s.seed)
        folder = root / s.name
        folder.mkdir(exist_ok=True)
        crossing = isinstance(s, challenges.WalkerScript)
        intents = ("early", "reactive") if crossing else scenes.INTENTS
        fixture = challenges.WalkerFixture if crossing else scenes.MotionFixture
        f = fixture(s, read(root / (s.town + ".json")))
        try:
            prefix = f.prepare_checkpoint()
            save(folder / "checkpoint.json", prefix)
            token = digest(prefix)
            repeats = 2 if s.seed in (93100, 93200) and not s.ack else 1
            outcomes = []
            for action in intents:
                runs = [fork_run(f, action, folder / f"{action}-{n}.json") for n in range(repeats)]
                if any(
                    not r["valid"] or r["checkpoint_hash"] != token or r != runs[0] for r in runs
                ):
                    raise RuntimeError(f"Invalid continuation in {folder}")
                outcomes.append(
                    {k: v for k, v in runs[0].items() if k not in ("history", "telemetry")}
                )
            a, b = outcomes
            if (
                digest(f.checkpoint()) != token
                or a["features"] != b["features"]
                or a["rng_hash"] != b["rng_hash"]
            ):
                raise RuntimeError("Unmatched fork")
            result = dict(
                name=s.name,
                case=asdict(s),
                domain="crosswalk" if crossing else "motion",
                repeats=repeats,
                valid=True,
                outcomes=outcomes,
                winner=winner(outcomes),
            )
            tmp = folder / "result.tmp"
            save(tmp, result)
            tmp.replace(folder / "result.json")
            print(s.name, result["winner"], [round(o["elapsed"], 2) for o in outcomes], flush=True)
        finally:
            f.ex.stop()

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--maps", type=Path, required=True)
        ap.add_argument("--output", type=Path, required=True)
        ap.add_argument("--workers", type=int, choices=range(1, 7), default=3)
        ap.add_argument("--case")
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        specs = design()
        manifest = root / "manifest.json"
        sources = {
            str(p.relative_to(ROOT)): sha(p)
            for folder in ("planning", "execution", "scenarios")
            for p in sorted((ROOT / folder).glob("*.py"))
        }
        sources["tools/collect_switch_challenges.py"] = sha(Path(__file__))
        meta = dict(cases={k: asdict(v) for k, v in specs.items()}, sources=sources, maps={})
        for town, length in challenges.LENGTHS.items():
            path = args.maps / (town + ".xodr")
            target = root / (town + ".json")
            if not manifest.exists():
                save(target, scenes.segment(path, length))
            meta["maps"][town] = dict(geometry=sha(target), source=sha(path))
        if manifest.exists() and read(manifest) != meta:
            raise RuntimeError("Cannot mix protocols or changed source files")
        if args.case:
            collect(root, specs[args.case])
            return
        save(manifest, meta)

        def job(name):
            if not (root / name / "result.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--maps",
                        args.maps,
                        "--output",
                        root,
                        "--case",
                        name,
                    ],
                    check=True,
                )

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(job, specs))
        save(root / "summary.json", [read(root / name / "result.json") for name in specs])

    if __name__ == "__main__":
        main()
