"""Measure crossing response with CARLA ego and byte-matched traffic observations."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import itertools
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from _bootstrap import load_plugin

    def main():
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("source", type=Path)
        cli.add_argument("output", type=Path)
        cli.add_argument("--port", type=int, default=2290)
        cli.add_argument("--prepare-only", action="store_true")
        args = cli.parse_args()
        plugin = load_plugin()
        pair = importlib.import_module(plugin.__name__ + ".scenarios.controller_pair")
        runner = importlib.import_module(plugin.__name__ + ".scenarios.runner")
        identity = runner.source_identity()
        cases = itertools.product(
            [821, 934], ["stopped_bus", "queue_spillback"], ["together", "curb", "staggered"]
        )
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = args.output / "sources.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Sources changed; start a separate batch")
        runner.write_json(manifest, identity)
        for i, (seed, case, mode) in enumerate(cases):
            name = f"{case}_{seed}_{mode}"
            folder = args.source / name / f"{case}-{seed}-10"
            spec, layout, ref, tracks = pair.load_trial(folder, args.port)
            if (
                spec.seed != seed
                or layout["case"] != case
                or layout["walker_trial"]["mode"] != mode
            ):
                raise ValueError("Trial labels do not match source")
            if args.prepare_only:
                print(name, len(tracks))
                continue
            for arm in ("baseline", "ramp") if i % 2 == 0 else ("ramp", "baseline"):
                path = args.output / name / arm
                if path.exists():
                    prev = json.loads((path / "result.json").read_text())
                    if (
                        prev["status"] not in ("passed", "failed")
                        or prev["controller_arm"] != arm
                        or prev["recorded_trace"] != ref["trace_sha256"]
                        or runner.sha256(path / "trace.jsonl") != prev["trace_sha256"]
                    ):
                        raise ValueError(f"Inspect incomplete trial {path}")
                    continue
                print("START", name, arm, flush=True)
                result = runner.run_scenario(
                    spec,
                    path,
                    identity=identity,
                    sampled=dict(
                        controller=arm,
                        source_trace=ref["trace_sha256"],
                        layout_sha256=runner.sha256(folder / "layout.json"),
                    ),
                    backend_factory=lambda s: pair.CrossingReplay(s, layout, ref, tracks, arm),
                )
                print("END", name, arm, result["status"], result["failures"], flush=True)
                if result["status"] == "error":
                    raise RuntimeError(result["failures"])
        if runner.source_identity() != identity:
            raise ValueError("Source changed during batch")

    if __name__ == "__main__":
        main()
