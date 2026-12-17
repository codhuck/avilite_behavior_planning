"""Sequential CARLA physics checks of the retained cancellation failure.

No process forks or claim of identical physics states. Ground-truth tracks and
kinematic NPCs; each run leases and restores a dedicated server independently.
"""

# ruff: noqa: E402 -- explicit checkout and BLAS limits before plugin imports
if not __name__.startswith("avlite.plugins."):
    import os

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import sys
    import time
    import traceback
    from dataclasses import asdict, replace
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin
    from _sources import source_files
    from check_behavior_counterfactuals import encode

    plugin = load_plugin()
    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_counterfactuals")
    backend = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices_carla")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--port", type=int, default=2100)
        args = parser.parse_args()
        if args.output.exists():
            parser.error("Choose a new output directory")
        args.output.mkdir(parents=True)
        logging.basicConfig(level=logging.ERROR)
        case = next(
            c
            for c in scenes.transition_cases()
            if c.name == "transition-200-continuous-0-reactive-1"
        )
        manifest = dict(
            case=asdict(case),
            backend="CARLA",
            repeats=2,
            initial_state="fresh sequential resets, not identical process snapshots",
            observations="ground_truth",
            npc_motion="kinematic script",
            source_hashes={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source_files(ROOT)
            },
        )
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        results = []
        for guard in (False, True):
            for repeat in range(2):
                name = f"guard-{int(guard)}-repeat-{repeat}"
                session, fixture = backend.ChoiceCarlaSession(args.port), None
                started = time.monotonic()
                try:
                    session.start()
                    spec = replace(
                        case, allow_rejoin=True, timed_clearance=True, cancellation_clearance=guard
                    )
                    fixture = scenes.CounterfactualFixture(spec)
                    fixture.ex.world = session.create_world(fixture.ex)
                    fixture.prepare_checkpoint()
                    fixture.intervene("request_bypass")
                    result = fixture.finish()
                    result["collision_events"] = list(session.bridge.contacts)
                    result["safe_completion"] &= not bool(result["collision_events"])
                    result["carla_version"] = session.session.version
                except Exception:
                    result = dict(safe_completion=False, error=traceback.format_exc())
                finally:
                    if fixture is not None:
                        fixture.ex.stop()
                    try:
                        session.close()
                    except Exception:
                        result["cleanup_error"] = traceback.format_exc()
                        result["safe_completion"] = False
                result.update(
                    name=name, cancellation_clearance=guard, wall_seconds=time.monotonic() - started
                )
                (args.output / f"{name}.json").write_text(
                    json.dumps(result, default=encode, allow_nan=False)
                )
                row = {k: v for k, v in result.items() if k not in {"history", "telemetry"}}
                results.append(row)
                (args.output / "summary.json").write_text(
                    json.dumps(dict(finished=len(results), total=4, runs=results), indent=2)
                )
                print(json.dumps(row), flush=True)
        return int(not all(r["safe_completion"] for r in results if r["cancellation_clearance"]))

    if __name__ == "__main__":
        raise SystemExit(main())
