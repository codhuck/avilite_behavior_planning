"""Sequential CARLA checks of declared traffic and blockage cases.

Both speed-preparation variants use cancellation and recovery guards. No fork,
camera inference or independent NPC policy: this checks ego physics integration.
"""

# ruff: noqa: E402 -- load the explicit checkout after limiting numeric threads
if not __name__.startswith("avlite.plugins."):
    import os

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import time
    import traceback
    from dataclasses import asdict, replace
    from pathlib import Path

    from _bootstrap import load_plugin
    from _sources import source_files
    from check_behavior_counterfactuals import encode

    ROOT = Path(__file__).resolve().parents[1]
    plugin = load_plugin()
    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_dynamics")
    backend = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices_carla")

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--port", type=int, default=2100)
        parser.add_argument("--cases", nargs="+", help="Subset of the declared cases")
        comparison = parser.add_mutually_exclusive_group()
        comparison.add_argument("--compare-admission", action="store_true")
        comparison.add_argument("--compare-gap", action="store_true")
        comparison.add_argument(
            "--compare-deadline",
            type=float,
            metavar="SECONDS",
            help="Compare the original gap policy with scheduled, staged entry",
        )
        parser.add_argument("--wide-clearance", action="store_true")
        parser.add_argument(
            "--staged-only", action="store_true", help="Repeat only the scheduled arm"
        )
        args = parser.parse_args()
        if (args.wide_clearance or args.staged_only) and args.compare_deadline is None:
            parser.error("Route controls require --compare-deadline")
        if args.compare_deadline is not None and not 1 < args.compare_deadline <= 80:
            parser.error("Deadline must fall after the checkpoint and within 80 seconds")
        if args.output.exists():
            parser.error("Choose a new output directory")
        args.output.mkdir(parents=True)
        logging.basicConfig(level=logging.ERROR)
        names = {"acceleration-7", "braking-13", "crossing-7-0.8", "crossing-12-1.6"}
        cases = [c for c in scenes.dynamic_behavior_cases() if c.name in names]
        if args.compare_gap:
            cases = scenes.opportunity_cases() + cases
            names = {c.name for c in cases}
        if args.compare_deadline is not None:
            cases = scenes.opportunity_cases()
            names = {c.name for c in cases}
        if args.cases:
            if len(set(args.cases)) != len(args.cases) or set(args.cases) - names:
                parser.error("Select unique cases from the declared representatives")
            cases = [c for c in cases if c.name in args.cases]
        specs = [replace(c, smooth_cancellation=s) for c in cases for s in (False, True)]
        if args.compare_admission:
            specs = [
                replace(c, smooth_cancellation=True, admission_guard=a)
                for c in cases
                for a in (False, True)
            ]
        variable = "admission_guard" if args.compare_admission else "smooth_cancellation"
        if args.compare_gap:
            variable = "sustained_gap"
            specs = [
                replace(c, smooth_cancellation=True, admission_guard=True, sustained_gap=g)
                for c in cases
                for g in (False, True)
            ]
        if args.compare_deadline is not None:
            variable = "stage_approach"
            specs = [
                replace(
                    c,
                    sustained_gap=True,
                    mission_deadline=args.compare_deadline if staged else None,
                    compact_bypass=staged,
                    stage_approach=staged,
                    wide_clearance=staged and args.wide_clearance,
                )
                for c in cases
                for staged in ((True,) if args.staged_only else (False, True))
            ]
        manifest = dict(
            cases=[asdict(c) for c in specs],
            evaluation_deadline=args.compare_deadline,
            backend="CARLA",
            comparison="admission" if args.compare_admission else variable,
            initial_state="sequential resets, not identical snapshots",
            observations="ground_truth",
            npc_motion="kinematic script",
            repeats=1,
            source_hashes={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source_files(ROOT)
            },
        )
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        results = []
        for case in specs:
            name = f"{case.name}-smooth-{int(case.smooth_cancellation)}"
            if args.compare_admission:
                name = f"{case.name}-admission-{int(case.admission_guard)}"
            if args.compare_gap:
                name = f"{case.name}-gap-{int(case.sustained_gap)}"
            if args.compare_deadline is not None:
                name = f"{case.name}-staged-{int(case.stage_approach)}"
            session, fixture = backend.ChoiceCarlaSession(args.port), None
            started = time.monotonic()
            try:
                session.start()
                fixture = scenes.DynamicBehaviorFixture(case)
                fixture.ex.world = session.create_world(fixture.ex)
                fixture.prepare_checkpoint()
                fixture.intervene("request_bypass")
                result = fixture.finish()
                result["collision_events"] = list(session.bridge.contacts)
                result["safe_completion"] &= not bool(result["collision_events"])
                result["on_time"] &= result["safe_completion"]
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
                    result["safe_completion"] = result["on_time"] = False
            if args.compare_deadline is not None:
                result["on_time"] = (
                    result["safe_completion"]
                    and result["elapsed"] + case.decision_time <= args.compare_deadline + 1e-9
                )
                result["evaluation_deadline"] = args.compare_deadline
            result.update(name=name, case=asdict(case), wall_seconds=time.monotonic() - started)
            (args.output / f"{name}.json").write_text(
                json.dumps(result, default=encode, allow_nan=False)
            )
            row = {k: v for k, v in result.items() if k not in {"history", "telemetry"}}
            results.append(row)
            (args.output / "summary.json").write_text(
                json.dumps(dict(finished=len(results), total=len(specs), runs=results), indent=2)
            )
            print(json.dumps(row), flush=True)
        return int(
            not all(r.get("on_time", r["safe_completion"]) for r in results if r["case"][variable])
        )

    if __name__ == "__main__":
        raise SystemExit(main())
