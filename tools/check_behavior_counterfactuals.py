"""Fork a paused BasicSim checkpoint for paired, repeatable behavior interventions.

Linux only, single-threaded process only. This does not snapshot CARLA or train a
model. All scenario settings are declared before execution; failures are retained.
"""

# ruff: noqa: E402 -- configure BLAS before loading the explicit plugin checkout
if not __name__.startswith("avlite.plugins."):
    import os

    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import random
    import signal
    import sys
    import time
    import traceback
    from dataclasses import asdict, replace
    from enum import Enum
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin
    from _sources import source_files

    plugin = load_plugin()
    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_counterfactuals")

    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Enum):
            return value.value
        raise TypeError(f"Unsupported evidence value: {type(value).__name__}")

    def serialized(value):
        return json.dumps(value, default=encode, sort_keys=True, allow_nan=False)

    def digest(value):
        return hashlib.sha256(serialized(value).encode()).hexdigest()

    def save(path, value):
        path.write_text(serialized(value) + "\n")

    def fork_run(fixture, intent, path, timeout=180):
        if not hasattr(os, "fork") or len(list(Path("/proc/self/task").iterdir())) != 1:
            raise RuntimeError("Checkpoint fork requires Linux and exactly one OS thread")
        py_rng, np_rng = random.getstate(), np.random.get_state()
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            status = 0
            try:
                # Python reseeds its global RNG after fork; restore the checkpoint.
                random.setstate(py_rng)
                np.random.set_state(np_rng)
                checkpoint = fixture.checkpoint()
                rng_hash = digest([random.getstate(), np.random.get_state()])
                features = fixture.features()
                fixture.intervene(intent)
                result = fixture.finish()
                result.update(
                    intent=intent,
                    checkpoint_hash=digest(checkpoint),
                    rng_hash=rng_hash,
                    features=features,
                    valid=True,
                )
                fixture.ex.stop()
                save(path, result)
            except BaseException:
                save(path, dict(valid=False, error=traceback.format_exc(), intent=intent))
                status = 1
            finally:
                os._exit(status)
        started = time.monotonic()
        try:
            while True:
                finished, status = os.waitpid(pid, os.WNOHANG)
                if finished:
                    break
                if time.monotonic() - started > timeout:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    save(path, dict(valid=False, error="child_wall_timeout", intent=intent))
                    return json.loads(path.read_text())
                time.sleep(0.05)
        except BaseException:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise
        if not path.exists():
            save(path, dict(valid=False, error=f"child_exit:{status}", intent=intent))
        result = json.loads(path.read_text())
        if status != 0:
            result["valid"] = False
        return result

    def winner(runs):
        valid = [
            r for r in runs if r.get("valid") and r["safe_completion"] and r.get("on_time", True)
        ]
        if not valid:
            return None
        valid.sort(key=lambda r: r["elapsed"])
        if len(valid) == 2 and abs(valid[0]["elapsed"] - valid[1]["elapsed"]) <= 0.05 + 1e-9:
            return "tie"
        return valid[0]["intent"]

    def run_case(case, output, fixture_type=None, *, intents=("wait_for_bus", "request_bypass")):
        if len(intents) != 2 or len(set(intents)) != 2:
            raise ValueError("Two distinct interventions required")
        fixture = (fixture_type or scenes.CounterfactualFixture)(case)
        try:
            checkpoint = fixture.prepare_checkpoint()
            checkpoint_hash = digest(checkpoint)
            save(output / "checkpoint.json", checkpoint)
            repetitions = {}
            for intent in intents:
                repetitions[intent] = [
                    fork_run(fixture, intent, output / f"{intent}-{repeat}.json")
                    for repeat in range(2)
                ]
            runs = [r for pair in repetitions.values() for r in pair]
            valid = all(r.get("valid", False) for r in runs)
            checks = dict(
                children_valid=valid,
                same_checkpoint=valid
                and all(r["checkpoint_hash"] == checkpoint_hash for r in runs),
                parent_unchanged=digest(fixture.checkpoint()) == checkpoint_hash,
                same_random_state=valid and len({r["rng_hash"] for r in runs}) == 1,
                same_features=valid and len({serialized(r["features"]) for r in runs}) == 1,
                identical_continuations=valid
                and all(
                    serialized(pair[0]) == serialized(pair[1]) for pair in repetitions.values()
                ),
            )
            selected = [pair[0] for pair in repetitions.values()]
            return dict(
                case=asdict(case),
                valid=all(checks.values()),
                checks=checks,
                winner=winner(selected) if all(checks.values()) else None,
                outcomes=[
                    {k: v for k, v in r.items() if k not in {"history", "telemetry"}}
                    for r in selected
                ],
            )
        finally:
            fixture.ex.stop()

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--cases", nargs="+")
        parser.add_argument(
            "--suite",
            choices=["pilot", "transitions", "dynamics", "opportunities"],
            default="pilot",
        )
        parser.add_argument("--rejoin", action="store_true", help="Enable validated route recovery")
        parser.add_argument("--cancellation-clearance", action="store_true")
        parser.add_argument("--smooth-cancellation", action="store_true")
        parser.add_argument("--sustained-gap", action="store_true")
        parser.add_argument("--mission-deadline", type=float, help="Absolute simulation seconds")
        parser.add_argument("--compact-bypass", action="store_true")
        parser.add_argument("--stage-approach", action="store_true")
        parser.add_argument("--wide-clearance", action="store_true")
        parser.add_argument("--admission-guard", action="store_true")
        parser.add_argument(
            "--timed-clearance", action="store_true", help="Use shared timed occupancy"
        )
        args = parser.parse_args()
        if args.rejoin and not args.timed_clearance:
            parser.error("--rejoin requires --timed-clearance")
        if args.cancellation_clearance and not args.timed_clearance:
            parser.error("--cancellation-clearance requires --timed-clearance")
        if args.smooth_cancellation and not args.cancellation_clearance:
            parser.error("--smooth-cancellation requires --cancellation-clearance")
        if args.admission_guard and not (args.cancellation_clearance and args.rejoin):
            parser.error("--admission-guard requires --cancellation-clearance and --rejoin")
        cases = (
            scenes.transition_cases()
            if args.suite == "transitions"
            else scenes.counterfactual_cases()
        )
        fixture_type = scenes.CounterfactualFixture
        if args.suite in {"dynamics", "opportunities"}:
            dynamic = importlib.import_module(plugin.__name__ + ".scenarios.behavior_dynamics")
            cases = (
                dynamic.dynamic_behavior_cases()
                if args.suite == "dynamics"
                else dynamic.opportunity_cases()
            )
            fixture_type = dynamic.DynamicBehaviorFixture
        if args.rejoin:
            cases = [replace(c, allow_rejoin=True) for c in cases]
        if args.timed_clearance:
            cases = [replace(c, timed_clearance=True) for c in cases]
        if args.cancellation_clearance:
            cases = [replace(c, cancellation_clearance=True) for c in cases]
        if args.smooth_cancellation:
            cases = [replace(c, smooth_cancellation=True) for c in cases]
        if args.admission_guard:
            cases = [replace(c, admission_guard=True) for c in cases]
        if args.sustained_gap:
            if not all(c.admission_guard and c.smooth_cancellation for c in cases):
                parser.error("--sustained-gap requires admission guard and smooth cancellation")
            cases = [replace(c, sustained_gap=True) for c in cases]
        if (
            args.wide_clearance
            or args.stage_approach
            or args.compact_bypass
            or args.mission_deadline is not None
        ):
            if args.suite != "opportunities":
                parser.error("Deadline and route controls require --suite opportunities")
            try:
                cases = [
                    replace(
                        c,
                        mission_deadline=args.mission_deadline,
                        compact_bypass=args.compact_bypass,
                        stage_approach=args.stage_approach,
                        wide_clearance=args.wide_clearance,
                    )
                    for c in cases
                ]
            except ValueError as exc:
                parser.error(str(exc))
        available = {c.name: c for c in cases}
        names = args.cases or list(available)
        if set(names) - available.keys() or len(set(names)) != len(names):
            parser.error("Select unique cases from the declared grid")
        if args.output.exists():
            parser.error("Choose a new output directory")
        args.output.mkdir(parents=True)
        logging.basicConfig(level=logging.ERROR)
        random.seed(0)
        np.random.seed(0)
        save(
            args.output / "manifest.json",
            dict(
                cases=[asdict(available[n]) for n in names],
                backend="BasicSim",
                suite=args.suite,
                checkpoint="single_thread_process_fork",
                repeats=2,
                planning_interval=0.2,
                physics_interval=0.05,
                timing="injected_preparation_not_measured_inference",
                source_hashes={
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in source_files(ROOT)
                },
            ),
        )
        results = []
        for name in names:
            output = args.output / name
            output.mkdir()
            try:
                result = run_case(available[name], output, fixture_type)
            except Exception:
                result = dict(
                    case=asdict(available[name]), valid=False, error=traceback.format_exc()
                )
            save(output / "result.json", result)
            results.append(result)
            save(
                args.output / "summary.json",
                dict(finished=len(results), total=len(names), cases=results),
            )
            print(
                serialized(
                    dict(
                        case=name,
                        valid=result["valid"],
                        winner=result.get("winner"),
                        error=result.get("error"),
                        outcomes=[
                            {
                                k: r.get(k)
                                for k in ("intent", "safe_completion", "elapsed", "reason")
                            }
                            for r in result.get("outcomes", [])
                        ],
                    )
                ),
                flush=True,
            )
        return 0 if all(r["valid"] for r in results) else 1

    if __name__ == "__main__":
        raise SystemExit(main())
