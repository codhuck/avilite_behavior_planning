"""Budgeted failure search and deterministic scene reduction."""

import json
from pathlib import Path

from .runner import replay, run_scenario, source_identity, write_json
from .schema import ScenarioSpec, load_scenario


def failure_signature(result):
    """Only driving criteria count; a runtime or replay error is not a counterexample."""
    if result.get("status") == "error":
        return set()
    allowed = {
        "collisions",
        "red_light_entries",
        "occupied_crossing_entries",
        "stop_sign_violations",
        "max_acceleration_mps2",
        "max_deceleration_mps2",
        "max_abs_jerk_mps3",
        "offroad_seconds",
        "stopped_seconds",
    }
    signature = {text.split(":", 1)[0] for text in result.get("failures", [])} & allowed
    if "Route not completed within the time budget" in result.get("failures", []):
        signature.add("completion")
    return signature


def search(path, output, trials=8, start_seed=0, strategies=("road-rules", "road-tree")):
    """Seeded sampling, stopping after a full paired trial reveals a driving failure.

    This is bounded exploration of authored parameter distributions, not an
    adversarial optimizer or a guarantee that all dangerous cases will be found.
    """
    if not 1 <= trials <= 64 or not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Use 1..64 trials and distinct strategies")
    cases = [
        [load_scenario(path, seed, strategy) for strategy in strategies]
        for seed in range(start_seed, start_seed + trials)
    ]
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    identity, runs, found = source_identity(), [], []
    for trial, paired in enumerate(cases):
        for spec, parameters in paired:
            name = f"{trial:03d}-{spec.strategy}-seed{spec.seed}"
            result = run_scenario(spec, directory / name, parameters, identity=identity)
            result = dict(directory=name, **result)
            runs.append(result)
            if failure_signature(result):
                found.append(name)
        summary = dict(
            mode="seeded_failure_search",
            passed=all(r["passed"] for r in runs),
            total=len(runs),
            passed_count=sum(r["passed"] for r in runs),
            runs=runs,
            counterexamples=found,
            trial_budget=trials,
            trials_executed=trial + 1,
        )
        write_json(directory / "summary.json", summary)
        if found or any(r["status"] == "error" for r in runs):
            break
    return summary


def minimize(manifest_path, output, max_runs=16, target=None):
    """Remove actors/faults while preserving the selected failure signature.

    Only deterministic BasicSim is supported. Budget includes confirmation runs.
    A completed pass is one-deletion-minimal, not a global minimum.
    """
    if not 3 <= max_runs <= 64:
        raise ValueError("Minimization budget must be between 3 and 64 runs")
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    if manifest["scenario"]["backend"] != "basicsim":
        raise ValueError("Minimization requires deterministic BasicSim")
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    baseline = replay(path, directory / "baseline")
    if not baseline.get("replay_trace_matches"):
        raise ValueError("Baseline did not reproduce exactly; no minimization performed")
    signature = failure_signature(baseline)
    required = {target} if target else signature
    if not required or not required <= signature:
        raise ValueError("Baseline has no matching driving failure to minimize")
    stored = json.loads((directory / "baseline/manifest.json").read_text())["scenario"]
    for field in ("map", "route"):
        stored[field] = str(directory / "baseline" / stored[field])
    best = ScenarioSpec.model_validate(stored)
    before = dict(actors=len(best.actors), faults=len(best.faults))
    identity = source_identity()
    attempts = []
    exhausted = False
    # Revisit after a removal: deleting a fault can make another actor irrelevant.
    while True:
        changed = False
        for field in ("actors", "faults"):
            for index in reversed(range(len(getattr(best, field)))):
                if len(attempts) >= max_runs - 2:
                    exhausted = True
                    break
                candidate = best.model_dump()
                removed = candidate[field].pop(index)
                spec = ScenarioSpec.model_validate(candidate)
                name = f"attempt-{len(attempts):03d}"
                result = run_scenario(spec, directory / name, identity=identity)
                accepted = required <= failure_signature(result)
                attempts.append(
                    dict(directory=name, field=field, removed=removed, accepted=accepted)
                )
                if accepted:
                    best = spec
                    changed = True
            if exhausted:
                break
        if exhausted or not changed:
            break
    final = run_scenario(best, directory / "minimal", identity=identity)
    preserved = required <= failure_signature(final)
    result = dict(
        preserved=preserved,
        target=sorted(required),
        runs=len(attempts) + 2,
        budget=max_runs,
        budget_exhausted=exhausted,
        one_deletion_minimal=not exhausted and preserved,
        before=before,
        after=dict(actors=len(best.actors), faults=len(best.faults)),
        attempts=attempts,
        minimal_manifest="minimal/manifest.json",
    )
    write_json(directory / "minimization.json", result)
    return result
