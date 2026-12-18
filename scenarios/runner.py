"""Artifact-producing scenario runner and replay, independent of a simulator SDK."""

import hashlib
import importlib.metadata
import inspect
import json
import platform
import shlex
import shutil
import subprocess
from pathlib import Path

from .backend import ScenarioBackend
from .schema import ScenarioSpec, load_scenario

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    import avlite

    core = Path(avlite.__file__).resolve().parent
    sources = {}
    for label, root, files in (
        (
            "plugin",
            ROOT,
            [
                *ROOT.glob("*.py"),
                *(
                    p
                    for d in (
                        "scenarios",
                        "execution",
                        "perception",
                        "planning",
                        "parking",
                        "tools",
                    )
                    for p in (ROOT / d).rglob("*.py")
                ),
            ],
        ),
        ("core", core, core.rglob("*.py")),
    ):
        for path in sorted(files):
            if "__pycache__" not in path.parts:
                sources[f"{label}/{path.relative_to(root)}"] = sha256(path)
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pydantic", "shapely", "scipy", "networkx", "PyYAML")
    }
    versions["python"] = platform.python_version()
    fingerprint = hashlib.sha256(
        json.dumps(dict(sources=sources, versions=versions), sort_keys=True).encode()
    ).hexdigest()
    commit = None
    if (ROOT / ".git").exists() and shutil.which("git"):
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True
        )
        if revision.returncode == 0:
            commit = revision.stdout.strip()
    return dict(
        fingerprint=fingerprint,
        files=sources,
        versions=versions,
        plugin_commit=commit,
    )


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def create_backend(spec) -> ScenarioBackend:
    if spec.backend == "basicsim":
        from .basicsim import BasicSimScenario

        return BasicSimScenario(spec)
    if spec.backend == "carla":
        from .carla import CarlaScenario

        return CarlaScenario(spec)
    raise ValueError(f"Unsupported scenario backend: {spec.backend}")


def backend_identity(backend):
    implementation = type(backend)
    path = Path(inspect.getfile(implementation))
    return dict(
        implementation=implementation.__qualname__,
        module_file=path.name,
        source_sha256=sha256(path),
    )


def run_scenario(
    spec,
    output,
    sampled=None,
    replay_of=None,
    identity=None,
    *,
    backend_factory=None,
    expected_backend=None,
):
    """Resolve assets once, then run serially; an existing output is never overwritten."""
    backend = (backend_factory or create_backend)(spec)
    adapter_identity = backend_identity(backend)
    if expected_backend is not None and adapter_identity != expected_backend:
        raise ValueError("Scenario backend differs from the recorded implementation")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "assets").mkdir()
    stored = spec.model_dump()
    # Keep case IDs stable for existing scenarios without a controller profile.
    if stored.get("basicsim_profile") is None:
        stored.pop("basicsim_profile", None)
    assets = {}
    for key in ("map", "route"):
        src = Path(getattr(spec, key))
        relative = "assets/" + key + src.suffix
        shutil.copyfile(src, output / relative)
        stored[key] = relative
        assets[relative] = sha256(output / relative)
    case = {k: v for k, v in stored.items() if k != "strategy"}
    case_id = hashlib.sha256(
        json.dumps(dict(scenario=case, assets=assets), sort_keys=True).encode()
    ).hexdigest()
    identity = source_identity() if identity is None else identity
    scenario_hash = hashlib.sha256(json.dumps(stored, sort_keys=True).encode()).hexdigest()
    manifest = dict(
        backend=adapter_identity,
        scenario_hash=scenario_hash,
        version=1,
        scenario=stored,
        parameters=sampled or {},
        assets=assets,
        case_id=case_id,
        source=identity,
        replay_of=replay_of,
    )
    write_json(output / "manifest.json", manifest)
    replay_command = shlex.join(
        [
            "python",
            str(ROOT / "tools/run_scenarios.py"),
            "replay",
            str(output / "manifest.json"),
            "--output",
            str(output.with_name(output.name + "-replay")),
        ]
    )
    if backend_factory is not None:
        replay_command = None
    try:
        with (output / "trace.jsonl").open("w") as stream:

            def emit(frame):
                stream.write(json.dumps(frame, sort_keys=True, allow_nan=False) + "\n")

            result = backend.run(emit)
        result["status"] = "passed" if result["passed"] else "failed"
    except Exception as error:
        result = dict(
            passed=False, status="error", failures=[f"{type(error).__name__}: {error}"], metrics={}
        )
        diagnostics = getattr(backend, "failure_diagnostics", None)
        if callable(diagnostics):
            try:
                result["diagnostics"] = diagnostics()
            except Exception as diagnostic_error:
                result["diagnostics_error"] = str(diagnostic_error)
    result.update(
        case_id=case_id,
        backend=spec.backend,
        scenario=spec.name,
        seed=spec.seed,
        strategy=spec.strategy,
        replay_command=replay_command,
        source_fingerprint=identity["fingerprint"],
    )
    if (output / "trace.jsonl").exists():
        result["trace_sha256"] = sha256(output / "trace.jsonl")
    write_json(output / "result.json", result)
    lines = [
        f"# {spec.name}",
        "",
        f"Result: **{result['status']}**",
        "",
        f"Strategy: `{spec.strategy}`. Seed: `{spec.seed}`.",
        "",
        result.get("scope", "Adapter did not declare its validation scope."),
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    lines += [f"| {name} | {value} |" for name, value in result["metrics"].items()]
    lines += [
        "",
        *["- " + failure for failure in result["failures"]],
        "",
        "Replay:",
        "",
        "```bash" if replay_command else "",
        replay_command
        or "Use replay(manifest_path, output, backend_factory=YourAdapter) from Python.",
        "```" if replay_command else "",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    return result


def replay(manifest_path, output, allow_source_change=False, *, backend_factory=None):
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported replay manifest version")
    scenario = dict(manifest["scenario"])
    if (
        hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        != manifest["scenario_hash"]
    ):
        raise ValueError("Resolved scenario changed after the run")
    case = {key: value for key, value in scenario.items() if key != "strategy"}
    case_id = hashlib.sha256(
        json.dumps(dict(scenario=case, assets=manifest["assets"]), sort_keys=True).encode()
    ).hexdigest()
    if case_id != manifest["case_id"]:
        raise ValueError("Resolved scenario differs from the recorded case ID")
    for key in ("map", "route"):
        relative = scenario[key]
        asset = (path.parent / relative).resolve()
        if not asset.is_relative_to(path.parent) or not asset.is_file():
            raise ValueError("Replay asset is absent or outside the saved run")
        if sha256(asset) != manifest["assets"].get(relative):
            raise ValueError(f"Replay asset changed: {relative}")
        scenario[key] = str(asset)
    identity = source_identity()
    changed = identity["fingerprint"] != manifest["source"]["fingerprint"]
    if changed and not allow_source_change:
        raise ValueError(
            "Source or dependency versions changed; use --allow-source-change for an explicit comparison"
        )
    spec = ScenarioSpec.model_validate(scenario)
    current_backend = backend_identity((backend_factory or create_backend)(spec))
    backend_changed = manifest.get("backend", current_backend) != current_backend
    if backend_changed and not allow_source_change:
        raise ValueError("Scenario backend differs from the recorded implementation")
    result = run_scenario(
        spec,
        output,
        manifest["parameters"],
        replay_of=dict(manifest=str(path), source_changed=changed, backend_changed=backend_changed),
        identity=identity,
        backend_factory=backend_factory,
        expected_backend=None if allow_source_change else manifest.get("backend"),
    )
    original = path.parent / "result.json"
    if original.is_file():
        expected = json.loads(original.read_text()).get("trace_sha256")
        result["replay_trace_matches"] = expected is not None and expected == result.get(
            "trace_sha256"
        )
        exact = result.get("replay_mode", "exact") == "exact"
        result["replay_comparison"] = "exact_trace" if exact else "criteria_and_trace_comparison"
        if exact and not (changed or backend_changed) and not result["replay_trace_matches"]:
            result["passed"], result["status"] = False, "failed"
            result["failures"].append(
                "Replay trace differs under the recorded source/dependency fingerprint"
            )
        write_json(Path(output) / "result.json", result)
        with (Path(output) / "report.md").open("a") as stream:
            stream.write(
                f"\nReplay trace matches original: {result['replay_trace_matches']}. Final status: {result['status']}.\n"
            )
    return result


def run_suite(paths, seeds, strategies, output, *, backend_factory=None):
    if not paths or not seeds or not strategies:
        raise ValueError("A suite needs at least one scenario, seed and strategy")
    # Validate all parameter realizations before creating output or running any stack.
    cases = [
        (path, *load_scenario(path, seed, strategy))
        for path in paths
        for seed in seeds
        for strategy in strategies
    ]
    for _, spec, _ in cases:
        (backend_factory or create_backend)(spec)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    identity, results = source_identity(), []
    for index, (_, spec, sampled) in enumerate(cases):
        directory = output / f"{index:03d}-{spec.name}-{spec.strategy}-seed{spec.seed}"
        results.append(
            dict(
                directory=directory.name,
                **run_scenario(
                    spec, directory, sampled, identity=identity, backend_factory=backend_factory
                ),
            )
        )
    summary = dict(
        passed=all(r["passed"] for r in results),
        runs=results,
        passed_count=sum(r["passed"] for r in results),
        total=len(results),
    )
    write_json(output / "summary.json", summary)
    lines = [
        "# Scenario comparison",
        "",
        "Cases share resolved inputs when `case_id` matches; actor motion does not react to ego.",
        "",
        "| Scenario | Seed | Strategy | Result | Stopped seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r['scenario']} | {r['seed']} | {r['strategy']} | [{r['status']}]({r['directory']}/report.md) | {r['metrics'].get('stopped_seconds', 'n/a')} |"
        for r in results
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summary
