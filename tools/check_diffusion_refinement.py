"""Prospective comparisons of frozen diffusion and direct-classifier checkpoints."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    import time
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite" / "__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data", type=Path, required=True)
        parser.add_argument("--branches", type=Path, required=True)
        parser.add_argument("--models", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--legacy", type=Path, default=ROOT / "models/behavior_diffusion")
        parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
        parser.add_argument("--inference-cap", type=float, default=0.05)
        parser.add_argument("--all-training-seeds", action="store_true")
        parser.add_argument("--offline-only", action="store_true")
        args = parser.parse_args()
        if not 0 < args.inference_cap <= 1 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Invalid inference cap or repeated seeds")
        p = load_plugin()
        math_api = importlib.import_module(p.__name__ + ".planning.discrete_diffusion")
        scheduler = importlib.import_module(p.__name__ + ".planning.diffusion_scheduler")
        scene = importlib.import_module(p.__name__ + ".scenarios.compute_motion")
        geometry = importlib.import_module(p.__name__ + ".scenarios.diffusion_data")
        fitting = json.loads((args.models / "training.json").read_text())
        if set(fitting["selected"]) != {"d3pm", "classifier", "classifier64"}:
            raise ValueError("All model families must be frozen before testing")
        manifest = json.loads(args.data.with_suffix(".json").read_text())
        if hashlib.sha256(args.data.read_bytes()).hexdigest() != manifest["dataset_sha256"]:
            raise ValueError("Prospective dataset digest mismatch")
        with np.load(args.data, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files if k.startswith("test_")}
        paths = dict(
            legacy_classifier=args.legacy / "classifier.npz",
            legacy_diffusion=args.legacy / "d3pm.npz",
            refined_diffusion=args.models / "d3pm.npz",
            refined_classifier=args.models / "classifier.npz",
            refined_classifier64=args.models / "classifier64.npz",
        )
        for kind, filename in fitting["selected"].items():
            if (
                hashlib.sha256((args.models / f"{kind}.npz").read_bytes()).hexdigest()
                != fitting["models"][filename]["checkpoint_sha256"]
            ):
                raise ValueError("Selected model differs from validation-selected checkpoint")
        args.output.mkdir(parents=True, exist_ok=False)
        for label, parent, estimator in (
            ("legacy_posterior", "legacy_diffusion", "posterior_mean"),
            ("refined_frequency", "refined_diffusion", "sample_frequency"),
        ):
            model = math_api.CategoricalDenoiser.load(paths[parent])
            paths[label] = args.output / f"{label}.npz"
            np.savez_compressed(
                paths[label],
                **model.weights,
                metadata=np.array(
                    json.dumps(
                        dict(
                            model.metadata,
                            selection_estimator=estimator,
                            parent_sha256=model.digest,
                        )
                    )
                ),
            )
        if args.all_training_seeds:
            for filename, trained in fitting["models"].items():
                checkpoint = args.models / filename
                if (
                    hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    != trained["checkpoint_sha256"]
                ):
                    raise ValueError("Training-seed checkpoint mismatch")
                paths["seed_audit_" + checkpoint.stem] = checkpoint
        models = {label: math_api.CategoricalDenoiser.load(path) for label, path in paths.items()}
        test_ids = set(manifest["splits"]["test"]["geometry_ids"])
        for model in models.values():
            fitted = set().union(
                *(
                    set(model.metadata["split_geometry_ids"][s]["geometry_ids"])
                    for s in ("train", "validation")
                )
            )
            if fitted & test_ids:
                raise ValueError("Prospective geometry overlaps fitting")
        protocol = dict(
            data_sha256=manifest["dataset_sha256"],
            model_sha256={k: v.digest for k, v in models.items()},
            test_geometry_ids=sorted(test_ids),
            seeds=args.seeds,
            draws=24,
            common_inference_cap_seconds=args.inference_cap,
            native_protocol="adjacent geometry pairs, no success filtering, entries 5/12 m, 55 s deadline, seed 41",
            source_sha256={
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for folder in ("planning", "execution", "parking", "scenarios", "tools")
                for f in (ROOT / folder).glob("*.py")
            },
        )
        (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        labels = list(models)
        rows = {label: [] for label in labels}
        for seed in args.seeds:
            streams = {label: np.random.default_rng(seed) for label in labels}
            for i, (x, mask, target, cost) in enumerate(
                zip(*(data["test_" + k] for k in ("x", "mask", "target", "cost")))
            ):
                for label in labels[i % len(labels) :] + labels[: i % len(labels)]:
                    started = time.perf_counter()

                    def check_budget():
                        if time.perf_counter() - started > args.inference_cap:
                            raise TimeoutError("inference_budget")

                    selected, failure = None, None
                    try:
                        score, trace = models[label].generate(
                            x, mask, rng=streams[label], draws=24, check_budget=check_budget
                        )
                        check_budget()
                        selected = int(np.argmax(score))
                    except TimeoutError as error:
                        failure = str(error)
                    duration = time.perf_counter() - started
                    success = selected is not None and cost[selected] < 1000
                    rows[label].append(
                        dict(
                            seed=seed,
                            context=i,
                            action=selected,
                            timeout=failure,
                            success=bool(success),
                            near_optimal=bool(selected is not None and target[selected] > 0),
                            regret=float(cost[selected] - cost.min()) if success else None,
                            seconds=duration,
                        )
                    )
        summaries = {}
        for label, decisions in rows.items():
            summaries[label] = {
                str(seed): dict(
                    contexts=len(rr),
                    branch_success=float(np.mean([r["success"] for r in rr])),
                    near_optimal=float(np.mean([r["near_optimal"] for r in rr])),
                    timeouts=sum(r["timeout"] is not None for r in rr),
                    median_seconds=float(np.median([r["seconds"] for r in rr])),
                    p95_seconds=float(np.quantile([r["seconds"] for r in rr], 0.95)),
                    mean_regret_on_success=float(
                        np.mean([r["regret"] for r in rr if r["regret"] is not None])
                    ),
                )
                for seed in args.seeds
                for rr in [[r for r in decisions if r["seed"] == seed]]
            }
        (args.output / "decisions.json").write_text(
            json.dumps(dict(protocol=protocol, summaries=summaries, decisions=rows), indent=2)
            + "\n"
        )
        print(json.dumps(summaries, indent=2), flush=True)
        if args.offline_only:
            return
        records = [
            r for r in json.loads(args.branches.read_text())["records"] if r["split"] == "test"
        ]
        if {r["id"] for r in records} != test_ids or len(records) % 2:
            raise ValueError("Incomplete prospective branch protocol")
        runtime, calibration = scene.calibrate(3)
        native_labels = [
            k
            for k in labels
            if k not in {"legacy_posterior", "refined_frequency"}
            and not k.startswith("seed_audit_")
        ]
        report = dict(protocol=protocol, calibration=calibration, complete=False, reports=[])
        for i in range(0, len(records), 2):
            chosen = records[i : i + 2]
            options, obstacles = [], []
            for j, record in enumerate(chosen):
                option, obs = geometry.geometry_option(record, 5.0 + j * 7, f"bay_{j}")
                options.append(option)
                obstacles.extend(obs)
            offset = (i // 2) % len(native_labels)
            for label in native_labels[offset:] + native_labels[:offset]:
                mode = (
                    "classifier" if models[label].metadata["kind"] == "classifier" else "diffusion"
                )
                episode = scene.run_episode(
                    runtime,
                    policy=mode,
                    options=options,
                    deadline=55,
                    dt=0.1,
                    scheduler_factory=lambda r, cp=paths[label]: (
                        scheduler.DiffusionComputeScheduler(
                            r, cp, seed=41, overhead_budget=args.inference_cap
                        )
                    ),
                    observation_fn=lambda t, obs=obstacles: obs,
                )
                name = f"scene-{i // 2}-{label}.json"
                (args.output / name).write_text(json.dumps(episode, allow_nan=False) + "\n")
                episode.pop("trace")
                report["reports"].append(
                    dict(
                        episode,
                        evaluated_policy=label,
                        geometry_ids=[r["id"] for r in chosen],
                        file=name,
                    )
                )
                (args.output / "native.json").write_text(json.dumps(report, indent=2) + "\n")
                print(i // 2, label, episode["state"], episode["reason"], flush=True)
        report["complete"] = True
        (args.output / "native.json").write_text(json.dumps(report, indent=2) + "\n")

    if __name__ == "__main__":
        main()
