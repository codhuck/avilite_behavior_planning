"""Run stopped urban route repair through AVLite in BasicSim or CARLA."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import shutil
    import tarfile
    from pathlib import Path

    from _bootstrap import load_plugin

    ROOT = Path(__file__).resolve().parents[1]

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--models", type=Path, default=ROOT / "models/urban_recourse")
        parser.add_argument("--backend", choices=["basicsim", "carla"], default="basicsim")
        parser.add_argument("--policies", nargs="+", default=["rule", "adaptive_diffusion"])
        parser.add_argument(
            "--cases", nargs="+", default=["clear", "blocked", "both_blocked", "dropout"]
        )
        parser.add_argument("--seeds", type=int, nargs="+", default=[801])
        parser.add_argument("--speed", type=float, default=4)
        parser.add_argument("--budget", type=float, default=0.04)
        parser.add_argument("--port", type=int, default=2000)
        parser.add_argument("--record", action="store_true")
        parser.add_argument("--prepare-only", action="store_true")
        args = parser.parse_args()
        if not 1 <= args.speed <= 10:
            parser.error("Speed must be in [1, 10] m/s")
        if not set(args.cases) <= {"clear", "blocked", "both_blocked", "dropout"}:
            parser.error("Unknown recourse case")
        if not set(args.policies) <= {"rule", "classifier", "diffusion", "adaptive_diffusion"}:
            parser.error("Unknown selector policy")
        for values in (args.cases, args.seeds, args.policies):
            if len(values) != len(set(values)):
                parser.error("Duplicate experiment coordinates")
        prefix = load_plugin().__name__
        scenes = importlib.import_module(prefix + ".scenarios.urban_recourse")
        planning = importlib.import_module(prefix + ".planning.urban_recourse")
        runner = importlib.import_module(prefix + ".scenarios.runner")
        args.output.mkdir(parents=True, exist_ok=False)
        identity = runner.source_identity()
        summary = dict(complete=False, source_identity=identity["fingerprint"], reports=[])
        (args.output / "sources.json").write_text(json.dumps(identity, indent=2) + "\n")
        import avlite

        roots = {"plugin": ROOT, "core": Path(avlite.__file__).resolve().parent}
        with tarfile.open(args.output / "sources.tar.gz", "w:gz") as archive:
            for name, digest in identity["files"].items():
                label, relative = name.split("/", 1)
                path = roots[label] / relative
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise RuntimeError("Sources changed while capturing the experiment")
                archive.add(path, arcname=name)
        model_copies = args.output / "models"
        model_copies.mkdir()
        for kind in {
            "classifier" if p == "classifier" else "d3pm" for p in args.policies if p != "rule"
        }:
            shutil.copyfile(args.models / (kind + ".npz"), model_copies / (kind + ".npz"))
        for case in args.cases:
            for seed in args.seeds:
                for policy in args.policies:
                    name = f"{case}-{seed}-{policy}"
                    folder = args.output / name
                    folder.mkdir()
                    model = (
                        None
                        if policy == "rule"
                        else planning.UrbanRouteDenoiser.load(
                            model_copies
                            / ("classifier.npz" if policy == "classifier" else "d3pm.npz")
                        )
                    )
                    selector = planning.UrbanRecourseSelector(
                        model, policy=policy, budget=args.budget, seed=seed
                    )
                    spec, layout = scenes.prepare_recourse(
                        roots["core"] / "data/Town10HD_Opt.xodr",
                        folder,
                        seed=seed,
                        speed=args.speed,
                        case=case,
                    )
                    if args.backend == "carla":
                        spec = type(spec).model_validate(
                            dict(
                                spec.model_dump(),
                                backend="carla",
                                carla=dict(
                                    port=args.port, timeout=60, no_rendering=not args.record
                                ),
                            )
                        )
                    (folder / "scenario.json").write_text(spec.model_dump_json(indent=2))
                    (folder / "layout.json").write_text(json.dumps(layout, indent=2, default=list))
                    if args.prepare_only:
                        continue

                    def factory(s):
                        return (
                            scenes.UrbanRecourseScenario(s, layout, selector)
                            if args.backend == "basicsim"
                            else scenes.UrbanRecourseCarlaScenario(
                                s,
                                layout,
                                selector,
                                folder / "drive.mp4" if args.record else None,
                            )
                        )

                    result = runner.run_scenario(
                        spec, folder / "run", identity=identity, backend_factory=factory
                    )
                    summary["reports"].append(
                        dict(case=case, seed=seed, policy=policy, result=result)
                    )
                    (args.output / "summary.json").write_text(
                        json.dumps(summary, indent=2, default=str) + "\n"
                    )
                    print(
                        name,
                        result["status"],
                        result.get("selected_route"),
                        result.get("failures"),
                        flush=True,
                    )
        summary["complete"] = True
        summary["sources_unchanged"] = (
            identity["fingerprint"] == runner.source_identity()["fingerprint"]
        )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        if not summary["sources_unchanged"]:
            return 2
        return int(any(not r["result"]["passed"] for r in summary["reports"]))

    if __name__ == "__main__":
        raise SystemExit(main())
