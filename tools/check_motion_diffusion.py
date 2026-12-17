"""Compare a reference path with one checked diffusion proposal at several release times."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    import time
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, np, plugin, save, source_files
    from check_motion_tree import bays, read, run, scenes, sha

    diffusion = importlib.import_module(plugin.__name__ + ".planning.motion_diffusion")
    rules = importlib.import_module(plugin.__name__ + ".scenarios.rule_behavior")

    def observed(f):
        # All fixture actors have fixed headings and dimensions. Only include
        # currently visible tracks and their recorded past positions.
        actors = {a.agent_id: a for a in f.ex.pm.agent_vehicles}
        frames = []
        for row in f.records[-41:]:
            frame = {}
            for v in row.get("actors", []):
                a = actors.get(v["id"])
                if a:
                    frame[a.agent_id] = (
                        v["x"],
                        v["y"],
                        a.theta,
                        v["speed"],
                        a.width,
                        a.length,
                        v["kind"] == "PEDESTRIAN",
                    )
            if "tracks" in row and len(row["tracks"]) == 1 and len(actors) == 1:
                a = next(iter(actors.values()))
                x, y, speed = row["tracks"][0]
                frame[a.agent_id] = (x, y, a.theta, speed, a.width, a.length, False)
            frames.append(frame)
        frames.append(
            {
                k: (
                    a.x,
                    a.y,
                    a.theta,
                    a.velocity,
                    a.width,
                    a.length,
                    a.agent_type.name == "PEDESTRIAN",
                )
                for k, a in actors.items()
            }
        )
        return frames

    def attach(f, result, *, folder, delay, python, checkpoint, seed):
        result["trajectory_events"] = []

        def sample(route, ego):
            raw = diffusion.vector_input(route, ego, observed(f))
            np.savez_compressed(folder / "inputs.npz", **raw)
            start = time.monotonic()
            cmd = [
                python,
                ROOT / "tools/sample_motion_path.py",
                checkpoint,
                folder / "inputs.npz",
                folder / "proposal.npz",
                "--seed",
                str(seed),
            ]
            with (folder / "inference.log").open("w") as output:
                try:
                    subprocess.run(
                        cmd, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=90
                    )
                except subprocess.SubprocessError as exc:
                    raise RuntimeError("Diffusion worker failed") from exc
            with np.load(folder / "proposal.npz", allow_pickle=False) as out:
                result["sample"] = dict(
                    nfe=int(out["nfe"]),
                    seconds=float(out["seconds"]),
                    worker_seconds=time.monotonic() - start,
                    seed=seed,
                )
                return out["xy"]

        f.task.policy = diffusion.DiffusionBranch(
            f.task.policy, f, sample, delay, result["trajectory_events"], rules.route_plan
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("matrix", "fit", "output", "python", "checkpoint"):
            parser.add_argument("--" + key, type=Path, required=True)
        parser.add_argument("--carla-port", type=int)
        parser.add_argument("--cases", nargs="+", required=True)
        parser.add_argument("--delays", type=float, nargs="+", default=[0.0, 0.2, 0.8])
        args = parser.parse_args()
        logging.disable(logging.WARNING)
        model = read(args.fit / "models.json")["hybrid"]
        motion = model["domain"] == "motion"
        group = scenes.cases() if motion else bays.matrix()
        towns = scenes.SPLIT["test"] if motion else bays.SPLITS["test"]
        specs = {s.name: s for s in group if s.town in towns}
        root = args.output
        root.mkdir(parents=True)
        save(
            root / "manifest.json",
            dict(
                cases=args.cases,
                delays=args.delays,
                model=model,
                carla_port=args.carla_port,
                checkpoint=sha(args.checkpoint / "model.pth"),
                sources={str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)},
            ),
        )
        rows = []
        for name in args.cases:
            spec = specs[name]
            path = args.matrix / (spec.town + ".json")
            meta = read(args.matrix / "manifest.json")["maps"][spec.town]
            if sha(path) != meta.get("geometry", meta.get("lane")):
                raise ValueError("Unexpected geometry")
            for delay in [None, *args.delays]:
                folder = root / f"{name}-{delay}"
                folder.mkdir()

                def configure(f, result, delay=delay, folder=folder, seed=spec.seed):
                    attach(
                        f,
                        result,
                        folder=folder,
                        delay=delay,
                        python=args.python,
                        checkpoint=args.checkpoint,
                        seed=seed,
                    )

                r = run(
                    spec,
                    read(path),
                    model,
                    args.carla_port,
                    configure if delay is not None else None,
                )
                r.update(delay=delay, name=name)
                save(folder / "outcome.json", r)
                if not r["valid"]:
                    raise RuntimeError(r.get("error", "Invalid trial"))
                rows.append({k: v for k, v in r.items() if k not in ("history", "telemetry")})
                save(root / "summary.json", rows)
                print(
                    name,
                    delay,
                    r["intent"],
                    r["on_time"],
                    r["collision"],
                    round(r["elapsed"], 2),
                    r.get("trajectory_events"),
                    flush=True,
                )

    if __name__ == "__main__":
        main()
