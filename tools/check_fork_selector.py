"""Compare an immutable selector with the original rule in matched CARLA runs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_async_fork import (
        ROOT,
        backend,
        labels,
        load_model,
        manifest,
        plugin,
        read,
        sample_times,
        save,
        sha,
    )
    from train_fork_selector import api

    scene = importlib.import_module(plugin.__name__ + ".scenarios.selector_fork")

    def protocol(validation, model):
        meta = manifest()
        meta["cases"] = [asdict(c) for c in scene.cases()]
        for path in (
            "tools/check_fork_selector.py",
            "tools/train_fork_selector.py",
            "tools/check_fork_shadow.py",
            "planning/fork_selector.py",
            "planning/branch_preparation.py",
            "planning/route_stopping.py",
            "planning/fork_outcomes.py",
            "scenarios/fork_outcomes.py",
            "scenarios/async_fork.py",
            "scenarios/selector_fork.py",
            "scenarios/rule_behavior.py",
            "scenarios/fork_preparation.py",
        ):
            meta["files"][path] = sha(ROOT / path)
        meta["inputs"] = {key: sha(validation / key) for key in ("stress.json", "model.json")}
        meta["selector"] = sha(model)
        return meta

    def drive(lease, case, folder, observer, selector):
        folder.mkdir(exist_ok=True)
        sim = scene.SelectorTrial(case, observer, selector)
        session = lease.session
        try:
            sim.attach(lease)
            times = sample_times(case)
            for _ in range(900):
                truth = labels(sim)
                r = sim.tick()
                r["labels"] = truth
                car = sim.ex.ego_state
                r["body"] = [float(car.length), float(car.width), float(car.theta)]
                if r["pick"] and r["pick"]["time"] == r["time"]:
                    np.savez_compressed(folder / "decision.npz", **sim.raw)
                for name, at in times.items():
                    if abs(r["time"] - at) < 1e-6:
                        np.savez_compressed(folder / (name + ".npz"), **sim.raw)
                if (
                    r["collision"]
                    or r["contacts"]
                    or r["state"] in ("BLOCKED", "CANCELLED", "COMPLETE")
                ):
                    break
            tmp = folder / "drive.tmp"
            save(
                tmp,
                dict(
                    case=asdict(case),
                    timing=sim.job.timing,
                    version=session.version,
                    telemetry=sim.records,
                    collision_events=list(lease.bridge.contacts),
                ),
            )
            tmp.replace(folder / "drive.json")
            print(
                case.name,
                r["state"],
                round(r["time"], 2),
                "branch" if r["branch"] else "main",
                flush=True,
            )
        finally:
            sim.job.close()
            sim.ex.stop()
            for actor in reversed(session.actors):
                if actor.is_alive:
                    if actor.type_id.startswith("sensor."):
                        actor.stop()
                    if not actor.destroy():
                        raise RuntimeError("Actor cleanup failed")
            session.actors.clear()
            session.tick()

    def run(validation, model, output, port):
        output.mkdir(parents=True, exist_ok=True)
        meta = protocol(validation, model)
        path = output / "manifest.json"
        if path.exists():
            if read(path) != meta:
                raise ValueError("Different protocol or selector")
        elif any(output.iterdir()):
            raise ValueError("Unidentified recordings")
        else:
            save(path, meta)
        observer = load_model(validation)
        selector = api.ForkSelector(**read(model))
        logging.disable(logging.WARNING)
        lease = backend.ChoiceCarlaSession(port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for c in scene.cases():
                folder = output / c.name
                if not (folder / "drive.json").exists():
                    drive(lease, c, folder, observer, selector)
        finally:
            lease.close()

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ("validation", "model", "output"):
            parser.add_argument("--" + flag, type=Path, required=True)
        parser.add_argument("--port", type=int, default=2290)
        run(**vars(parser.parse_args()))
