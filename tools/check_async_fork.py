"""Measure static branch construction and admission on a dedicated CARLA server."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_fork_shadow import load_model
    from check_traffic_fork import (
        ROOT,
        backend,
        labels,
        manifest,
        plugin,
        read,
        sample_times,
        save,
        sha,
    )

    suite = importlib.import_module(plugin.__name__ + ".scenarios.async_fork")

    def trial(lease, case, folder, model):
        folder.mkdir(exist_ok=True)
        sim = suite.AsyncForkTrial(case, model)
        session = lease.session
        try:
            sim.attach(lease)
            times = sample_times(case)
            for _ in range(900):
                # Labels refer to the previous physics tick seen by the rig.
                truth = labels(sim)
                r = sim.tick()
                r["labels"] = truth
                if r["pick"] and r["pick"]["time"] == r["time"]:
                    np.savez_compressed(folder / "decision.npz", **sim.raw)
                car = sim.ex.ego_state
                r["body"] = [float(car.length), float(car.width), float(car.theta)]
                for name, at in times.items():
                    if abs(r["time"] - at) < 1e-6:
                        np.savez_compressed(folder / (name + ".npz"), **sim.raw)
                if (
                    r["collision"]
                    or r["contacts"]
                    or r["state"] in ("BLOCKED", "CANCELLED", "COMPLETE")
                ):
                    break
            result = dict(
                timing=dict(sim.job.timing),
                validation_ns=sim.validation_ns,
                case=asdict(case),
                version=session.version,
                telemetry=sim.records,
                collision_events=list(lease.bridge.contacts),
            )
            tmp = folder / "drive.tmp"
            save(tmp, result)
            tmp.replace(folder / "drive.json")
            print(
                case.name,
                r["state"],
                round(r["time"], 2),
                "branch" if r["branch"] else "main",
                sim.job.state,
                sum(t["deferred"] for t in sim.records),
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

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--port", type=int, default=2290)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--validation", type=Path, required=True)
        args = parser.parse_args()
        model = load_model(args.validation)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        spec = root / "manifest.json"
        meta = manifest()
        meta["cases"] = [asdict(c) for c in suite.cases()]
        meta["radii"] = model.radii
        meta["inputs"] = {key: sha(args.validation / key) for key in ("model.json", "stress.json")}
        for path in (
            "tools/check_async_fork.py",
            "tools/check_fork_shadow.py",
            "scenarios/async_fork.py",
            "scenarios/fork_preparation.py",
            "planning/branch_preparation.py",
            "planning/route_stopping.py",
            "scenarios/rule_behavior.py",
            "planning/fork_outcomes.py",
            "scenarios/fork_outcomes.py",
        ):
            meta["files"][path] = sha(ROOT / path)
        if spec.exists():
            if read(spec) != meta:
                raise ValueError("Recording protocol changed")
        elif any(root.iterdir()):
            raise ValueError("Use an empty directory")
        else:
            save(spec, meta)
        logging.disable(logging.WARNING)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for case in suite.cases():
                folder = root / case.name
                if (folder / "drive.json").exists():
                    if read(folder / "drive.json")["case"] != asdict(case):
                        raise ValueError("Wrong case in output")
                    continue
                trial(lease, case, folder, model)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
