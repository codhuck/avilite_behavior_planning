"""Compare simulated preparation before and after the stopped decision in CARLA."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_correction_review import ROOT, backend, plugin, read, save, sha
    from check_multi_crossing import labels
    from check_traffic_fork import manifest as prior_manifest
    from check_traffic_fork import sample_times

    suite = importlib.import_module(plugin.__name__ + ".scenarios.fork_preparation")

    def manifest():
        files = prior_manifest()["files"]
        for f in ("tools/check_fork_preparation.py", "scenarios/fork_preparation.py"):
            files[f] = sha(ROOT / f)
        return dict(cases=[asdict(c) for c in suite.cases()], files=files)

    def drive(lease, c, folder):
        folder.mkdir(exist_ok=True)
        sim = suite.PreparationTrial(c)
        session = lease.session
        try:
            sim.attach(lease)
            times = sample_times(c)
            for _ in range(900):
                truth = labels(sim)
                r = sim.tick()
                car = sim.ex.ego_state
                r.update(labels=truth, body=[float(car.length), float(car.width), float(car.theta)])
                if r["pick"]:
                    times["decision"] = r["pick"]["time"]
                for name, t in times.items():
                    if abs(r["time"] - t) < 1e-6:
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
                    case=asdict(c),
                    version=session.version,
                    telemetry=sim.records,
                    collision_events=list(lease.bridge.contacts),
                ),
            )
            tmp.replace(folder / "drive.json")
            print(c.name, r["state"], round(r["time"], 2), r["outstanding"], flush=True)
        finally:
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
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--port", type=int, default=2290)
        args = p.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        spec = root / "manifest.json"
        meta = manifest()
        if spec.exists():
            if read(spec) != meta:
                raise ValueError("Source or cases changed. Use a new directory.")
        elif any(root.iterdir()):
            raise ValueError("Expected a fresh output directory")
        else:
            save(spec, meta)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for c in suite.cases():
                folder = root / c.name
                if (folder / "drive.json").exists():
                    if read(folder / "drive.json")["case"] != asdict(c):
                        raise ValueError("Case mismatch")
                    continue
                drive(lease, c, folder)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
