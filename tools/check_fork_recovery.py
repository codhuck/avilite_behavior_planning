"""Compare post-turn responses on a dedicated CARLA instance."""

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

    def sample_times(case):
        return dict(start=0.85 if case.visible_from_start else 2.30, turn=5.0, middle=9.0, end=17.0)

    suite = importlib.import_module(plugin.__name__ + ".scenarios.fork_recovery")

    def manifest():
        files = (
            *prior_manifest()["files"],
            "tools/check_fork_recovery.py",
            "planning/fork_recovery.py",
            "scenarios/fork_recovery.py",
            "perception/fork_obstruction.py",
        )
        return dict(
            cases=[asdict(c) for c in suite.cases()], files={f: sha(ROOT / f) for f in files}
        )

    def trial(lease, case, folder):
        folder.mkdir(exist_ok=True)
        sim = suite.ReturnTrial(case)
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
                if r["recovery"].get("switched"):
                    np.savez_compressed(folder / "return.npz", **sim.raw)
                if r["recovery"].get("occupied") == 1 and not (folder / "obstacle.npz").exists():
                    np.savez_compressed(folder / "obstacle.npz", **sim.raw)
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
                case=asdict(case),
                version=session.version,
                telemetry=sim.records,
                path=sim.sensor.scan.path.tolist() if sim.returned else None,
                collision_events=list(lease.bridge.contacts),
            )
            tmp = folder / "drive.tmp"
            save(tmp, result)
            tmp.replace(folder / "drive.json")
            print(
                case.name,
                r["state"],
                round(r["time"], 2),
                round(sim.min_gap, 3),
                "overlap" if r["collision"] else "",
                flush=True,
            )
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
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--case", action="append")
        args = p.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(exist_ok=True, parents=True)
        spec = root / "manifest.json"
        meta = manifest()
        if args.case and set(args.case) - {c.name for c in suite.cases()}:
            p.error("Unknown case for this comparison")
        if not spec.exists() and any(root.glob("*/drive.json")):
            raise ValueError("Existing data has no manifest")
        if spec.exists() and read(spec) != meta:
            raise ValueError("Source or cases changed. Use a new directory.")
        save(spec, meta)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for c in suite.cases():
                if args.case and c.name not in args.case:
                    continue
                folder = root / c.name
                if (folder / "drive.json").exists():
                    if read(folder / "drive.json")["case"] != asdict(c):
                        raise ValueError("Wrong case in output")
                    continue
                trial(lease, c, folder)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
