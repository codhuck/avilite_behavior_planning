"""Run the fixed paired divergence matrix on a dedicated CARLA instance."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_correction_review import ROOT, backend, plugin, read, save, sha
    from check_multi_crossing import labels
    from check_traffic_recovery import sources

    suite = importlib.import_module(plugin.__name__ + ".scenarios.traffic_divergence")

    def manifest():
        files = (
            *sources,
            "tools/check_traffic_divergence.py",
            "scenarios/traffic_divergence.py",
            "perception/crossing_faces.py",
            "planning/traffic_divergence.py",
            "tools/check_traffic_reserve.py",
            "scenarios/traffic_reserve.py",
            "planning/traffic_reserve.py",
        )
        return dict(
            cases=[asdict(c) for c in suite.cases()], files={f: sha(ROOT / f) for f in files}
        )

    def sample_times(c):
        if c.layout == "pull":
            return dict(start=2.0, middle=10.0, end=20.0)
        if not c.crossing_speed:
            return dict(start=10.0, middle=16.2, end=16.75)
        return dict(start=7.5, middle=10.5, end=c.reversal + 0.25)

    def trial(lease, case, folder):
        folder.mkdir(exist_ok=True)
        sim = suite.DivergenceTrial(case)
        session = lease.session
        try:
            sim.attach(lease)
            times = sample_times(case)
            for _ in range(900):
                # Labels refer to the previous physics tick seen by the rig.
                truth = labels(sim)
                r = sim.tick()
                r["labels"] = truth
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
