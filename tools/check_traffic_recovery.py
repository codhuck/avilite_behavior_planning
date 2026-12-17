"""Run the fixed paired recovery matrix on a dedicated CARLA instance."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_correction_review import ROOT, backend, plugin, read, save, sha
    from check_multi_crossing import labels

    suite = importlib.import_module(plugin.__name__ + ".scenarios.traffic_recovery")
    sources = (
        "tools/check_traffic_recovery.py",
        "tools/check_multi_crossing.py",
        "scenarios/traffic_recovery.py",
        "scenarios/multi_crossing.py",
        "scenarios/sensor_crossing.py",
        "scenarios/behavior_choices.py",
        "scenarios/behavior_choices_carla.py",
        "scenarios/curve_refresh.py",
        "scenarios/correction_review.py",
        "scenarios/carla.py",
        "perception/crossing_evidence.py",
        "perception/crossing_tracks.py",
        "perception/occluded_identity.py",
        "planning/traffic_follow.py",
        "execution/behavior_task.py",
        "execution/runtime.py",
    )

    def trial(lease, case, folder):
        folder.mkdir(exist_ok=True)
        sim = suite.RecoveryTrial(case)
        session = lease.session
        try:
            sim.attach(lease)
            split_saved = False
            for _ in range(900):
                # Labels refer to the previous physics tick seen by the rig.
                truth = labels(sim)
                r = sim.tick()
                r["labels"] = truth
                if case.revised and case.layout in ("long-screen", "pull", "cars", "buses"):
                    for name, at in zip(("start", "middle", "end"), (2.0, 6.0, 12.0)):
                        if abs(r["time"] - at) < 1e-6:
                            np.savez_compressed(folder / (name + ".npz"), **sim.raw)
                    if not split_saved and split_candidate(r):
                        np.savez_compressed(folder / "split.npz", **sim.raw)
                        split_saved = True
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

    def split_candidate(row):
        lanes = [d["lane"] for d in row["detections"] if d["length"] >= 7]
        return len(set(lanes)) < len(lanes)

    def matrix(stability):
        return suite.stability_cases() if stability else suite.cases()

    def manifest(stability=False):
        return dict(
            stability=stability,
            cases=[asdict(c) for c in matrix(stability)],
            files={f: sha(ROOT / f) for f in sources},
        )

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument(
            "--stability", action="store_true", help="Compare against the previous recovery policy"
        )
        p.add_argument("--case")
        args = p.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(exist_ok=True, parents=True)
        spec = root / "manifest.json"
        meta = manifest(args.stability)
        if args.case and args.case not in {c.name for c in matrix(args.stability)}:
            p.error("Unknown case for this comparison")
        if spec.exists() and read(spec) != meta:
            raise ValueError("Source or cases changed. Use a new directory.")
        save(spec, meta)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for c in matrix(args.stability):
                if args.case and c.name != args.case:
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
