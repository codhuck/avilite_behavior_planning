"""Closed-loop, synchronized RGB and LiDAR crossing trials on a dedicated CARLA server."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    import numpy as np
    from check_correction_review import ROOT, backend, plugin, read, save, sha
    from shapely.geometry import Polygon

    scene = importlib.import_module(plugin.__name__ + ".scenarios.sensor_crossing")

    def cases():
        for name, params in [
            ("recover", {}),
            ("blocked", dict(departure=None)),
            ("slow-mirror", dict(side=-1, crossing_speed=1.25)),
            ("late", dict(departure=9.0)),
            ("rgb-return", dict(outage="bgr", restore_at=10.0)),
            ("lidar-return", dict(outage="cloud", restore_at=10.0)),
            ("rgb-lost", dict(outage="bgr")),
            ("lidar-lost", dict(outage="cloud")),
            ("keep-hold", dict(recover=False)),
            ("continuous", dict(lost_at=None)),
            ("empty", dict(empty=True, lost_at=None)),
        ]:
            yield scene.SensorCase(name, 97000, False, params.pop("side", 1), 0.0, **params)

    def trial(lease, case, folder):
        folder.mkdir(exist_ok=True)
        f = scene.SensorCrossing(case)
        session = lease.session
        try:
            f.attach(lease)
            gate = Polygon(f.sensor.gate.xy).convex_hull
            saved = set()
            for _ in range(900):
                # Physical occupancy is for retrospective scoring only. The
                # paired sensors capture the world at the previous physics tick.
                occupied = any(gate.intersects(body) for body in f.previous_bodies.values())
                row = f.tick()
                row["truth_occupied"] = occupied
                phase = None
                if row["release_frame"] == row["frame"]:
                    phase = "release"
                elif abs(row["time"] - 3.5) < 1e-7:
                    phase = "masked"
                elif abs(row["time"] - 8.5) < 1e-7:
                    phase = "check"
                if phase and phase not in saved:
                    np.savez_compressed(folder / (phase + ".npz"), **f.raw)
                    saved.add(phase)
                if (
                    row["collision"]
                    or row["contacts"]
                    or row["state"] in ("BLOCKED", "CANCELLED", "COMPLETE")
                ):
                    break
            result = dict(
                case=asdict(case),
                version=session.version,
                elapsed=row["time"],
                state=row["state"],
                contact=any(t["collision"] for t in f.records) or bool(lease.bridge.contacts),
                outside=any(t["outside"] for t in f.records),
                gap=f.min_gap if np.isfinite(f.min_gap) else None,
                samples=sorted(saved),
                frames=len(f.records),
            )
            path = folder / "drive.json"
            save(path.with_suffix(".tmp"), dict(**result, telemetry=f.records))
            path.with_suffix(".tmp").replace(path)
            print(
                case.name,
                result["state"],
                round(result["elapsed"], 2),
                result["contact"],
                result["outside"],
                result["gap"],
                flush=True,
            )
        finally:
            f.ex.stop()
            for actor in reversed(session.actors):
                if actor.is_alive:
                    if actor.type_id.startswith("sensor."):
                        actor.stop()
                    if not actor.destroy():
                        raise RuntimeError("Failed to remove an actor from the test pad")
            session.actors.clear()
            session.tick()

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--case", choices=[c.name for c in cases()])
        args = p.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(exist_ok=True, parents=True)
        selected = [c for c in cases() if args.case is None or c.name == args.case]
        manifest = root / "manifest.json"
        files = [
            "tools/check_sensor_crossing.py",
            "perception/crossing_evidence.py",
            "scenarios/sensor_crossing.py",
            "scenarios/behavior_choices_carla.py",
            "scenarios/behavior_choices.py",
            "scenarios/curve_refresh.py",
            "scenarios/carla.py",
            "execution/behavior_task.py",
        ]
        meta = dict(cases=[asdict(c) for c in selected], files={s: sha(ROOT / s) for s in files})
        if manifest.exists() and read(manifest) != meta:
            raise ValueError("Experiment changed. Use a new directory.")
        save(manifest, meta)
        lease = backend.ChoiceCarlaSession(args.port)
        lease.session.spec.carla.no_rendering = False
        try:
            lease.start()
            for c in selected:
                path = root / c.name / "drive.json"
                if path.exists():
                    if read(path)["case"] != asdict(c):
                        raise ValueError("Saved case differs from manifest")
                    continue
                trial(lease, c, path.parent)
        finally:
            lease.close()

    if __name__ == "__main__":
        main()
