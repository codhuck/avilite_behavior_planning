"""Replay S-bend observation losses and late departures through AVLite."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    from check_correction_review import ROOT, read, sha
    from check_departure_monitor import design, drive, plugin, save, scenes

    testbed = importlib.import_module(plugin.__name__ + ".scenarios.occlusion")

    def cases(suite):
        if suite == "regression":
            for name in ("basic", "boundary"):
                for c in design(name):
                    yield scenes.DepartureCase(
                        f"{name}-{c.name}",
                        c.seed,
                        c.bypass,
                        c.side,
                        c.offset,
                        departure=c.departure,
                    )
        elif suite == "speed":
            for speed in (2.75, 3.0, 3.25):
                for start in (10.5, 10.25, 11.5, 9.5):
                    yield scenes.DepartureCase(
                        f"v{speed}-t{start}", 97000, False, 1, 3.25, speed=speed, departure=start
                    )
        else:
            for sign, seed in ((1, 97000), (-1, 97010)):
                for name, start, hide, duration, change, ambiguity in (
                    ("brief", None, 2.6, 0.25, False, 0.0),
                    ("stationary", None, 2.6, 1.0, True, 0.0),
                    ("depart", 4.0, 3.65, 1.5, True, 0.0),
                    ("moving", 7.0, 7.6, 0.75, False, 0.0),
                    ("split", 7.0, 2.6, 0.8, True, 0.6),
                    ("rear", 10.5, 15.6, 0.75, True, 0.0),
                    ("lost", 7.0, 2.6, None, False, 0.0),
                    ("gone", None, 2.6, None, False, 0.0),
                    ("rear-lost", 10.5, 12.0, None, False, 0.0),
                ):
                    yield testbed.LossCase(
                        f"{name}-{seed}",
                        seed,
                        False,
                        sign,
                        3.25,
                        departure=start,
                        hide_at=hide,
                        duration=duration,
                        change_id=change,
                        ambiguous_seconds=ambiguity,
                    )

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--suite", choices=("regression", "speed", "loss"), required=True)
        p.add_argument("--carla-port", type=int)
        p.add_argument("--control", action="store_true")
        p.add_argument("--part", type=int, default=0)
        p.add_argument("--parts", type=int, default=1)
        args = p.parse_args()
        if not 0 <= args.part < args.parts or (args.carla_port and args.parts != 1):
            p.error("Choose valid shards and a single driver per CARLA server")
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        backend = "carla" if args.carla_port else "basic"
        factory = testbed.MaskedApproach if args.control else testbed.Rolling
        selected = list(cases(args.suite))[args.part :: args.parts]
        if backend == "carla" and args.suite == "loss":
            selected = [c for c in selected if c.side == 1]
        sources = [
            "planning/occlusion.py",
            "planning/route_stopping.py",
            "planning/approach_yield.py",
            "planning/departure_monitor.py",
            "scenarios/occlusion.py",
            "scenarios/approach_yield.py",
            "scenarios/departure_monitor.py",
            "tools/check_occlusion.py",
            "tools/check_correction_review.py",
        ]
        meta = dict(
            backend=backend,
            policy=factory.__name__,
            parts=args.parts,
            files={s: sha(ROOT / s) for s in sources},
            cases=[asdict(c) for c in selected],
        )
        manifest = root / f"manifest-{args.part}.json"
        if manifest.exists() and read(manifest) != meta:
            raise ValueError("Use a fresh output directory for changed experiments")
        save(manifest, meta)
        for c in selected:
            folder = root / c.name
            if (folder / "drive.json").exists():
                continue
            r = drive(None, c, folder, "reference", backend, args.carla_port, factory, limit=45.0)
            print(
                c.name,
                r["state"],
                round(r["elapsed"], 2),
                r["collision"],
                r["outside"],
                round(r["min_gap"], 3),
                flush=True,
            )

    if __name__ == "__main__":
        main()
