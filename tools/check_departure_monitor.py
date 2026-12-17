"""Compare the existing S-bend behavior with observation and a yielding refuge."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    from contextlib import contextmanager
    from pathlib import Path

    from check_correction_review import ROOT, drive, plugin, receive, save

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.departure_monitor")

    approach = importlib.import_module(plugin.__name__ + ".scenarios.approach_yield")

    def design(suite):
        # First pair reproduces the earlier actors. Neither the case name nor
        # departure time is a feature of the monitor.
        for side in (1, -1):
            seed = 97000 if side == 1 else 97010
            conditions = [(3.25, 7.0), (3.25, None), (3.25, 10.5)]
            if suite == "boundary":
                conditions = [
                    (d, t)
                    for d in (3.15, 3.25, 3.35)
                    for t in (5.6, 5.8, 5.95, 6.0, 6.1, 8.55, 8.6, 8.7, 10.15, 10.35)
                ]
            if suite == "identity":
                for i, (start, change) in enumerate(
                    ((None, 3.0), (5.8, 6.5), (7.0, 9.0), (10.25, 10.3))
                ):
                    yield approach.RelabelCase(
                        f"swap-{seed}-{i}",
                        seed,
                        False,
                        side,
                        3.25,
                        departure=start,
                        change_at=change,
                    )
                continue
            if suite == "basic":
                conditions.extend((3.25, t) for t in (4.0, 9.0, 10.25, 11.0, 12.0, 15.0))
                conditions.extend([(3.15, None), (3.35, 6.25), (3.15, 10.85), (3.35, 11.25)])
            for i, (offset, start) in enumerate(conditions):
                if suite == "carla" and side < 0:
                    continue
                yield scenes.DepartureCase(
                    f"bend-{seed}-{i:02}", seed, False, side, offset, departure=start
                )

    @contextmanager
    def worker(args, root):
        if not args.diffusion:
            yield None
            return
        with (
            (root / f"worker-{args.part}.log").open("w") as log,
            subprocess.Popen(
                [args.python, "-u", ROOT / "tools/sample_switch_path.py", args.checkpoint],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            ) as proc,
        ):
            try:
                receive(proc)
                yield proc
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--output", type=Path, required=True)
        ap.add_argument(
            "--suite", choices=("basic", "paired", "carla", "boundary", "identity"), default="basic"
        )
        ap.add_argument("--part", type=int, default=0)
        ap.add_argument("--parts", type=int, default=1)
        ap.add_argument("--carla-port", type=int)
        ap.add_argument(
            "--approach",
            action="store_true",
            help="Run rolling observation only, for comparison with archived controls",
        )
        ap.add_argument("--diffusion", action="store_true")
        ap.add_argument("--python", type=Path)
        ap.add_argument("--checkpoint", type=Path)
        args = ap.parse_args()
        if not 0 <= args.part < args.parts <= len(list(design(args.suite))):
            ap.error("Invalid partition")
        if (args.suite == "carla") != bool(args.carla_port) or (
            args.carla_port and args.parts != 1
        ):
            ap.error("CARLA needs a dedicated server port and a single process")
        if args.diffusion and not (args.python and args.checkpoint):
            ap.error("Supply --python and --checkpoint to use Diffusion Planner")
        factories = (scenes.Baseline, scenes.Monitored)
        if args.approach or args.suite == "boundary":
            factories = (approach.Approach,)
        if args.suite == "identity":
            factories = (approach.Approach, approach.Relabelled)
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        results = []
        arm = "selective" if args.diffusion else "reference"
        with worker(args, root) as proc:
            for case in list(design(args.suite))[args.part :: args.parts]:
                for factory in factories:
                    folder = root / f"{case.name}-{factory.__name__}"
                    if folder.exists():
                        raise FileExistsError(f"Refusing to overwrite {folder}")
                    r = drive(
                        proc, case, folder, arm, args.suite, args.carla_port, factory, limit=45.0
                    )
                    r["policy"] = factory.__name__
                    r["by_35"] = (
                        r["state"] == "COMPLETE"
                        and r["elapsed"] <= 35 + 1e-8
                        and not (r["collision"] or r["outside"])
                    )
                    results.append(r)
                    save(root / f"part-{args.part}.json", results)
                    print(
                        folder.name,
                        r["state"],
                        round(r["elapsed"], 2),
                        r["collision"],
                        r["outside"],
                        round(r["min_gap"], 3),
                        flush=True,
                    )

    if __name__ == "__main__":
        main()
