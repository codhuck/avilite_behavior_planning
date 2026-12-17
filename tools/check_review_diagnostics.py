"""Run diagnostic controls separately from the frozen evaluation set."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    from dataclasses import replace
    from pathlib import Path

    from check_correction_review import ROOT, drive, plugin, receive, review, save

    controls = importlib.import_module(plugin.__name__ + ".scenarios.review_diagnostics")

    def design(late=False):
        for case in review.cases():
            if case.bypass:
                continue
            if late:
                case = replace(
                    case, seed=case.seed + 300, name="late-" + str(case.seed + 300), offset=3.1
                )
                yield case, controls.LateBayFixture, ("reference", "refresh", "selective")
                continue
            if case.variant == 0:
                yield case, controls.DepartureFixture, ("reference", "selective")
                yield case, controls.StaticFixture, ("reference",)
            case = replace(
                case, seed=case.seed + 200, name="bay-" + str(case.seed + 200), offset=3.1
            )
            yield case, controls.BayFixture, ("reference", "refresh", "selective")

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        for name in ("output", "python", "checkpoint"):
            ap.add_argument("--" + name, type=Path, required=True)
        ap.add_argument("--late", action="store_true")
        ap.add_argument("--carla-port", type=int)
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True)
        rows = []
        with (
            (root / "worker.log").open("w") as log,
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
                for case, factory, arms in design(args.late):
                    group = factory.__name__
                    for arm in arms:
                        folder = root / f"{group}-{case.name}-{arm}"
                        r = drive(
                            proc,
                            case,
                            folder,
                            arm,
                            "carla" if args.carla_port else group,
                            args.carla_port,
                            factory,
                        )
                        rows.append(r)
                        save(root / "summary.json", rows)
                        print(
                            folder.name,
                            r["state"],
                            r["collision"],
                            round(r["elapsed"], 2),
                            [e["check"] for e in r["events"]],
                            flush=True,
                        )
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if __name__ == "__main__":
        main()
