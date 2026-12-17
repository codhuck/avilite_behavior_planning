"""Evaluate an optional correction veto with matched AVLite and CARLA drives."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    from dataclasses import asdict
    from pathlib import Path

    from check_curve_refresh import (
        DISTANCES,
        ROOT,
        STARTS,
        advance,
        digest,
        plugin,
        read,
        receive,
        save,
        scenes,
        sha,
        update,
        wait_for_progress,
    )

    review = importlib.import_module(plugin.__name__ + ".scenarios.correction_review")
    policy = importlib.import_module(plugin.__name__ + ".planning.correction_review")
    backend = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices_carla")
    ARMS = ("reference", "refresh", "selective", "restart")

    def design(suite):
        if suite == "development":
            return [c for c in scenes.cases() if c.seed == 96110]
        cases = list(review.cases())
        if suite == "carla":
            return [cases[i] for i in (0, 7)]
        return cases

    def drive(proc, case, folder, arm, suite, port, factory=review.ReviewFixture, *, limit=35.0):
        folder.mkdir(exist_ok=True)
        session = backend.ChoiceCarlaSession(port) if suite == "carla" else None
        f = factory(case, arm == "selective", development=suite == "development")
        try:
            if session:
                session.start()
                f.ex.world = session.create_world(f.ex)
            advance(f, STARTS[0])
            prefix = digest(f.records)
            events = []
            for i in range(1 + len(DISTANCES)):
                if i and not wait_for_progress(f, DISTANCES[i - 1], limit=limit):
                    break
                f.review = None
                e = update(
                    proc,
                    f,
                    folder / str(i),
                    "refresh" if arm == "selective" else arm,
                    i,
                    f.ex.elapsed_sim_time,
                )
                e["review"] = f.review
                events.append(e)
            while f.ex.elapsed_sim_time < limit - 1e-8 and f.task.state not in (
                "BLOCKED",
                "CANCELLED",
                "COMPLETE",
            ):
                if f.records[-1]["collision"] or f.tick()["collision"]:
                    break
            trace = f.records
            contacts = list(session.bridge.contacts) if session else []
            collision = bool(contacts) or any(t["collision"] for t in trace)
            outside = any(t["outside"] for t in trace)
            elapsed = trace[-1]["time"]
            result = dict(
                case=asdict(case),
                arm=arm,
                suite=suite,
                prefix=prefix,
                events=events,
                collision=collision,
                contacts=contacts,
                outside=outside,
                state=f.task.state,
                elapsed=elapsed,
                min_gap=f.min_gap if any("gap" in t for t in trace) else None,
                on_time=f.task.state == "COMPLETE"
                and elapsed <= 24 + 1e-8
                and not collision
                and not outside,
                waiting=0.05 * sum(t["speed"] < 0.05 for t in trace),
                carla_version=session.session.version if session else None,
            )
        finally:
            try:
                f.ex.stop()
            finally:
                if session:
                    session.close()
        save(folder / "drive.json", dict(**result, telemetry=trace, history=f.task.history))
        return result

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        for k in ("output", "python", "checkpoint"):
            p.add_argument("--" + k, type=Path, required=True)
        p.add_argument("--suite", choices=("development", "basic", "carla"), default="basic")
        p.add_argument("--port", type=int, default=2290)
        p.add_argument("--part", type=int, default=0)
        p.add_argument("--parts", type=int, default=1)
        args = p.parse_args()
        if not 0 <= args.part < args.parts or (args.suite == "carla" and args.parts != 1):
            p.error("Use valid shards and a single driver per CARLA server")
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        cases = design(args.suite)
        manifest = root / f"manifest-{args.part}.json"
        sources = [
            "tools/check_correction_review.py",
            "tools/check_curve_refresh.py",
            "tools/check_switch_refresh.py",
            "tools/sample_switch_path.py",
            "scenarios/curve_refresh.py",
            "scenarios/moving_refresh.py",
            "scenarios/correction_review.py",
            "scenarios/behavior_choices_carla.py",
            "planning/curve_correction.py",
            "planning/correction_review.py",
            "planning/route_stopping.py",
            "execution/behavior_skills.py",
        ]
        meta = dict(
            model=sha(args.checkpoint / "model.pth"),
            configuration=sha(args.checkpoint / "args.json"),
            files={s: sha(ROOT / s) for s in sources},
            cases=[asdict(c) for c in cases],
            arms=list(ARMS),
            limits=asdict(policy.ReviewLimits()),
            parts=args.parts,
            suite=args.suite,
        )
        if manifest.exists() and read(manifest) != meta:
            raise ValueError("Experiment changed. Choose a new output directory.")
        save(manifest, meta)
        rows = []
        with (
            (root / f"worker-{args.part}.log").open("a") as log,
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
                for i, case in enumerate(cases):
                    if i % args.parts != args.part:
                        continue
                    group = []
                    for arm in ARMS[i % 4 :] + ARMS[: i % 4]:
                        folder = root / (case.name + "-" + arm)
                        done = folder / "drive.json"
                        if done.exists():
                            row = {
                                k: v
                                for k, v in read(done).items()
                                if k not in ("history", "telemetry")
                            }
                        else:
                            row = drive(proc, case, folder, arm, args.suite, args.port)
                        group.append(row)
                        print(
                            case.name,
                            arm,
                            row["state"],
                            round(row["elapsed"], 2),
                            row["collision"],
                            row["outside"],
                            [e["check"] for e in row["events"]],
                            flush=True,
                        )
                    if args.suite != "carla" and len({r["prefix"] for r in group}) != 1:
                        raise RuntimeError("Mismatched initial traces")
                    rows.extend(group)
                    save(root / f"part-{args.part}.json", rows)
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    if __name__ == "__main__":
        main()
