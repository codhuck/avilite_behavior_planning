"""Execute matched BasicSim drives with frozen, resumed and restarted path generation."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, digest, np, plugin, save
    from check_crossing_loop import challenges, loop, read, sha
    from check_switch_refresh import advance, generate, receive

    moving = importlib.import_module(plugin.__name__ + ".scenarios.moving_refresh")

    def run(proc, case, lane, folder, mode):
        folder.mkdir()
        f = loop.LoopFixture(case, lane)
        try:
            advance(f, 1.35)
            request = f.skills.request_id
            if mode == "reference":
                advance(f, 1.5)
                f.intervene("reactive")
                f.enable_probe()
                advance(f, 1.70)
                r = dict(
                    name=case.name, mode=mode, check="reference", applied=False, late=False, nfe=0
                )
            else:
                r, xy, source = generate(proc, f, folder, mode, live=True)
                if not r["late"]:
                    reason, offset = moving.apply_prediction(f, xy, source, request)
                    r.update(check=reason, applied=reason == "clear", offset=offset)
            r["prefix"] = digest(f.records)
            r["speed"] = f.ex.ego_state.velocity
            active = f.skills._active_route
            f.tick(replan_dt=0.2)
            if r["applied"]:
                path = f.ex.local_planner.get_local_plan().path
                # Velocity planning removes the already travelled prefix.
                if (
                    f.skills.request_id != request
                    or len(path) < 2
                    or not np.array_equal(path, active.path[-len(path) :])
                ):
                    raise RuntimeError("Correction did not reach local planning")
                save(folder / "active.json", dict(path=path, steer=f.ex._last_cmd.steer))
            outcome = f.finish()
            save(folder / "drive.json", outcome)
            r.update({k: v for k, v in outcome.items() if k not in ("history", "telemetry")})
            r["max_abs_y"] = max(abs(t["y"]) for t in outcome["telemetry"])
            return r
        finally:
            f.ex.stop()

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        for name in ("matrix", "output", "python", "checkpoint"):
            ap.add_argument("--" + name, type=Path, required=True)
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True)
        manifest = read(args.matrix / "manifest.json")
        rows = []
        save(
            root / "manifest.json",
            dict(
                model=sha(args.checkpoint / "model.pth"),
                matrix=sha(args.matrix / "manifest.json"),
                sources={
                    p.name: sha(p)
                    for p in [
                        Path(__file__),
                        ROOT / "tools/check_switch_refresh.py",
                        ROOT / "tools/sample_switch_path.py",
                        Path(moving.__file__),
                        Path(loop.__file__),
                        ROOT / "planning/crossing_probe.py",
                    ]
                },
            ),
        )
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
                cases = [s for s in challenges.walkers() if s.ack == 0]
                for i, case in enumerate(cases):
                    path = args.matrix / (case.town + ".json")
                    if sha(path) != manifest["maps"][case.town]["geometry"]:
                        raise ValueError("Road changed")
                    modes = ["reference", "finish", "refresh", "restart"]
                    group = []
                    for mode in modes[i % 4 :] + modes[: i % 4]:
                        r = run(proc, case, read(path), root / (case.name + "-" + mode), mode)
                        group.append(r)
                        print(
                            case.name,
                            mode,
                            r["check"],
                            r["state"],
                            r["collision"],
                            r["max_abs_y"],
                            flush=True,
                        )
                    if len({r["prefix"] for r in group}) != 1:
                        raise RuntimeError("Pre-release inputs differ")
                    rows.extend(group)
                    save(root / "summary.json", rows)
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    if __name__ == "__main__":
        main()
