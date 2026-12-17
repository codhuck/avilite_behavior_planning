"""Run paired AVLite turns and bypasses with repeated Diffusion Planner corrections."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import subprocess
    import time
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, digest, np, plugin, save
    from check_switch_refresh import advance, read, receive, send, sha
    from shapely.geometry import Point

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.curve_refresh")
    STARTS = (1.35, 5.35, 10.35, 12.35, 14.35)
    DISTANCES = (7.0, 26.0, 32.0, 38.0)
    MODES = ("reference", "finish", "refresh", "restart")
    BUDGET = 0.35

    def snapshot(f, folder, stage):
        ego = f.ex.pm.ego_vehicle
        file = folder / (stage + ".npz")
        np.savez(file, **f.observation())
        return dict(
            stage=stage,
            stamp=float(f.ex.pm.behavior_observed_at),
            pose=[ego.x, ego.y, ego.theta],
            ids=sorted(f.frames[-1]),
            file=str(file),
        )

    def update(proc, f, folder, mode, index, start):
        folder.mkdir(exist_ok=True)
        request = f.skills.request_id
        event = dict(
            start=start,
            applied=False,
            executed=False,
            nfe=0,
            check="reference",
            late=False,
            offset=0.0,
            initial_action=f.skills.active,
        )
        if mode == "reference":
            advance(f, start + BUDGET)
        else:
            first = snapshot(f, folder, "start")
            first.update(mode=mode, seed=f.spec.seed * 10 + index)
            begin = time.monotonic()
            origin = begin - f.ex.elapsed_sim_time
            send(proc, first)
            advance(f, start + 0.15, origin)
            prefix = receive(proc)
            second = snapshot(f, folder, "complete")
            second["output"] = str(folder / "trajectory.npy")
            send(proc, second)
            advance(f, start + BUDGET, origin)
            result = receive(proc)
            if prefix["nfe"] != 6 or result["nfe"] != 12:
                raise RuntimeError("Decoder budget changed")
            ready = result["ready_at"] - begin
            source = first if mode == "finish" else second
            event.update(
                nfe=result["nfe"],
                ready_s=ready,
                late=ready > BUDGET,
                worker_s=prefix["seconds"] + result["seconds"],
                transport=result["transport"],
                first=first,
                second=second,
                check="late",
            )
            if not event["late"]:
                xy = np.load(second["output"], allow_pickle=False)
                t = time.monotonic()
                reason, offset = f.refine(xy, source, request)
                event.update(
                    check=reason,
                    applied=reason == "clear",
                    offset=offset,
                    check_s=time.monotonic() - t,
                )
        event.update(
            release=f.ex.elapsed_sim_time,
            speed=f.ex.ego_state.velocity,
            state=f.task.state,
            action=f.skills.active,
            same_request=request == f.skills.request_id,
        )
        # Force the same planning tick even for a reference path or a rejected proposal.
        if f.task.state == "RUNNING" and f.skills.active == f.action:
            f.ex.invalidate_planning()
        active = f.skills._active_route
        f.tick()
        if event["applied"]:
            local = f.ex.local_planner.get_local_plan()
            path = local.path if local is not None else []
            event["executed"] = bool(
                f.skills.request_id == request
                and f.skills.active == f.action
                and f.task.state == "RUNNING"
                and not f.ex.motion_holds
                and len(path) >= 2
                and np.array_equal(path, active.path[-len(path) :])
            )
            save(
                folder / "active.json",
                dict(path=path, installed=active.path, steer=f.ex._last_cmd.steer),
            )
        return event

    def wait_for_progress(f, threshold, *, limit=35.0):
        while f.ex.elapsed_sim_time + BUDGET < limit:
            if f.task.state in ("BLOCKED", "CANCELLED", "COMPLETE") or f.records[-1]["collision"]:
                break
            ego = f.ex.pm.ego_vehicle
            if (
                f.task.state == "RUNNING"
                and f.skills.active == f.action
                and not f.ex.motion_holds
                and ego.velocity > 0.1
                and f.line.project(Point(ego.x, ego.y)) >= threshold
            ):
                return True
            f.tick()
        return False

    def run(proc, case, folder, mode, schedule):
        f = scenes.CurveFixture(case)
        try:
            events = []
            advance(f, STARTS[0])
            prefix = digest(f.records)
            for i, start in enumerate(STARTS):
                if schedule == "progress" and i:
                    if not wait_for_progress(f, DISTANCES[i - 1]):
                        break
                    start = f.ex.elapsed_sim_time
                else:
                    advance(f, start)
                events.append(update(proc, f, folder / str(i), mode, i, start))
            while f.ex.elapsed_sim_time < 35 - 1e-8 and f.task.state not in (
                "BLOCKED",
                "CANCELLED",
                "COMPLETE",
            ):
                if f.tick()["collision"]:
                    break
            rows = f.records
            clean = not any(r["collision"] or r["outside"] for r in rows)
            r = dict(
                case=asdict(case),
                schedule=schedule,
                mode=mode,
                prefix=prefix,
                events=events,
                state=f.task.state,
                elapsed=rows[-1]["time"],
                collision=any(t["collision"] for t in rows),
                outside=any(t["outside"] for t in rows),
                min_gap=f.min_gap,
                on_time=clean and f.task.state == "COMPLETE" and rows[-1]["time"] <= 24 + 1e-8,
                waiting=sum(t["speed"] < 0.05 for t in rows) * 0.05,
                max_error=max(f.line.distance(Point(t["x"], t["y"])) for t in rows),
            )
            save(folder / "drive.json", dict(telemetry=rows, history=f.task.history, **r))
            return r
        finally:
            f.ex.stop()

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        for k in ("output", "python", "checkpoint"):
            p.add_argument("--" + k, type=Path, required=True)
        p.add_argument("--schedule", choices=("timer", "progress"), default="timer")
        p.add_argument("--part", type=int, default=0)
        p.add_argument("--parts", type=int, default=1)
        args = p.parse_args()
        if not 0 <= args.part < args.parts:
            p.error("Invalid shard")
        logging.disable(logging.WARNING)
        root = args.output.resolve()
        root.mkdir(parents=True, exist_ok=True)
        meta = dict(
            model=sha(args.checkpoint / "model.pth"),
            config=sha(args.checkpoint / "args.json"),
            inputs={
                s: sha(ROOT / s)
                for s in (
                    "tools/check_curve_refresh.py",
                    "tools/sample_switch_path.py",
                    "tools/check_switch_refresh.py",
                    "scenarios/curve_refresh.py",
                    "scenarios/moving_refresh.py",
                    "planning/curve_correction.py",
                    "planning/motion_diffusion.py",
                    "execution/behavior_skills.py",
                )
            },
            parts=args.parts,
            schedule=args.schedule,
        )
        manifest = root / f"manifest-{args.part}.json"
        if manifest.exists() and read(manifest) != meta:
            raise ValueError("Inputs changed. Use a fresh output directory.")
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
                for i, case in enumerate(scenes.cases()):
                    if i % args.parts != args.part:
                        continue
                    group = []
                    for mode in MODES[i % 4 :] + MODES[: i % 4]:
                        folder = root / (case.name + "-" + mode)
                        folder.mkdir(exist_ok=True)
                        done = folder / "drive.json"
                        if done.exists():
                            row = {
                                k: v
                                for k, v in read(done).items()
                                if k not in ("history", "telemetry")
                            }
                        else:
                            row = run(proc, case, folder, mode, args.schedule)
                        group.append(row)
                        print(
                            case.name,
                            mode,
                            row["state"],
                            round(row["elapsed"], 2),
                            [e["check"] for e in row["events"]],
                            flush=True,
                        )
                    if len({r["prefix"] for r in group}) != 1:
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
