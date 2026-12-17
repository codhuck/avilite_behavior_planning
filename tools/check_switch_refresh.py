"""Run a resumable planner in shadow mode alongside moving AVLite crossing trials."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    import logging
    import select
    import subprocess
    import time
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, np, save
    from check_motion_diffusion import diffusion, rules
    from collect_motion_choices import read, sha
    from collect_switch_challenges import challenges

    def snapshot(f, folder, stage, *, mask=False):
        pm = f.ex.pm
        ego = pm.ego_vehicle
        pose = [ego.x, ego.y, ego.theta]
        actors = {
            a.agent_id: (a.x, a.y, a.theta, a.velocity, a.width, a.length, True)
            for a in pm.agent_vehicles
        }
        if mask:
            actors = {}
        raw = diffusion.vector_input(f.skills._active_route, ego, [actors])
        # Do not invent earlier detections of a newly visible pedestrian.
        raw["neighbor_agents_past"][:, :, :-1] = 0
        path = folder / (stage + ".npz")
        np.savez(path, **raw)
        return dict(
            stage=stage,
            stamp=float(pm.behavior_observed_at),
            pose=pose,
            ids=sorted(actors),
            speed=ego.velocity,
            file=str(path),
        )

    def send(proc, packet):
        proc.stdin.write(json.dumps(packet, allow_nan=False) + "\n")
        proc.stdin.flush()

    def receive(proc):
        while select.select([proc.stdout], [], [], 45)[0]:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Planner worker exited. Check worker.log")
            if line.startswith("@motion@"):
                return json.loads(line[len("@motion@") :])
        raise TimeoutError("No response from planner worker")

    def advance(f, until, origin=None):
        while f.ex.elapsed_sim_time + 1e-8 < until:
            f.tick(replan_dt=0.2)
            if origin is not None:
                time.sleep(max(0.0, origin + f.ex.elapsed_sim_time - time.monotonic()))

    def check(f, xy, source, release):
        # Geometric shadow check only. Never replace the live controller's active stack.
        ctx = f.context(f.ex)
        action = diffusion.BehaviorAction.FOLLOW
        if (
            not ctx.fresh()
            or ctx.yield_required
            or f.task.state != "RUNNING"
            or f.skills.active != action
        ):
            return "tree_hold"
        if release - source["stamp"] > 0.5 + 1e-8:
            return "expired"
        route = f.skills._active_route
        # Blend in world coordinates starting at the release position. Keep the
        # traveled prefix fixed. Samples in the old frame need rigid transport.
        x, y, h = source["pose"]
        c, s = np.cos(h), np.sin(h)
        world = xy @ np.array([[c, s], [-s, c]]) + [x, y]
        ego = f.ex.pm.ego_vehicle
        try:
            path, _ = diffusion.blend(route, (ego.x, ego.y, 0.0), world - [ego.x, ego.y])
        except ValueError as err:
            return str(err)
        proposal = rules.route_plan(path, max(route.velocity))
        return f.skills._route_check(f.ex, action, proposal=proposal, context=ctx)

    def generate(proc, f, folder, mode, *, live=False):
        case = f.spec
        advance(f, 1.35)
        first = snapshot(f, folder, "start")
        first.update(seed=case.seed, mode=mode)
        started = time.monotonic()
        origin = started - f.ex.elapsed_sim_time
        send(proc, first)
        advance(f, 1.5, origin)
        prefix = receive(proc)
        if prefix["nfe"] != 6:
            raise RuntimeError("Unequal prefix budget")
        second = snapshot(f, folder, "complete", mask=mode == "ego_only")
        if (
            first["ids"]
            or second["ids"] != ([] if mode == "ego_only" else [2])
            or min(first["speed"], second["speed"]) <= 0.1
        ):
            raise RuntimeError("Expected a new crossing observation while moving")
        second["output"] = str(folder / "trajectory.npy")
        # Keep execution identical for all modes.
        f.intervene("reactive")
        if live:
            f.enable_probe()
        sent = time.monotonic()
        send(proc, second)
        advance(f, 1.70, origin)
        result = receive(proc)
        ready_at = result["ready_at"] - started
        overdue = ready_at > 0.35
        if result["nfe"] != (11 if mode == "original" else 12):
            raise RuntimeError("Unequal decoder budget")
        xy = np.load(second["output"], allow_pickle=False)
        source = first if mode in ("finish", "original") else second
        release = f.ex.elapsed_sim_time
        reason = "late" if overdue else ("pending" if live else check(f, xy, source, release))
        return (
            dict(
                name=case.name,
                mode=mode,
                first=first,
                second=second,
                release=release,
                refresh_at_wall_s=sent - started,
                ready_at_wall_s=ready_at,
                observation_age=release - source["stamp"],
                worker_s=prefix["seconds"] + result["seconds"],
                nfe=result["nfe"],
                transport=result["transport"],
                late=overdue,
                check=reason,
                release_x=f.ex.pm.ego_vehicle.x,
                applied=False,
            ),
            xy,
            source,
        )

    def run(proc, case, lane, folder, mode):
        folder.mkdir()
        f = challenges.WalkerFixture(case, lane)
        try:
            return generate(proc, f, folder, mode)[0]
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
                protocol=sha(Path(__file__)),
                worker=sha(ROOT / "tools/sample_switch_path.py"),
                weights=sha(args.checkpoint / "model.pth"),
                config=sha(args.checkpoint / "args.json"),
                matrix=sha(args.matrix / "manifest.json"),
            ),
        )
        with (
            (root / "worker.log").open("w") as err,
            subprocess.Popen(
                [args.python, "-u", ROOT / "tools/sample_switch_path.py", args.checkpoint],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
            ) as proc,
        ):
            try:
                receive(proc)
                for i, case in enumerate(
                    s for s in challenges.walkers() if not s.ack and s.target > s.walk
                ):
                    lane = args.matrix / (case.town + ".json")
                    if sha(lane) != manifest["maps"][case.town]["geometry"]:
                        raise ValueError("Changed road")
                    modes = ["finish", "refresh", "restart", "ego_only", "original"]
                    for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
                        r = run(proc, case, read(lane), root / (case.name + "-" + mode), mode)
                        rows.append(r)
                        save(root / "summary.json", rows)
                        print(
                            case.name,
                            mode,
                            r["check"],
                            r["late"],
                            round(r["worker_s"], 3),
                            flush=True,
                        )
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()

    if __name__ == "__main__":
        main()
