"""Compare latched yield and control-rate reserve on matched BasicSim crossings."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict, replace
    from pathlib import Path

    from check_behavior_counterfactuals import digest, plugin, save
    from check_crossing_reserve import additional, challenges, choice, read, reserve, sha

    loop = importlib.import_module(plugin.__name__ + ".scenarios.crossing_loop")

    def design():
        for c in [*challenges.walkers(), *additional()]:
            yield "original", c
            if c.town == "Town06" and c.ack != 3 and c.target > c.walk:
                for change in (2.5, 2.75, 3.25, 3.75, 4.25, 4.75):
                    yield "stress", replace(c, change=change)
        for i, town in enumerate(challenges.LENGTHS):
            for j, (distance, y, v, t) in enumerate(
                ((8.6, 9.7, 0.5, 2.7), (10.6, 10.2, 0.58, 3.1), (11.4, 10.5, 0.55, 3.45))
            ):
                spec = challenges.WalkerScript(
                    town, 95800 + i * 10 + j, distance, y, v, 0.6, v, t, 2.5
                )
                yield "retreat", spec
                yield "late", replace(spec, target=3.5)

    def run(group, spec, lane, model, arm, folder):
        fixture = loop.RetreatFixture if group == "retreat" else loop.LoopFixture
        f = fixture(spec, lane)
        try:
            snap = f.prepare_checkpoint()
            # Each executor has its own random task epoch. Compare the sequence number.
            snap["history"] = [
                dict(h, request_id=h["request_id"].split("-")[-1]) if "request_id" in h else h
                for h in snap["history"]
            ]
            checkpoint = digest(snap)
            features = f.features()
            policy = choice.TransitionTree(model)
            request = policy.request(features)
            f.intervene(request)
            f.task.policy = policy
            if arm == "reserve":
                f.task.policy = reserve.CrossingReserve(policy, f.ex.pm)
            else:
                f.enable_probe()
            r = f.finish()
            r.update(
                checkpoint=checkpoint,
                features=features,
                request=request,
                events=f.task.probe.events if f.task.probe else [],
            )
            save(folder / (arm + ".json"), r)
            return {k: v for k, v in r.items() if k not in ("telemetry", "history")}
        finally:
            f.ex.stop()

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        for arg in ("matrix", "model", "output"):
            p.add_argument("--" + arg, type=Path, required=True)
        p.add_argument("--part", type=int, default=0)
        p.add_argument("--parts", type=int, default=1)
        args = p.parse_args()
        if not 0 <= args.part < args.parts:
            p.error("Invalid shard")
        logging.disable(logging.WARNING)
        root = args.output
        root.mkdir(parents=True, exist_ok=True)
        model = read(args.model)["paired"]
        maps = read(args.matrix / "manifest.json")["maps"]
        rows = []
        for i, (group, spec) in enumerate(design()):
            if i % args.parts != args.part:
                continue
            folder = root / f"{i:03}-{group}-{spec.name}"
            folder.mkdir()
            path = args.matrix / (spec.town + ".json")
            if sha(path) != maps[spec.town]["geometry"]:
                raise ValueError("Road changed")
            lane = read(path)
            a, b = [run(group, spec, lane, model, arm, folder) for arm in ("reserve", "probe")]
            if any(a[k] != b[k] for k in ("checkpoint", "features", "request")):
                raise ValueError("Unmatched inputs")
            rows.append(dict(index=i, group=group, case=asdict(spec), reserve=a, probe=b))
            save(root / f"part-{args.part}.json", rows)
            print(
                i, group, spec.name, b["state"], b["collision"], round(b["waiting"], 2), flush=True
            )

    if __name__ == "__main__":
        main()
