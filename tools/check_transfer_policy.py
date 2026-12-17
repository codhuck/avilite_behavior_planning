"""Execute a frozen two-request policy online, then compare against paired replays."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import logging
    import multiprocessing
    import random
    import re
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, digest, np, save, source_files
    from check_guarded_transfer import guarded, read, scenes, sha
    from train_behavior_transfer import metrics, ranker

    def drive(job):
        spec, lane, model, root = job
        logging.disable(logging.WARNING)
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        fixture = guarded.GuardedTransferFixture(spec, lane)
        try:
            snap = fixture.prepare_checkpoint()
            save(root / (spec.name + "-checkpoint.json"), snap)
            snap_hash = digest(snap)
            rng_hash = digest([random.getstate(), np.random.get_state()])
            obs = fixture.features()
            scores = ranker.predict(model, obs)
            intent = ranker.choose(scores)
            fixture.intervene(intent)
            result = fixture.finish()
            result.update(
                intent=intent,
                checkpoint_hash=snap_hash,
                rng_hash=rng_hash,
                features=obs,
                valid=True,
            )
            save(root / (spec.name + ".json"), result)
            return dict(case=spec.name, action=intent, scores=scores)
        finally:
            fixture.ex.stop()

    def align_epoch(snapshot, history, reference):
        """Rename only the run UUID. Keep all request sequence numbers and ownership."""
        epoch = snapshot["task"]["request_id"].split("-")[0]
        target = reference["task"]["request_id"].split("-")[0]
        if any(not re.fullmatch("[a-f0-9]{32}", v) for v in (epoch, target)):
            raise ValueError("Unexpected request epoch")
        for event in [snapshot["task"], *snapshot["history"], *history]:
            if "request_id" in event:
                prefix, serial = event["request_id"].split("-")
                if prefix != epoch or not serial.isdigit():
                    raise ValueError("Unexpected request owner or sequence")
                event["request_id"] = f"{target}-{serial}"

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("matrix", "guarded", "fit", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
        args = parser.parse_args()
        for folder in (args.matrix, args.guarded):
            if not (folder / "summary.json").is_file():
                parser.error(f"Finish the paired runs first in {folder}")
        source = read(args.matrix / "manifest.json")
        guarded_meta = read(args.guarded / "manifest.json")
        if guarded_meta["reference"] != sha(args.matrix / "manifest.json"):
            raise ValueError("Mismatched matrix")
        for manifest in (source, guarded_meta):
            for path, expected in manifest["source_hashes"].items():
                if sha(ROOT / path) != expected:
                    raise ValueError(f"Simulation source changed: {path}")
        model = read(args.fit / "models.json")["transition"]
        lanes = {}
        for town in scenes.SPLITS["test"]:
            path = args.matrix / (town + ".json")
            if sha(path) != source["maps"][town]["lane"]:
                raise ValueError("Unexpected test geometry")
            lanes[town] = read(path)
        specs = [s for s in scenes.matrix() if s.town in lanes]
        root = args.output
        root.mkdir(parents=True)
        save(
            root / "manifest.json",
            dict(
                model=digest(model),
                guarded=sha(args.guarded / "manifest.json"),
                source_hashes={str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)},
            ),
        )
        jobs = [(s, lanes[s.town], model, root) for s in specs]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            decisions = list(pool.map(drive, jobs))
        # Load reference outcomes only after every online drive has finished.
        selected = []
        for spec, d in zip(specs, decisions, strict=True):
            folder = (args.guarded if spec.family == "exit" else args.matrix) / spec.name
            result = read(root / (spec.name + ".json"))
            expected = read(folder / (d["action"] + "-0.json"))
            if not read(folder / "result.json")["valid"] or expected != read(
                folder / (d["action"] + "-1.json")
            ):
                raise ValueError(f"Unverified reference for {spec.name}")
            snapshot = read(root / (spec.name + "-checkpoint.json"))
            reference = read(folder / "checkpoint.json")
            if (
                digest(snapshot) != result["checkpoint_hash"]
                or digest(reference) != expected["checkpoint_hash"]
            ):
                raise ValueError(f"Checkpoint mismatch for {spec.name}")
            align_epoch(snapshot, result["history"], reference)
            # ControlCommandBase uses time.time() for this field. Record both
            # wall clocks and compare every simulated timestamp unchanged.
            d["command_wall_times"] = [s["command"]["timestamp"] for s in (snapshot, reference)]
            if not all(np.isfinite(t) and t > 0 for t in d["command_wall_times"]):
                raise ValueError("Invalid command timestamp")
            snapshot["command"]["timestamp"] = reference["command"]["timestamp"]
            result["checkpoint_hash"] = digest(snapshot)
            d["telemetry_identical"] = result["telemetry"] == expected["telemetry"]
            d["matches_after_metadata_alignment"] = snapshot == reference and result == expected
            selected.append(result)
        summary = dict(
            matches=sum(d["matches_after_metadata_alignment"] for d in decisions),
            decisions=decisions,
            metrics=metrics(selected),
        )
        save(root / "summary.json", summary)
        print(summary["matches"], summary["metrics"])
        if summary["matches"] != len(specs):
            raise SystemExit("Online execution mismatch")

    if __name__ == "__main__":
        main()
