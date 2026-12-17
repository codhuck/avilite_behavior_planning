"""Compare recovery choices from an already interrupted bypass in BasicSim."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    import logging
    import random
    from dataclasses import asdict
    from pathlib import Path

    # The paired runner configures single-thread BLAS before importing NumPy.
    import check_behavior_counterfactuals as runner
    import numpy as np

    class InterruptedBypass(runner.scenes.CounterfactualFixture):
        """Reach the first stopped WAIT after a legacy bypass, then fork it."""

        branching = False

        def prepare_checkpoint(self):
            super().prepare_checkpoint()
            super().intervene("request_bypass")
            seen_bypass = False
            for _ in range(1600):
                row = self.tick()
                seen_bypass |= self.skills.active == runner.scenes.BehaviorAction.BYPASS
                if row["collision"] or self.task.state in {"COMPLETE", "BLOCKED"}:
                    raise RuntimeError("Prefix terminated before an interrupted bypass")
                if (
                    seen_bypass
                    and self.task.pending is not None
                    and self.task.pending.action.name == "wait"
                    and self.task.stopped(self.ex)
                ):
                    self.branching = True
                    return self.checkpoint()
            raise RuntimeError("No interrupted bypass checkpoint")

        def intervene(self, intent):
            if not self.branching or intent not in {"legacy", "timed_only", "timed_rejoin"}:
                raise ValueError("Unknown recovery intervention")
            self.skills.timed_clearance = intent != "legacy"
            self.skills.allow_rejoin = intent == "timed_rejoin"
            self.decision_stamp = self.ex.elapsed_sim_time
            # Both new modes inherit the same installed WAIT/controller and
            # change moving plans only through the stopped task-start boundary.

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        random.seed(0)
        np.random.seed(0)
        logging.basicConfig(level=logging.ERROR)
        names = {
            "moving-2-traffic-160-delay-0",
            "moving-2-traffic-160-delay-4",
            "moving-3-traffic-160-delay-4",
        }
        cases = [c for c in runner.scenes.transition_cases() if c.name in names]
        runner.save(
            args.output / "manifest.json",
            dict(
                cases=[asdict(c) for c in cases],
                backend="BasicSim",
                prefix="legacy stack until first stopped WAIT after bypass",
                selection="three retained development failures, not a held-out test",
                repeats=2,
                source_hashes={
                    str(p.relative_to(runner.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in runner.source_files(runner.ROOT)
                },
            ),
        )
        results = []
        for case in cases:
            directory = args.output / case.name
            directory.mkdir()
            f = InterruptedBypass(case)
            try:
                checkpoint = f.prepare_checkpoint()
                runner.save(directory / "checkpoint.json", checkpoint)
                snapshot_hash = runner.digest(checkpoint)
                outcomes = []
                valid = True
                for intent in ("legacy", "timed_only", "timed_rejoin"):
                    repeats = [
                        runner.fork_run(f, intent, directory / f"{intent}-{i}.json")
                        for i in range(2)
                    ]
                    valid &= all(r.get("valid", False) for r in repeats)
                    valid &= repeats[0] == repeats[1]
                    valid &= all(r.get("checkpoint_hash") == snapshot_hash for r in repeats)
                    outcomes.append(
                        {k: v for k, v in repeats[0].items() if k not in {"history", "telemetry"}}
                    )
                valid &= runner.digest(f.checkpoint()) == snapshot_hash
                valid &= len({o.get("rng_hash") for o in outcomes}) == 1
                valid &= len({runner.serialized(o.get("features")) for o in outcomes}) == 1
                result = dict(case=asdict(case), valid=valid, outcomes=outcomes)
                results.append(result)
                runner.save(directory / "result.json", result)
                runner.save(args.output / "summary.json", dict(cases=results, total=len(cases)))
                print(
                    json.dumps(
                        dict(
                            case=case.name,
                            valid=valid,
                            safe=[o.get("safe_completion") for o in outcomes],
                        )
                    ),
                    flush=True,
                )
            finally:
                f.ex.stop()
        return 0 if all(r["valid"] for r in results) else 1

    if __name__ == "__main__":
        raise SystemExit(main())
