"""Collect finite-search repair targets with geometry-disjoint evaluation splits."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    import time
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--counts", nargs=3, type=int, default=[96, 24, 24])
        args = parser.parse_args()
        if any(n < 4 for n in args.counts):
            parser.error("At least four contexts per split required")
        args.output.mkdir(parents=True, exist_ok=False)
        package = load_plugin().__name__
        bench = importlib.import_module(package + ".scenarios.plan_repair")
        contract = importlib.import_module(package + ".planning.plan_repair")
        motion = importlib.import_module(package + ".planning.repair_motion")
        search = importlib.import_module(package + ".planning.repair_search")
        records, arrays = [], {}
        for split, count, offset in zip(
            ("train", "validation", "test"), args.counts, (10000, 20000, 30000)
        ):
            rows = []
            for index in range(count):
                seed = offset + index
                request, road = bench.snapshot_case(seed, family=split)
                started = time.perf_counter()
                full_mask, candidates = contract.enumerate_repairs(request, "full")
                accepted = []
                rejected = {}
                for tokens in candidates:
                    try:
                        plan = request.behavior.patch(tokens, full_mask, request.anchor)
                        trajectory = motion.compile_repair(request, plan)
                        check = motion.geometric_check(trajectory, plan, request.observation, road)
                        if check.status == contract.CheckStatus.ACCEPTED:
                            accepted.append(
                                (search.repair_score(request, plan, trajectory), tokens)
                            )
                        else:
                            rejected[check.reason] = rejected.get(check.reason, 0) + 1
                    except ValueError as error:
                        key = str(error)
                        rejected[key] = rejected.get(key, 0) + 1
                accepted.sort()
                scopes = []
                for scope in search.SCOPES:
                    mask = contract.repair_mask(request, scope)
                    valid = [
                        (cost, tokens)
                        for cost, tokens in accepted
                        if all(
                            m or a == b for m, a, b in zip(mask, tokens, request.behavior.tokens)
                        )
                    ]
                    scopes.append((mask, valid))
                available = [i for i, (_, valid) in enumerate(scopes) if valid]
                label = (
                    min(available, key=lambda i: (scopes[i][1][0][0] + 0.2 * sum(scopes[i][0]), i))
                    if available
                    else -1
                )
                if label >= 0:
                    for mask, valid in scopes:
                        # Retain near-optimal alternatives instead of one arbitrary teacher token.
                        if not valid:
                            continue
                        for cost, tokens in valid[:4]:
                            if cost <= valid[0][0] + 2:
                                rows.append(
                                    (
                                        contract.request_features(request),
                                        request.behavior.tokens,
                                        mask,
                                        tokens,
                                        label,
                                        seed,
                                    )
                                )
                record = dict(
                    split=split,
                    seed=seed,
                    bus_x=request.behavior.bus_x,
                    observed_conflict=request.conflict.reason,
                    candidates=len(candidates),
                    feasible=len(accepted),
                    scope_label=label,
                    seconds=time.perf_counter() - started,
                    rejected=rejected,
                )
                records.append(record)
                with (args.output / "contexts.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                if index % 8 == 0:
                    print(split, index + 1, "/", count, "feasible", len(accepted), flush=True)
            if not rows:
                raise RuntimeError("No feasible targets; inspect contexts.jsonl")
            for name, column, dtype in (
                ("x", 0, np.float32),
                ("old", 1, np.int64),
                ("mask", 2, bool),
                ("y", 3, np.int64),
                ("scope", 4, np.int64),
                ("context", 5, np.int64),
            ):
                arrays[split + "_" + name] = np.asarray([r[column] for r in rows], dtype=dtype)
        np.savez_compressed(args.output / "data.npz", **arrays)
        report = dict(
            counts=dict(zip(("train", "validation", "test"), args.counts)),
            data_sha256=hashlib.sha256((args.output / "data.npz").read_bytes()).hexdigest(),
            contexts_without_feasible_candidate=sum(r["scope_label"] < 0 for r in records),
            supervision="finite observed-CV geometry search, NOT physical outcome labels",
            limitations=[
                "four fixed maneuver slots",
                "three choices per slot",
                "no future actor script",
                "no infeasibility proof",
                "range of bus positions separated by split",
            ],
        )
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")

    if __name__ == "__main__":
        main()
