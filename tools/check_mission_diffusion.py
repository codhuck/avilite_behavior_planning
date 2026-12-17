"""Paired mission-level comparison with held-out task graphs and explicit budgets."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import time
    from pathlib import Path

    import numpy as np
    from _bootstrap import load_plugin

    p = load_plugin()
    seq = importlib.import_module(p.__name__ + ".planning.mission_diffusion")
    rec = importlib.import_module(p.__name__ + ".planning.mission_recourse")
    bench = importlib.import_module(p.__name__ + ".scenarios.mission_suffix")
    source = importlib.import_module(p.__name__ + ".scenarios.task_recovery")
    METHODS = (
        "fixed",
        "independent",
        "random",
        "beam",
        "ar",
        "diffusion",
        "no_recourse",
        "no_repair",
        "no_retention",
        "exact",
    )

    class TimedExact(p.ContingentTaskPlanner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.audit = []

        def choose(self, *args, **kwargs):
            start = time.perf_counter()
            result = super().choose(*args, **kwargs)
            self.audit.append(
                dict(
                    planning_seconds=time.perf_counter() - start,
                    probability=result.completion_probability,
                    evaluator_states=result.states_evaluated,
                )
            )
            return result

    def summarize(rows):
        summary = {}
        rng = np.random.default_rng(99181)
        for cohort in sorted({r["cohort"] for r in rows}):
            part = [r for r in rows if r["cohort"] == cohort]
            for method in sorted({r["method"] for r in part}):
                sub = [r for r in part if r["method"] == method]
                latencies = [a["planning_seconds"] for r in sub for a in r["planning"]]
                groups = sorted({r["graph"] for r in sub})
                values = np.asarray(
                    [np.mean([r["success"] for r in sub if r["graph"] == g]) for g in groups]
                )
                boot = rng.choice(values, (2000, len(values))).mean(1)
                summary[f"{cohort}/{method}"] = dict(
                    episodes=len(sub),
                    graphs=len(groups),
                    success=sum(r["success"] for r in sub),
                    rate=float(values.mean()),
                    graph_bootstrap_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                    p50_ms=float(np.median(latencies) * 1000) if latencies else None,
                    p95_ms=float(np.quantile(latencies, 0.95) * 1000) if latencies else None,
                    mean_decisions=float(np.mean([len(r["planning"]) for r in sub])),
                    errors=sum(
                        "error" in r["reason"] or "budget exceeded" in r["reason"] for r in sub
                    ),
                )
        paired = {}
        for cohort in sorted({r["cohort"] for r in rows}):
            part = [r for r in rows if r["cohort"] == cohort]
            reference = {
                (r["graph"], r["seed"]): r["success"] for r in part if r["method"] == "diffusion"
            }
            for method in sorted({r["method"] for r in part} - {"diffusion"}):
                groups = sorted({r["graph"] for r in part})
                differences = np.asarray(
                    [
                        np.mean(
                            [
                                int(reference[(r["graph"], r["seed"])]) - int(r["success"])
                                for r in part
                                if r["method"] == method and r["graph"] == g
                            ]
                        )
                        for g in groups
                    ]
                )
                boot = rng.choice(differences, (2000, len(groups))).mean(1)
                paired[f"{cohort}/diffusion-minus-{method}"] = dict(
                    delta=float(differences.mean()),
                    graph_bootstrap_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                )
        return dict(summary=summary, paired=paired)

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--models", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--graphs", type=int, default=12)
        parser.add_argument("--worlds", type=int, default=4)
        parser.add_argument("--samples", type=int, default=16)
        parser.add_argument("--actor-seed", type=int)
        parser.add_argument("--offset", type=int, default=60000)
        parser.add_argument("--budget-ms", type=float, default=250)
        parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        model = p.MissionModel.load(args.models / "shared-model.json")
        actors = {
            k: seq.MissionSequenceModel.load(
                args.models
                / (k + (f"-{args.actor_seed}" if args.actor_seed is not None else "") + ".npz")
            )
            for k in ("diffusion", "ar")
        }
        truth = source.recovery_model()
        root = Path(__file__).resolve().parents[1]
        manifest = dict(
            seed_namespace=f"heldout:{args.offset}/{args.offset + 10000}; no model selection",
            graphs=args.graphs,
            worlds_per_graph=args.worlds,
            samples=args.samples,
            budget_ms=args.budget_ms,
            exact_reference="state cap only; not latency matched",
            backend="AVLite TaskRunner synthetic skills, not vehicle physics",
            hashes={
                str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [
                    root / "planning/mission_recourse.py",
                    root / "planning/mission_diffusion.py",
                    root / "scenarios/mission_suffix.py",
                    Path(__file__).resolve(),
                ]
            },
            models={k: actor.digest for k, actor in actors.items()},
        )
        (args.output / "protocol.json").write_text(json.dumps(manifest, indent=2))
        # Independence intervention preserves every training-column marginal.
        with np.load(args.models / "branches.npz", allow_pickle=False) as f:
            training, validation = f["train"].copy(), f["validation"].copy()
        rng = np.random.default_rng(8801)
        for data in (training, validation):
            for i in range(data.shape[1]):
                rng.shuffle(data[:, i])
        controls = []
        for k in (1, 2, 4):
            fitted, _ = rec.fit_shared_outcomes(truth.actions, training, components=k, seed=104)
            controls.append((rec.joint_log_likelihood(fitted, validation), fitted))
        independent = max(controls, key=lambda item: item[0])[1]
        independent.save(args.output / "independent-model.json")
        rows = []
        with (args.output / "episodes.jsonl").open("w") as stream:
            for family in ("train", "heldout"):
                for regime in ("correlated", "independent"):
                    base = model if regime == "correlated" else independent
                    generating = (
                        truth if regime == "correlated" else source.decorrelated_truth(truth)
                    )
                    for graph in range(args.graphs):
                        graph_seed = (
                            args.offset if family == "train" else args.offset + 10000
                        ) + graph
                        learned, deadline = bench.context_model(base, graph_seed, family=family)
                        world, _ = bench.context_model(generating, graph_seed, family=family)
                        for episode in range(args.worlds):
                            seed = 500000 + graph_seed * 10 + episode
                            for method in args.methods:
                                selected = (
                                    source.independent_model(learned)
                                    if method == "independent"
                                    else learned
                                )
                                if method == "exact":
                                    planner = TimedExact(selected, bench.GOALS, max_states=100000)
                                else:
                                    proposal = {
                                        "independent": "diffusion",
                                        "no_recourse": "diffusion",
                                        "no_repair": "diffusion",
                                        "no_retention": "diffusion",
                                    }.get(method, method)
                                    planner = seq.DiffusionMissionPlanner(
                                        selected,
                                        bench.GOALS,
                                        actors.get(proposal),
                                        proposal=proposal,
                                        samples=args.samples,
                                        seed=seed,
                                        recourse=method not in {"fixed", "no_recourse"},
                                        repair=method != "no_repair",
                                        retain=method != "no_retention",
                                        planning_budget_ms=args.budget_ms,
                                    )
                                result = bench.run_native(world, planner, seed, deadline)
                                result.update(
                                    method=method,
                                    cohort=f"{family}/{regime}",
                                    graph=graph_seed,
                                    deadline=deadline,
                                )
                                rows.append(result)
                                stream.write(json.dumps(result) + "\n")
                                stream.flush()
                        print(family, regime, graph + 1, "/", args.graphs, flush=True)
        report = dict(protocol=manifest, complete=True, **summarize(rows))
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        for name, result in report["summary"].items():
            print(
                name,
                result["success"],
                "/",
                result["episodes"],
                "p95ms",
                round(result["p95_ms"] or 0, 2),
                flush=True,
            )

    if __name__ == "__main__":
        main()
