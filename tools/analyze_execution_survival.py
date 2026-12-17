"""Score frozen forecasts on matched prefixes, including censored deadlines."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import sys
    from collections import defaultdict
    from pathlib import Path

    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        plugin = load_plugin()
        api = importlib.import_module(plugin.__name__ + ".planning.execution_survival")
        data = importlib.import_module(plugin.__name__ + ".scenarios.execution_survival")
        summary = json.loads((args.input / "summary.json").read_text())
        protocol = json.loads((args.input / "protocol.json").read_text())
        if not summary["complete"] or not protocol.get("survival_study"):
            raise ValueError("A complete frozen survival cohort is required")
        models = {
            k: api.ExecutionSurvivalModel.load(ROOT / f"models/execution_survival/{k}.json")
            for k in ("age_only", "progress")
        }
        if any(models[k].digest != protocol["model_sha256"][k] for k in models):
            raise ValueError("Forecast changed after data collection")
        trials = {(t["layout_seed"], t["case"]): t for t in protocol["trials"]}
        cohorts, episodes, illustrative, exclusions = defaultdict(list), [], {}, []
        first_layout = min(t["layout_seed"] for t in protocol["trials"])
        for item in summary["reports"]:
            report = json.loads((args.input / item["file"]).read_text())
            rows = data.extract_landmarks(report, trials[item["layout_seed"], item["case"]])
            if not rows:
                exclusions.append(
                    dict(
                        file=item["file"],
                        reason=report["reason"],
                        meaning="no duration label; retained in mission success",
                    )
                )
                continue
            clock = api.ExecutionClock()
            for row in rows:
                median = models["progress"].quantile(np.array([row["features"]]))[0]
                row["clock_rate"] = clock.update(row["stamp"], median)["rate"]
            cohorts[item["case"]].extend(rows)
            cohorts["all"].extend(rows)
            scores = {k: data.survival_scores(m, rows) for k, m in models.items()}
            scores["progress_clock"] = data.survival_scores(
                models["progress"], rows, rates=[r["clock_rate"] for r in rows]
            )
            episodes.append(
                dict(
                    file=item["file"],
                    layout_seed=item["layout_seed"],
                    case=item["case"],
                    method=item["method"],
                    scores=scores,
                )
            )
            if item["layout_seed"] == first_layout and item["method"] == "diffusion":
                illustrative[item["case"]] = rows
        aggregate = {}
        for case, rows in cohorts.items():
            aggregate[case] = {k: data.survival_scores(m, rows) for k, m in models.items()}
            aggregate[case]["progress_clock"] = data.survival_scores(
                models["progress"], rows, rates=[r["clock_rate"] for r in rows]
            )
        paired = {}
        for reference in ("age_only", "progress"):
            clusters = defaultdict(list)
            for episode in episodes:
                scores = episode["scores"]
                clusters[episode["layout_seed"]].append(
                    scores["progress_clock"]["trajectory_weighted_nll"]
                    - scores[reference]["trajectory_weighted_nll"]
                )
            values = np.array([np.mean(v) for v in clusters.values()])
            rng = np.random.default_rng(20261205)
            interval = (
                np.quantile(
                    values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1),
                    [0.025, 0.975],
                ).tolist()
                if len(values) >= 5
                else None
            )
            paired[reference] = dict(
                independent_layouts=len(values),
                mean_nll_difference=float(values.mean()),
                layout_bootstrap_95=interval,
            )
        result = dict(
            source=str(args.input),
            protocol_sha256=hashlib.sha256((args.input / "protocol.json").read_bytes()).hexdigest(),
            complete=True,
            resumption=summary.get("resumption"),
            model_sha256=protocol["model_sha256"],
            source_sha256=protocol["sources"],
            raw_report_sha256={
                r["file"]: hashlib.sha256((args.input / r["file"]).read_bytes()).hexdigest()
                for r in summary["reports"]
            },
            episode_outcomes=[
                {
                    k: r[k]
                    for k in (
                        "file",
                        "layout_seed",
                        "case",
                        "method",
                        "state",
                        "reason",
                        "simulated_seconds",
                        "metrics",
                    )
                }
                for r in summary["reports"]
            ],
            mission_statistics=summary["statistics"],
            mission_by_case=summary["by_case"],
            forecasts=aggregate,
            paired_clock_nll_against=paired,
            episodes=episodes,
            duration_exclusions=exclusions,
            limitations=[
                "Clock is a bounded causal heuristic, not a calibrated guarantee",
                "MAE and coverage condition on completed episodes",
                "Brier includes only known horizon labels; not an IPCW population estimate",
                "Landmarks in an episode are dependent; each episode has total weight one",
                "Five geometry clusters from one map and one vehicle, not cross-map transfer",
                "Forecast adaptation does not repair or interrupt the executing maneuver",
            ],
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_suffix(".json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(illustrative), figsize=(13, 3.8), squeeze=False)
        for ax, (case, rows) in zip(axes.flat, illustrative.items()):
            x = np.array([r["features"] for r in rows])
            stamps = [r["stamp"] for r in rows]
            actual = [r["remaining"] for r in rows]
            for name, color in (("age_only", "#777777"), ("progress", "#0072B2")):
                ax.plot(stamps, models[name].quantile(x), label=name.replace("_", " "), color=color)
            ax.plot(
                stamps,
                models["progress"].quantile(x) / np.array([r["clock_rate"] for r in rows]),
                label="progress + clock",
                color="#D55E00",
            )
            ax.plot(
                stamps,
                actual,
                "k--",
                label="observed remaining" if rows[0]["event"] else "censor lower bound",
            )
            ax.set(
                title=case.replace("_", " "),
                xlabel="Simulation time (s)",
                ylabel="Remaining time (s)",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="upper right")
        fig.suptitle(
            f"Frozen diffusion policy, first declared layout {first_layout}; no best-case selection"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        for suffix in (".png", ".pdf"):
            fig.savefig(args.output.with_suffix(suffix), dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(json.dumps(dict(forecasts=aggregate, paired=paired), indent=2))

    if __name__ == "__main__":
        main()
