"""Plot recorded task-level comparisons; never synthesize missing outcomes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("report", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        report = json.loads(args.report.read_text())
        summary = report["primary"]["summary"]
        methods = ["fixed", "independent", "no_recourse", "random", "ar", "diffusion", "exact"]
        labels = [
            "Fixed order",
            "Independent",
            "No recourse",
            "Random + recourse",
            "AR + recourse",
            "Diffusion + recourse",
            "Exact reference*",
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
        cohorts = [
            "train/correlated",
            "heldout/correlated",
            "train/independent",
            "heldout/independent",
        ]
        titles = [
            "New instances / shared failures",
            "New prerequisites / shared failures",
            "New instances / independent failures",
            "New prerequisites / independent failures",
        ]
        for ax, cohort, title in zip(axes.flat, cohorts, titles):
            values = [summary[cohort + "/" + method] for method in methods]
            means = np.asarray([v["rate"] for v in values])
            cis = np.asarray([v["graph_bootstrap_ci95"] for v in values])
            ax.barh(
                range(len(methods)), means * 100, color=["#b1b7be"] * 5 + ["#2670a9", "#6d8e67"]
            )
            ax.errorbar(
                means * 100,
                range(len(methods)),
                xerr=np.maximum(0, np.stack([means - cis[:, 0], cis[:, 1] - means])) * 100,
                fmt="none",
                ecolor="#333333",
                capsize=2,
                linewidth=0.8,
            )
            ax.set_yticks(range(len(methods)), labels)
            ax.set_title(title, fontsize=11)
            ax.set_xlim(0, 100)
            ax.grid(axis="x", alpha=0.2)
        axes[0, 0].invert_yaxis()
        for ax in axes[1]:
            ax.set_xlabel("Complete missions (%)")
        fig.text(
            0.5,
            0.01,
            "96 worlds per panel; intervals resample 24 task graphs. *State cap, not a matched latency cap.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(str(args.output) + "." + ext, dpi=180)
        plt.close(fig)

    if __name__ == "__main__":
        main()
