"""Plot saved physical mission reports; never substitutes rendered paths for runs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import json
    import sys
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ROOT = Path(__file__).resolve().parents[1]
    if (ROOT.parent / "avlite/__init__.py").is_file():
        sys.path.insert(0, str(ROOT.parent))
    from _bootstrap import load_plugin

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("report", type=Path, help="Directory containing both study arms")
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        methods = ("fixed", "independent", "topology", "joint_raw", "joint")
        labels = (
            "Fixed order",
            "Independent",
            "Topology-aware",
            "Joint (raw)",
            "Joint (regularized)",
        )
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, regime in zip(axes, ("correlated", "independent")):
            report = json.loads((args.report / regime / "report.json").read_text())
            budgets = sorted(report["by_budget"], key=float)
            summaries = [report["by_budget"][b]["summary"] for b in budgets]
            data = np.array([[s[m]["completion_rate"] for s in summaries] for m in methods])
            ax.imshow(data, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_xticks(range(len(budgets)), [f"{float(b):g} s" for b in budgets])
            ax.set_yticks(range(len(methods)), labels)
            ax.set_title(f"{regime.capitalize()} failures")
            ax.set_xlabel("Whole-mission time budget")
            for i, method in enumerate(methods):
                for j, summary in enumerate(summaries):
                    row = summary[method]
                    ax.text(
                        j,
                        i,
                        f"{row['completed']}/{row['runs']}",
                        ha="center",
                        va="center",
                        color="white" if data[i, j] > 0.65 else "black",
                    )
        fig.suptitle("Physical drop-off + parking completed before the deadline")
        for suffix in ("png", "pdf"):
            fig.savefig(args.output / f"completion.{suffix}", dpi=160)
        plt.close(fig)

        credit = json.loads((args.report / "extensions/credit/report.json").read_text())
        case = next(c for c in credit["evaluation"] if c["park"] == "N")
        plugin = load_plugin()
        experiment = importlib.import_module(plugin.__name__ + ".scenarios.mission_experiment")
        layout = next(m for m in experiment.TEST_LAYOUTS if m.name == case["map"])
        rescue = next(
            r["result"] for r in case["alternatives"] if r["index"] == 0 and r["alternative"] == "B"
        )
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        for target in ("B", "C", "N", "F"):
            points = np.array([layout.local(p) for p in layout.region(target).exterior.coords])
            ax.fill(
                points[:, 0] * layout.stretch,
                points[:, 1] * layout.lateral,
                color="#bac4ce",
                alpha=0.6,
            )
            x, y = layout.sites[target]
            ax.text(x * layout.stretch, y * layout.lateral + 2.5, target, ha="center")
        for result, label, color in (
            (rescue, "Choose B: drop-off and parking complete", "#147d64"),
            (case["original"], "Choose C: drop-off succeeds, N becomes unreachable", "#bb4937"),
        ):
            points = np.array([layout.local((r["x"], r["y"])) for r in result["telemetry"]])
            ax.plot(
                points[:, 0] * layout.stretch,
                points[:, 1] * layout.lateral,
                label=label,
                color=color,
                linewidth=2,
            )
            ax.scatter(
                points[-1, 0] * layout.stretch,
                points[-1, 1] * layout.lateral,
                color=color,
                s=35,
                zorder=3,
            )
        ax.axvline(
            layout.approaches["N"][0] * layout.stretch, color="#707070", linestyle="--", linewidth=1
        )
        ax.set_title("Earlier-decision replay on a held-out layout (recorded vehicle poses)")
        ax.set_xlabel("Surveyed longitudinal coordinate (m); one-way travel →")
        ax.set_ylabel("Lateral coordinate (m)")
        ax.set_ylim(-12, 16)
        ax.grid(alpha=0.15)
        ax.legend(loc="upper left", fontsize=8)
        for suffix in ("png", "pdf"):
            fig.savefig(args.output / f"early-decision.{suffix}", dpi=160)
        plt.close(fig)
        print(args.output)

    if __name__ == "__main__":
        main()
