"""Plot saved computation/motion evidence without rerunning or filtering episodes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    from pathlib import Path

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("evidence", type=Path)
        parser.add_argument("--output", type=Path, required=True, help="Output filename prefix")
        args = parser.parse_args()
        evidence = json.loads(args.evidence.read_text())
        series = evidence["series"]
        if not series or any(
            not all(
                data["summary"][key]
                for key in ("complete", "sources_unchanged", "models_unchanged")
            )
            for data in series.values()
        ):
            parser.error("Plotting requires complete, frozen evaluation series")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        order = [
            "early",
            "stop",
            "slow",
            "compute_only",
            "joint",
            "classifier",
            "diffusion_8",
            "diffusion",
            "diffusion_48",
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)

        def methods(stats):
            return [name for name in order if name in stats] + sorted(set(stats) - set(order))

        def label(method):
            return "diffusion (24)" if method == "diffusion" else method

        def save(fig, suffix=""):
            base = args.output.with_name(args.output.name + suffix)
            for extension in (".png", ".pdf"):
                path = base.with_suffix(extension)
                fig.savefig(path, dpi=180)
                print(path)
            plt.close(fig)

        fig, axes = plt.subplots(
            1, len(series), figsize=(6.5 * len(series), 5), squeeze=False, constrained_layout=True
        )
        for ax, (backend, data) in zip(axes[0], series.items()):
            summary = data["summary"]
            names = methods(summary["statistics"]["methods"])
            cases = list(summary["by_case"])
            matrix = np.full((len(names), len(cases)), np.nan)
            for i, method in enumerate(names):
                for j, case in enumerate(cases):
                    stat = summary["by_case"][case]["methods"].get(method)
                    if stat:
                        matrix[i, j] = stat["success_rate"]
                        ax.text(
                            j,
                            i,
                            f"{stat['success_count']}/{stat['episodes']}",
                            ha="center",
                            va="center",
                            color="black",
                            fontsize=10,
                        )
            ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", alpha=0.55, aspect="auto")
            ax.set_xticks(range(len(cases)), [c.replace("_", "\n") for c in cases], fontsize=9)
            ax.set_yticks(range(len(names)), [label(m) for m in names])
            ax.set_title(f"{backend.upper()}: completed within deadline", fontsize=11)
        fig.suptitle(
            "Frozen parking-task selectors — paired layouts, all outcomes retained", fontsize=12
        )
        save(fig)

        fig, axes = plt.subplots(
            1, len(series), figsize=(6.5 * len(series), 4), squeeze=False, constrained_layout=True
        )
        for ax, (backend, data) in zip(axes[0], series.items()):
            stats = data["summary"]["statistics"]["methods"]
            names = methods(stats)
            latency = np.asarray([stats[m]["selection_ms_p50_p95_max"][:2] for m in names])
            xs = np.arange(len(names))
            ax.vlines(xs, latency[:, 0], latency[:, 1], color="#3178a6", linewidth=2)
            ax.scatter(xs, latency[:, 0], color="#3178a6", label="median", s=32)
            ax.scatter(
                xs, latency[:, 1], color="#3178a6", marker="_", label="95th percentile", s=80
            )
            ax.set_yscale("log")
            ax.set_xticks(xs, [label(m) for m in names], rotation=35, ha="right", fontsize=9)
            ax.set_ylabel("Selection time (ms; logarithmic scale)")
            ax.set_title(backend.upper())
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle("Measured action-selection latency; CPU inference", fontsize=12)
        save(fig, "-latency")

    if __name__ == "__main__":
        main()
