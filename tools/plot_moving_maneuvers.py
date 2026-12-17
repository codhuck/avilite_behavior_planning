"""Render the first declared moving-contract cases without selecting best runs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    from pathlib import Path

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Rectangle

        summary = json.loads((args.input / "summary.json").read_text())
        if not summary["complete"]:
            raise ValueError("Refuse an incomplete series")
        cases = summary["protocol"]["cases"]
        seed = summary["protocol"]["seeds"][0]
        speed = (
            summary["protocol"]["speeds"][1]
            if len(summary["protocol"]["speeds"]) > 1
            else summary["protocol"]["speeds"][0]
        )
        effort = summary["protocol"]["efforts"][0]
        fig, axes = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)
        for ax, case in zip(axes.flat, cases):
            report = next(
                r
                for r in summary["reports"]
                if r["case"] == case
                and r["seed"] == seed
                and r["speed"] == speed
                and r["effort"] == effort
            )
            trace = json.loads((args.input / report["file"]).read_text())["trace"]
            x, y = np.array([[p["x"], p["y"]] for p in trace]).T
            ax.axhline(-2, color="0.5", lw=1)
            ax.axhline(8, color="0.5", lw=1)
            ax.axhline(1.75, color="0.7", ls="--", lw=0.8)
            ax.plot(x, y, color="#215c91", lw=2, label="Executed path")
            checks = [e for e in report["events"] if e["event"] in {"handover", "cancel"}]
            for event in checks:
                index = min(range(len(trace)), key=lambda i: abs(trace[i]["time"] - event["stamp"]))
                point = trace[index]
                marker, color = (
                    ("o", "#298348") if event["event"] == "handover" else ("x", "#b63a29")
                )
                ax.scatter(point["x"], point["y"], marker=marker, color=color, s=45, zorder=5)
                if event["event"] == "cancel":
                    for actor in point["actors"]:
                        x0, y0, x1, y1 = actor["bounds"]
                        ax.add_patch(
                            Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="0.75", edgecolor="0.3")
                        )
            ax.set(
                xlim=(-4, 113),
                ylim=(-3, 9),
                xlabel="Longitudinal position (m)",
                ylabel="Lateral position (m)",
                title=f"{case.replace('_', ' ').capitalize()}: {report['reason'].replace('_', ' ')}",
            )
            ax.grid(alpha=0.15)
        fig.suptitle(
            f"AVLite moving handover — seed {seed}, {speed:g} m/s, {effort} search\n"
            "Green: moving acceptance; red: braking trigger; gray: actors at braking trigger",
            fontsize=12,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output.with_suffix(".png"), dpi=160)
        fig.savefig(args.output.with_suffix(".pdf"))
        plt.close(fig)

    if __name__ == "__main__":
        main()
