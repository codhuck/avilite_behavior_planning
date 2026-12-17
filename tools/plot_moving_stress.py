"""Plot recorded CARLA stress episodes at the highest declared speed, first seed."""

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

        summary = json.loads((args.input / "summary.json").read_text())
        if not summary["complete"]:
            raise ValueError("Incomplete matrix")
        protocol = summary["protocol"]
        seed, speed, effort = protocol["seeds"][0], max(protocol["speeds"]), protocol["efforts"][0]
        fig, axes = plt.subplots(3, 2, figsize=(11, 8), constrained_layout=True)
        for ax, case in zip(axes.flat, protocol["cases"]):
            report = next(
                r
                for r in summary["reports"]
                if (r["case"], r["seed"], r["speed"], r["effort"]) == (case, seed, speed, effort)
            )
            raw = json.loads((args.input / report["file"]).read_text())
            trace = raw["trace"]
            ax.plot(
                [p["time"] for p in trace], [3.6 * p["speed"] for p in trace], color="#245785", lw=2
            )
            ax.axhline(speed * 3.6, color="0.6", lw=0.8, ls="--")
            for event in report["events"]:
                if event["event"] == "cancel":
                    ax.axvline(event["stamp"], color="#bc4935", lw=1, alpha=0.7)
            if report["contacts"]:
                ax.scatter(
                    trace[-1]["time"], trace[-1]["speed"] * 3.6, color="#bc4935", marker="x", s=70
                )
            ax.set(
                title=f"{case.replace('_', ' ')}: {report['reason'].replace('_', ' ')}",
                xlabel="Simulation time (s)",
                ylabel="Ego speed (km/h)",
                xlim=(0, 26),
                ylim=(-3, 130),
            )
            ax.grid(alpha=0.15)
        fig.suptitle(
            f"CARLA physics stress test — seed {seed}, target {speed * 3.6:.1f} km/h\nRed lines: cancellation / braking; cross: swept / sensor contact flag; all traces retained",
            fontsize=12,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output.with_suffix(".png"), dpi=160)
        fig.savefig(args.output.with_suffix(".pdf"))
        plt.close(fig)

    if __name__ == "__main__":
        main()
