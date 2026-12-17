"""Plot Town10 lane geometry and recorded urban BasicSim runs."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import json
    import sys
    from pathlib import Path

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from avlite.c10_perception.c11_perception_model import HDMap
        from matplotlib.patches import Polygon as Patch

        summary = json.loads((args.input / "summary.json").read_text())
        if not summary["complete"] or summary["prepare_only"]:
            raise ValueError("A completed execution matrix is required")
        cases = list(dict.fromkeys(r["case"] for r in summary["reports"]))
        seed = min(r["seed"] for r in summary["reports"])
        speed = max(r["speed"] for r in summary["reports"])
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
        map_cache = {}
        for ax, case in zip(axes.flat, cases):
            report = next(
                r
                for r in summary["reports"]
                if r["case"] == case and r["seed"] == seed and r["speed"] == speed
            )
            folder = args.input / report["name"]
            spec = json.loads((folder / "scenario.json").read_text())
            layout = json.loads((folder / "layout.json").read_text())
            trace = [
                json.loads(line) for line in (folder / "run/trace.jsonl").read_text().splitlines()
            ]
            if spec["map"] not in map_cache:
                map_cache[spec["map"]] = HDMap.from_path(spec["map"])
            for lane in map_cache[spec["map"]].lanes:
                if lane.type == "driving":
                    xy = lane.center_line.T
                    ax.plot(xy[:, 0], xy[:, 1], color="0.82", lw=0.8, zorder=0)
            for crossing in layout["crossings"]:
                ax.add_patch(Patch(crossing["polygon"], color="#e2be69", alpha=0.5))
            from avlite.c20_planning.c21_planning_model import GlobalPlan

            route = np.asarray(GlobalPlan.from_file(spec["route"]).path)
            ax.plot(*route.T, color="#318ab3", lw=2, label="Reference route")
            xy = np.array([(row["ego"]["x"], row["ego"]["y"]) for row in trace])
            ax.plot(*xy.T, color="#a23438", lw=1.3, label="Recorded ego")
            ax.scatter(*xy[-1], color="#a23438", marker="x", s=45)
            # Show the actual scene at 25 simulation seconds, not invented actor positions.
            frame = min(trace, key=lambda row: abs(row["time"] - 25))
            for actor in frame["actors"]:
                ax.scatter(
                    actor["x"],
                    actor["y"],
                    s=20 if actor["kind"] == "vehicle" else 12,
                    marker="s" if actor["kind"] == "vehicle" else "o",
                    color="#483a75",
                )
            for actor in spec["actors"]:
                if actor["kind"] == "pedestrian":
                    path = np.asarray(
                        next(p["path"] for p in layout["actors"] if p["id"] == actor["id"])
                    )
                    ax.plot(*path.T, color="#41804b", lw=0.8)
            ax.set_xlim(route[:, 0].min() - 20, route[:, 0].max() + 20)
            ax.set_ylim(route[:, 1].min() - 20, route[:, 1].max() + 20)
            m = report["result"]["metrics"]
            ax.set_title(
                f"{case.replace('_', ' ')}\nProgress {m['progress_m']:.0f} m; contacts {m['collisions']}; complete {m['completed']}",
                fontsize=11,
            )
            ax.set(xlabel="Map x (m)", ylabel="Map y (m)", aspect="equal")
        axes.flat[0].legend(loc="upper right", fontsize=8)
        fig.suptitle(
            f"Town10HD urban scenarios — AVLite BasicSim, target {speed * 3.6:g} km/h\n"
            "Scripted traffic; actors shown at t = 25 s. CARLA physics and camera perception not tested.",
            fontsize=13,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output.with_suffix(".png"), dpi=160)
        fig.savefig(args.output.with_suffix(".pdf"))
        plt.close(fig)

    if __name__ == "__main__":
        main()
