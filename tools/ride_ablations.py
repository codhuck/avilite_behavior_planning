"""Counterpart trials without cached route preparation or reuse of driven geometry."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import csv
    import gzip
    import json
    import time
    from pathlib import Path

    from check_passenger import sim

    def study(study_root, output):
        jobs = json.loads((study_root / "protocol.json").read_text())["jobs"]
        output.mkdir(exist_ok=False)
        with (output / "outcomes.csv").open("x") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "case",
                    "disabled",
                    "baseline",
                    "state",
                    "contacts",
                    "outside",
                    "simulation_s",
                    "wall_s",
                ]
            )
            for key, params in jobs:
                if params.get("mode") == "preserve" and params["delay"] is not None:
                    switch = "background"
                elif "blocked_return" in params and not params["blocked_return"]:
                    switch = "reuse"
                else:
                    continue
                with gzip.open(study_root / (key + ".json.gz")) as source:
                    previous = json.load(source)
                kwargs = {**params, switch: False}
                t = time.monotonic()
                run = sim.run(**kwargs)
                elapsed = time.monotonic() - t
                with gzip.open(output / (key + ".json.gz"), "xt") as out:
                    json.dump(dict(options=kwargs, result=run), out, ensure_ascii=False)
                writer.writerow(
                    [
                        key,
                        switch,
                        previous["state"],
                        run["state"],
                        run["contacts"],
                        run["outside"],
                        run["trace"][-1][0],
                        elapsed,
                    ]
                )
                f.flush()

    if __name__ == "__main__":
        a = argparse.ArgumentParser()
        a.add_argument("source", type=Path)
        a.add_argument("output", type=Path)
        opt = a.parse_args()
        study(opt.source, opt.output)
