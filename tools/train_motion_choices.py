"""Fit predictors on matched action outcomes without fitting on test maps."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    from collections import defaultdict
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import digest, plugin, save, winner
    from collect_motion_choices import read, scenes, sha
    from train_behavior_transfer import metrics

    choice = importlib.import_module(plugin.__name__ + ".planning.transition_choice")
    bays = importlib.import_module(plugin.__name__ + ".scenarios.behavior_transfer")

    def load(root, domain):
        cfg = scenes if domain == "motion" else bays
        split = cfg.SPLIT if domain == "motion" else cfg.SPLITS
        meta = read(root / "manifest.json")
        rows = defaultdict(list)
        seeds = {}
        maps = set()
        for towns in split.values():
            for town in towns:
                key = "geometry" if domain == "motion" else "lane"
                lane_hash = meta["maps"][town][key]
                if lane_hash in maps or sha(root / (town + ".json")) != lane_hash:
                    raise ValueError("Duplicate or changed layout")
                maps.add(lane_hash)
        for s in cfg.cases() if domain == "motion" else cfg.matrix():
            part = next(k for k, v in split.items() if s.town in v)
            p = root / s.name
            r = read(p / "result.json")
            if (
                seeds.setdefault(s.seed, part) != part
                or not r["valid"]
                or r["case"] != asdict(s)
                or r["case"] != meta["cases"][s.name]
            ):
                raise ValueError(f"Invalid case {s.name}")
            checkpoint = digest(read(p / "checkpoint.json"))
            for action, o in zip(scenes.INTENTS, r["outcomes"], strict=True):
                raw = read(p / (action + "-0.json"))
                if (
                    not raw["valid"]
                    or raw["intent"] != action
                    or raw["checkpoint_hash"] != checkpoint
                    or any(raw[k] != v for k, v in o.items())
                    or any(
                        read(p / f"{action}-{i}.json") != raw for i in range(1, r.get("repeats", 2))
                    )
                ):
                    raise ValueError(f"Inconsistent outcome {s.name}")
            a, b = r["outcomes"]
            if a["features"] != b["features"] or a["rng_hash"] != b["rng_hash"]:
                raise ValueError("Unmatched continuations")
            rows[part].append(r)
        return rows

    def evaluate(rows, model):
        chosen = []
        actions = []
        for row in rows:
            obs = row["outcomes"][0]["features"]
            if isinstance(model, str):
                if model == "ready_rule":
                    second = bool(obs["ready"])
                else:
                    actions_in_row = [o["intent"] for o in row["outcomes"]]
                    second = actions_in_row.index(model)
            else:
                second = choice.margin(model, obs) > 0
            result = row["outcomes"][int(second)]
            chosen.append(result)
            actions.append(result["intent"])
        summary = metrics(chosen)
        summary.update(
            bypassed=sum(o.get("bypassed", False) for o in chosen),
            yielded=sum(o.get("yielded", False) for o in chosen),
        )
        return summary, actions

    def train(data, domain):
        models = {}
        for mode in ("scene", "direct", "paired"):
            models[mode] = max(
                (choice.fit(data["train"], domain, mode, p) for p in (0.5, 5.0, 50.0)),
                key=lambda m: (evaluate(data["validation"], m)[0]["utility"], m["penalty"]),
            )
        # Choose the log-odds band for reverting to the readiness rule on validation only.
        models["hybrid"] = max(
            (dict(models["paired"], band=b) for b in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)),
            key=lambda m: (evaluate(data["validation"], m)[0]["utility"], -m["band"]),
        )
        report = dict(
            counts={k: len(v) for k, v in data.items()}, digest=digest(data), test={}, decisions={}
        )
        for key, model in {**models, **{s: s for s in ("wait", "prepare", "ready_rule")}}.items():
            summary, actions = evaluate(data["test"], model)
            report["test"][key] = summary
            report["decisions"][key] = actions
        report["pairs"] = compare_pairs(data, report, "ack")
        if domain == "motion":
            report["ack_pairs"] = compare_pairs(data, report, "preparation_delay")
        return models, report

    def compare_pairs(data, report, fixed):
        paired = defaultdict(list)
        for i, r in enumerate(data["test"]):
            c = r["case"]
            paired[c["seed"], c.get("fault"), c.get(fixed)].append(i)
        flips = []
        for group, indices in paired.items():
            a, b = indices
            wins = [winner(data["test"][i]["outcomes"]) for i in indices]
            flips.append(
                dict(
                    group=group,
                    winners=wins,
                    strict_flip=set(wins) == set(scenes.INTENTS),
                    decisions={key: [v[a], v[b]] for key, v in report["decisions"].items()},
                )
            )
        return flips

    def guarded_test(test, path, models):
        exits = {digest(row["case"]): row for row in read(path)}
        adjusted = []
        for row in test:
            other = exits[digest(row["case"])] if row["case"]["family"] == "exit" else row
            if not other["valid"] or any(
                a["intent"] != b["intent"] or a["features"] != b["features"]
                for a, b in zip(row["outcomes"], other["outcomes"], strict=True)
            ):
                raise ValueError("Cannot compare unmatched guarded runs")
            adjusted.append(other)
        return {
            name: evaluate(adjusted, model)[0]
            for name, model in {
                **models,
                **{k: k for k in ("wait", "prepare", "ready_rule")},
            }.items()
        }

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--domain", choices=("motion", "bay_exit"), required=True)
        parser.add_argument("--matrix", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--guarded", type=Path, help="Paired departure guard summary for bay_exit"
        )
        args = parser.parse_args()
        if args.guarded and args.domain != "bay_exit":
            parser.error("--guarded requires bay_exit")
        data = load(args.matrix, args.domain)
        models, report = train(data, args.domain)
        if args.guarded:
            report["guarded"] = guarded_test(data["test"], args.guarded, models)
            report["guarded_sha256"] = sha(args.guarded)
        args.output.mkdir(parents=True)
        save(args.output / "models.json", models)
        save(args.output / "report.json", report)
        for k, s in report["test"].items():
            print(k, s["on_time"], s["collisions"], s["timeouts"], s["utility"])
        print([g for g in report["pairs"] if g["strict_flip"]])

    if __name__ == "__main__":
        main()
