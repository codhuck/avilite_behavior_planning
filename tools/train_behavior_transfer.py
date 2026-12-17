"""Fit paired request scorers on disjoint layouts and report held-out outcomes."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    from collections import defaultdict
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, digest, np, plugin, save, serialized

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_transfer")
    ranker = importlib.import_module(plugin.__name__ + ".planning.transfer_ranker")

    def read(path):
        return json.loads(path.read_text())

    def load_pairs(root):
        manifest = read(root / "manifest.json")
        if manifest["splits"] != {k: list(v) for k, v in scenes.SPLITS.items()}:
            raise ValueError("Unexpected map split")
        for key, value in manifest["source_hashes"].items():
            if hashlib.sha256((ROOT / key).read_bytes()).hexdigest() != value:
                raise ValueError(f"Simulation source changed: {key}")
        pairs = defaultdict(list)
        partition = {}
        hashes = set()
        for split, towns in scenes.SPLITS.items():
            for town in towns:
                meta = manifest["maps"][town]
                if (
                    meta["source"] in hashes
                    or hashlib.sha256((root / (town + ".json")).read_bytes()).hexdigest()
                    != meta["lane"]
                ):
                    raise ValueError("Duplicated map or modified lane")
                hashes.add(meta["source"])
        for spec in scenes.matrix():
            split = next(k for k, towns in scenes.SPLITS.items() if spec.town in towns)
            if partition.setdefault(spec.seed, split) != split:
                raise ValueError("Leaked traffic seed")
            directory = root / spec.name
            row = read(directory / "result.json")
            if (
                row["case"] != asdict(spec)
                or row["case"] != manifest["cases"][spec.name]
                or not row["valid"]
                or not all(row["checks"].values())
                or len(row["outcomes"]) != 2
            ):
                raise ValueError(f"Invalid replay: {spec.name}")
            checkpoint = digest(read(directory / "checkpoint.json"))
            for action, outcome in zip(scenes.INTENTS, row["outcomes"]):
                raw = read(directory / f"{action}-0.json")
                if (
                    not raw["valid"]
                    or outcome["intent"] != action
                    or outcome["checkpoint_hash"] != checkpoint
                    or raw != read(directory / f"{action}-1.json")
                    or any(raw[k] != v for k, v in outcome.items())
                    or outcome["features"] != row["outcomes"][0]["features"]
                ):
                    raise ValueError(f"Invalid paired data: {spec.name}")
            pairs[split].append(row)
        return pairs

    def metrics(records):
        return dict(
            count=len(records),
            on_time=sum(x["on_time"] for x in records),
            collisions=sum(x["collision"] for x in records),
            outside=sum(x["outside"] for x in records),
            timeouts=sum(x["timeout"] for x in records),
            never_started=sum(x["start_delay"] is None for x in records),
            waiting=np.mean([x["waiting"] for x in records]),
            utility=np.mean([ranker.utility(x) for x in records]),
        )

    def evaluate(rows, model):
        choices = []
        predictions = []
        errors = []
        for row in rows:
            obs = row["outcomes"][0]["features"]
            if isinstance(model, str):
                if model == "upper":
                    action = max(row["outcomes"], key=ranker.utility)["intent"]
                elif model == "ready_rule":
                    action = "prepare" if obs["ready"] else "wait"
                else:
                    action = model
                scores = {}
            else:
                scores = ranker.predict(model, obs)
                action = ranker.choose(scores)
                for r in row["outcomes"]:
                    errors.append((scores[r["intent"]]["success"] - int(r["on_time"])) ** 2)
            selected = next(r for r in row["outcomes"] if r["intent"] == action)
            choices.append(selected)
            predictions.append(
                dict(
                    seed=row["case"]["seed"],
                    fault=row["case"]["fault"],
                    busy=row["case"]["busy"],
                    family=row["case"]["family"],
                    town=row["case"]["town"],
                    action=action,
                    scores=scores,
                    utility=ranker.utility(selected),
                    success=selected["on_time"],
                )
            )
        summary = metrics(choices)
        if errors:
            summary["brier"] = np.mean(errors)
        return summary, predictions

    def train(pairs):
        train_rows, valid, held = [pairs[k] for k in ("train", "validation", "test")]
        models = {}
        for mode in ("scene", "direct", "transition"):
            candidates = []
            for l2 in (0.5, 5.0, 50.0):
                model = ranker.fit(train_rows, mode, l2)
                score = evaluate(valid, model)[0]
                candidates.append((score["utility"], -score["brier"], l2, model))
            models[mode] = max(candidates)[3]
        evaluation = {}
        decisions = {}
        for key, model in {
            **{k: k for k in ("wait", "prepare", "ready_rule", "upper")},
            **models,
        }.items():
            evaluation[key], decisions[key] = evaluate(held, model)
            evaluation[key]["by_family"] = {
                family: evaluate([r for r in held if r["case"]["family"] == family], model)[0]
                for family in ("bay", "exit")
            }
        # Resample by traffic seed. All matched perturbations and statuses stay together.
        cluster = defaultdict(list)
        for a, b in zip(decisions["transition"], decisions["direct"]):
            cluster[a["seed"]].append(a["utility"] - b["utility"])
        diff = np.array([np.mean(g) for g in cluster.values()])
        boot = np.random.default_rng(82).choice(diff, size=(5000, len(diff))).mean(axis=1)
        diagnostic = {}
        for family in ("bay", "exit"):
            # Different map AND different family. No new hyperparameter selection.
            subset = [r for r in train_rows if r["case"]["family"] != family]
            test = [r for r in held if r["case"]["family"] == family]
            diagnostic[family] = evaluate(test, ranker.fit(subset, "transition", 5.0))[0]
        return (
            models,
            decisions,
            dict(
                counts={k: len(v) for k, v in pairs.items()},
                test=evaluation,
                transition_minus_direct=dict(
                    groups=len(diff),
                    mean=diff.mean(),
                    interval=np.quantile(boot, [0.025, 0.975]).tolist(),
                ),
                unseen_family=diagnostic,
            ),
        )

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--matrix", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        pairs = load_pairs(args.matrix)
        models, decisions, report = train(pairs)
        report["data_digest"] = hashlib.sha256(serialized(pairs).encode()).hexdigest()
        report["penalties"] = {k: v["penalty"] for k, v in models.items()}
        args.output.mkdir(parents=True)
        save(args.output / "models.json", models)
        save(args.output / "decisions.json", decisions)
        save(args.output / "report.json", report)
        print(report["counts"])
        for key, values in report["test"].items():
            print(key, {k: v for k, v in values.items() if k != "by_family"})

    if __name__ == "__main__":
        main()
