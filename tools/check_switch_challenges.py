"""Audit frozen selectors against held-out forks, grouped by traffic and service times."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    from collections import Counter, defaultdict
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import digest, save, winner
    from collect_motion_choices import read, sha
    from collect_switch_challenges import challenges, design
    from train_motion_choices import choice, evaluate

    def audited(root):
        meta = read(root / "manifest.json")
        rows = {"motion": [], "crosswalk": []}
        for town, m in meta["maps"].items():
            if sha(root / f"{town}.json") != m["geometry"]:
                raise ValueError("Road geometry changed")
        for name, s in design().items():
            p = root / name
            r = read(p / "result.json")
            if (
                not r["valid"]
                or r["case"] != asdict(s)
                or meta["cases"][name] != asdict(s)
                or r["name"] != name
            ):
                raise ValueError(f"Unexpected case {name}")
            token = digest(read(p / "checkpoint.json"))
            crossing = isinstance(s, challenges.WalkerScript)
            expected = ("early", "reactive") if crossing else ("wait", "prepare")
            repeats = 2 if s.seed in (93100, 93200) and not s.ack else 1
            if r["repeats"] != repeats or r["domain"] != ("crosswalk" if crossing else "motion"):
                raise ValueError("Changed experimental design")
            for action, out in zip(expected, r["outcomes"], strict=True):
                raw = read(p / f"{action}-0.json")
                if (
                    not raw["valid"]
                    or raw["intent"] != action
                    or token != raw["checkpoint_hash"]
                    or {k: v for k, v in raw.items() if k not in ("history", "telemetry")} != out
                    or any(read(p / f"{action}-{j}.json") != raw for j in range(1, repeats))
                ):
                    raise ValueError(f"Inconsistent continuation {name}")
            a, b = r["outcomes"]
            if (
                a["features"] != b["features"]
                or a["rng_hash"] != b["rng_hash"]
                or winner([a, b]) != r["winner"]
            ):
                raise ValueError("Unmatched outcomes")
            rows[r["domain"]].append(r)
        return rows

    def pairs(rows, decisions, key):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            spec = r["case"].copy()
            spec.pop("name", None)
            spec.pop(key)
            groups[digest(spec)].append(i)
        results = []
        for indices in groups.values():
            left, right = sorted(indices, key=lambda i: rows[i]["case"][key])
            a, b = rows[left], rows[right]
            features = [r["outcomes"][0]["features"].copy() for r in (a, b)]
            for f in features:
                if key == "ack":
                    f.pop("ack")
                if key == "preparation_delay":
                    f.pop("ready")
                    f.pop("queue")
            if features[0] != features[1] or a["case"][key] == b["case"][key]:
                raise ValueError(f"Changed prefix for {key}")
            wins = [a["winner"], b["winner"]]
            strict = set(wins) == {o["intent"] for o in a["outcomes"]}
            on_time = [[o["intent"] for o in r["outcomes"] if o["on_time"]] for r in (a, b)]
            results.append(
                dict(
                    on_time=on_time,
                    deadline_flip=all(len(w) == 1 for w in on_time) and on_time[0] != on_time[1],
                    names=[a["name"], b["name"]],
                    winners=wins,
                    strict_flip=strict,
                    choices={k: [v[left], v[right]] for k, v in decisions.items()},
                )
            )
        return results

    def score(rows, model_path):
        models = read(model_path)
        domain = rows[0]["domain"]
        if any(m["domain"] != domain for m in models.values()):
            raise ValueError("Unexpected model")
        fixed = (
            ["early", "reactive"] if domain == "crosswalk" else ["wait", "prepare", "ready_rule"]
        )
        decisions = {}
        results = {}
        for name, m in {**models, **{k: k for k in fixed}}.items():
            metrics, actions = evaluate(rows, m)
            if isinstance(m, dict) and actions != [
                choice.TransitionTree(m).request(r["outcomes"][0]["features"]) for r in rows
            ]:
                raise ValueError("Online and offline requests differ")
            decisions[name] = actions
            results[name] = dict(**metrics, requests=Counter(actions))
        keys = ("ack", "target") if domain == "crosswalk" else ("ack", "preparation_delay")
        contrasts = {k: pairs(rows, decisions, k) for k in keys}
        return dict(
            model_sha256=sha(model_path),
            results=results,
            contrasts=contrasts,
            cases=[r["name"] for r in rows],
            decisions=decisions,
            drives=sum(r["repeats"] * 2 for r in rows),
        )

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--matrix", type=Path, required=True)
        ap.add_argument("--previous", type=Path, required=True)
        ap.add_argument("--output", type=Path, required=True)
        args = ap.parse_args()
        data = audited(args.matrix)
        report = {}
        for key, folder in [("motion", "motion-final"), ("crosswalk", "yield-visible")]:
            result = score(data[key], args.previous / folder / "models.json")
            report[key] = result
            for name, m in result["results"].items():
                print(name, m["on_time"], m["collisions"], m["timeouts"], m["requests"])
            for contrast, groups in result["contrasts"].items():
                print(contrast, len(groups), sum(p["strict_flip"] for p in groups))
        save(args.output, report)

    if __name__ == "__main__":
        main()
