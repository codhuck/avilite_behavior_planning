"""Compare a provisional crossing hold against the same frozen online request."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import plugin, run_case, save
    from collect_motion_choices import read, sha
    from collect_switch_challenges import challenges
    from train_motion_choices import choice

    reserve = importlib.import_module(plugin.__name__ + ".planning.crossing_reserve")

    class Supervised(challenges.WalkerFixture):
        def intervene(self, intent):
            policy = choice.TransitionTree(self.model)
            request = policy.request(self.features())
            super().intervene(request)
            self.request = request
            self.task.policy = (
                reserve.CrossingReserve(policy, self.ex.pm) if intent == "reserve" else policy
            )

        def finish(self):
            r = super().finish()
            return dict(
                **r, request=self.request, hold=getattr(self.task.policy, "first_hold", None)
            )

    def additional():
        for i, town in enumerate(challenges.LENGTHS):
            for j, (x, y, v, target, change) in enumerate(
                (
                    (8.3, 8.7, 0.45, 3.45, 2.15),
                    (9.6, 9.4, 0.65, 3.6, 2.6),
                    (10.4, 10.1, 0.55, 3.1, 3.0),
                )
            ):
                for speed in (v, target):
                    yield challenges.WalkerScript(
                        town, 94300 + i * 10 + j, x, y, v, 1.2, speed, change, 2.8
                    )

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        for key in ("matrix", "model", "output"):
            ap.add_argument("--" + key, required=True, type=Path)
        args = ap.parse_args()
        root = args.output
        root.mkdir(parents=True)
        logging.disable(logging.WARNING)
        Supervised.model = read(args.model)["paired"]
        specs = [*challenges.walkers(), *additional()]
        save(
            root / "manifest.json",
            dict(
                conditions=[asdict(s) for s in specs],
                model=sha(args.model),
                source=sha(Path(reserve.__file__)),
                runner=sha(Path(__file__)),
            ),
        )
        maps = read(args.matrix / "manifest.json")["maps"]
        rows = []
        for spec in specs:
            out = root / spec.name
            out.mkdir()
            path = args.matrix / (spec.town + ".json")
            if sha(path) != maps[spec.town]["geometry"]:
                raise ValueError("Road changed")
            lane = read(path)
            r = run_case(spec, out, lambda s: Supervised(s, lane), intents=("frozen", "reserve"))
            a, b = r["outcomes"]
            if not r["valid"] or a["request"] != b["request"]:
                raise ValueError("Trial mismatch")
            r["additional"] = spec.seed >= 94300
            if not r["additional"]:
                original = read(args.matrix / spec.name / (a["request"] + "-0.json"))
                if any(
                    a[k] != original[k]
                    for k in ("features", "elapsed", "collision", "outside", "on_time")
                ):
                    raise ValueError("Original outcome changed")
            rows.append(r)
            save(root / "summary.json", rows)
            print(spec.name, r["winner"], a["collision"], b["collision"], b["hold"], flush=True)

    if __name__ == "__main__":
        main()
