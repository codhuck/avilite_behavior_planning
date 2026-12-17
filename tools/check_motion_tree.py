"""Run frozen choices in the synchronous AVLite tree, with optional CARLA dynamics."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import importlib
    import logging
    import random
    import traceback
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, np, plugin, save, source_files
    from check_guarded_transfer import guarded
    from collect_motion_choices import read, scenes, sha
    from train_motion_choices import bays, choice

    backend = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices_carla")

    walkers = importlib.import_module(plugin.__name__ + ".scenarios.motion_yield")

    def run(spec, lane, model, port=None, trajectory=None, *, adaptive=False):
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        session = backend.ChoiceCarlaSession(port) if port else None
        result = dict(case=asdict(spec), valid=False)
        f = None
        try:
            if session:
                session.start()
            fixture = {
                "motion": scenes.MotionFixture,
                "crosswalk": walkers.CrossingFixture,
                "bay_exit": guarded.GuardedTransferFixture,
            }[model["domain"]]
            f = fixture(spec, lane)
            if adaptive:
                if model["domain"] != "bay_exit":
                    raise ValueError("Adaptive cadence is for track replay only")
                f.adaptive_replan = True
            if session:
                f.ex.world = session.create_world(f.ex)
            f.prepare_checkpoint()
            obs = f.features()
            policy = choice.TransitionTree(model)
            intent = policy.request(obs)
            f.intervene(intent)
            f.task.policy = policy
            result.update(features=obs, intent=intent, margin=policy.score)
            if trajectory:
                trajectory(f, result)
            result.update(f.finish())
            if session:
                result.update(
                    contacts=list(session.bridge.contacts), version=session.session.version
                )
                if result["contacts"]:
                    result.update(collision=True, on_time=False, safe_completion=False)
            result.update(valid=True)
        except Exception:
            result.update(error=traceback.format_exc())
        finally:
            try:
                if f:
                    f.ex.stop()
            finally:
                if session:
                    session.close()
        return result

    def main():
        ap = argparse.ArgumentParser(description=__doc__)
        for key in ("matrix", "fit", "output"):
            ap.add_argument("--" + key, type=Path, required=True)
        ap.add_argument("--carla-port", type=int)
        ap.add_argument(
            "--adaptive", action="store_true", help="Refresh when observed tracks approach expiry"
        )
        ap.add_argument("--cases", nargs="+")
        ap.add_argument("--model", choices=("hybrid", "paired", "direct"), default="hybrid")
        args = ap.parse_args()
        logging.disable(logging.WARNING)
        root = args.output
        model = read(args.fit / "models.json")[args.model]
        if model["domain"] == "motion":
            group = (s for s in scenes.cases() if s.town in scenes.SPLIT["test"])
        elif model["domain"] == "crosswalk":
            group = (s for s in walkers.crossings() if s.town in scenes.SPLIT["test"])
        else:
            group = (s for s in bays.matrix() if s.town in bays.SPLITS["test"])
        available = {s.name: s for s in group}
        names = args.cases or list(available)
        if len(names) != len(set(names)) or set(names) - set(available):
            ap.error("Use distinct test cases")
        root.mkdir(parents=True, exist_ok=True)
        config = dict(
            names=names,
            port=args.carla_port,
            adaptive=args.adaptive,
            model=model,
            manifest=sha(args.matrix / "manifest.json"),
            sources={str(p.relative_to(ROOT)): sha(p) for p in source_files(ROOT)},
        )
        if (root / "manifest.json").exists() and read(root / "manifest.json") != config:
            raise ValueError("Cannot merge runs with a different configuration")
        save(root / "manifest.json", config)
        rows = []
        for name in names:
            s = available[name]
            path = args.matrix / (s.town + ".json")
            meta = read(args.matrix / "manifest.json")["maps"][s.town]
            if sha(path) != meta.get("geometry", meta.get("lane")):
                raise ValueError("Changed test geometry")
            target = root / (name + ".json")
            r = (
                read(target)
                if target.exists()
                else run(s, read(path), model, args.carla_port, adaptive=args.adaptive)
            )
            save(target, r)
            if not r["valid"]:
                raise RuntimeError(r.get("error", "Invalid trial"))
            rows.append({k: v for k, v in r.items() if k not in ("telemetry", "history")})
            save(root / "summary.json", rows)
            print(
                name, r["intent"], r["on_time"], r["collision"], round(r["elapsed"], 2), flush=True
            )

    if __name__ == "__main__":
        main()
