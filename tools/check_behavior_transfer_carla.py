"""Drive fixed test alternatives on a dedicated CARLA physics surface."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    import logging
    import traceback
    from dataclasses import asdict
    from pathlib import Path

    from check_behavior_counterfactuals import ROOT, plugin, save, source_files

    scenes = importlib.import_module(plugin.__name__ + ".scenarios.behavior_transfer")
    backend = importlib.import_module(plugin.__name__ + ".scenarios.behavior_choices_carla")

    def run(spec, lane, intent, port):
        session = backend.ChoiceCarlaSession(port)
        fixture = None
        result = dict(valid=False)
        try:
            session.start()
            fixture = scenes.TransferFixture(spec, lane)
            fixture.ex.world = session.create_world(fixture.ex)
            fixture.prepare_checkpoint()
            inputs = fixture.features()
            fixture.intervene(intent)
            result = fixture.finish()
            result.update(
                valid=True,
                case=asdict(spec),
                features=inputs,
                intent=intent,
                contacts=list(session.bridge.contacts),
                version=session.session.version,
            )
            if result["contacts"]:
                result.update(collision=True, on_time=False, safe_completion=False)
        except Exception:
            result.update(valid=False, error=traceback.format_exc())
        finally:
            try:
                if fixture is not None:
                    fixture.ex.stop()
            finally:
                try:
                    session.close()
                except Exception:
                    result.update(valid=False, cleanup_error=traceback.format_exc())
        return result

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--matrix", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--port", type=int, default=2100)
        args = parser.parse_args()
        logging.basicConfig(level=logging.ERROR)
        root = args.output
        root.mkdir(parents=True)
        source = json.loads((args.matrix / "manifest.json").read_text())
        # One clean/fault pair per fault type on the two held-out layouts.
        selected = {5000: False, 6001: True, 5102: True, 6103: False}
        specs = [c for c in scenes.matrix() if selected.get(c.seed) == c.busy]
        if len(specs) != 8 or any(c.town not in scenes.SPLITS["test"] for c in specs):
            raise ValueError("Unexpected transfer split")
        save(
            root / "manifest.json",
            dict(
                cases=[asdict(c) for c in specs],
                intents=scenes.INTENTS,
                port=args.port,
                source_hashes={
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in source_files(ROOT)
                },
                maps=source["maps"],
                surface="Generated flat test pad, projected lane geometry",
                reset="sequential",
                observations="perturbed simulator tracks",
            ),
        )
        rows = []
        for spec in specs:
            path = args.matrix / (spec.town + ".json")
            if hashlib.sha256(path.read_bytes()).hexdigest() != source["maps"][spec.town]["lane"]:
                raise ValueError("Unexpected route geometry")
            for intent in scenes.INTENTS:
                result = run(spec, json.loads(path.read_text()), intent, args.port)
                save(root / f"{spec.name}-{intent}.json", result)
                if not result["valid"]:
                    raise RuntimeError(result)
                rows.append({k: v for k, v in result.items() if k not in ("history", "telemetry")})
                save(root / "summary.json", rows)
                print(
                    spec.name,
                    intent,
                    result["state"],
                    result["on_time"],
                    round(result["elapsed"], 2),
                    flush=True,
                )

    if __name__ == "__main__":
        main()
