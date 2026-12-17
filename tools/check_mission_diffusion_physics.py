"""Run actual AVLite shuttle dynamics with the new mission sequence selector."""

if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import importlib
    import json
    from pathlib import Path

    from _bootstrap import load_plugin

    p = load_plugin()
    api = importlib.import_module(p.__name__ + ".scenarios.mission_suffix_physics")
    physics = importlib.import_module(p.__name__ + ".scenarios.mission_physics")
    seq = importlib.import_module(p.__name__ + ".planning.mission_diffusion")

    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--training", type=Path, required=True)
        parser.add_argument("--actor", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(parents=True, exist_ok=False)
        model, metadata = api.fit_physical_model(json.loads(args.training.read_text()))
        model.save(args.output / "model.json")
        actor = seq.MissionSequenceModel.load(args.actor)
        metadata.update(
            actor_sha256=actor.digest,
            training_sha256=hashlib.sha256(args.training.read_bytes()).hexdigest(),
            note="Physical integration; task-level actor transferred without physical fine-tuning",
        )
        (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2))
        results = []
        layouts = [
            physics.ShuttleLayout("suffix-physical-new-a", stretch=1.03, yaw=0.13),
            physics.ShuttleLayout(
                "suffix-physical-new-b", stretch=1.12, lateral=0.95, yaw=-0.18, origin=(10, 5)
            ),
        ]
        scenarios = {
            "local_occupancy": (("A", -1),),
            "shared_access": (("A", -1), ("G", -1), ("N", -1)),
            "near_parking_blocked": (("A", -1), ("N", -1)),
            "temporary_access": (("A", -1), ("G", 25)),
        }
        for layout in layouts:
            for index, (name, blockers) in enumerate(scenarios.items()):
                episode = physics.ShuttleEpisode(layout, 900 + index, blockers)
                result = api.run_physical(episode, model, actor)
                result["scenario"] = name
                (args.output / f"{layout.name}-{name}.json").write_text(json.dumps(result))
                results.append(
                    {
                        k: v
                        for k, v in result.items()
                        if k not in {"telemetry", "history", "planning", "skill_events"}
                    }
                )
                print(
                    layout.name,
                    name,
                    result["state"],
                    result["reason"],
                    result["drop"],
                    result["park"],
                    flush=True,
                )
        (args.output / "report.json").write_text(
            json.dumps(dict(complete=True, runs=results), indent=2)
        )

    if __name__ == "__main__":
        main()
