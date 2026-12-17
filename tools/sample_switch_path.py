"""CPU worker for two-stage decisions, kept separate from the AVLite environment."""

if __name__ == "__main__":
    import json
    import sys
    import time
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import torch
    from diffusion_planner.planner.planner import DiffusionPlanner
    from diffusion_planner.research.refresh_sampler import SamplingSession
    from diffusion_planner.utils.config import Config
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    def emit(**data):
        print("@motion@" + json.dumps(data, allow_nan=False), flush=True)

    def encode(packet):
        with np.load(packet["file"], allow_pickle=False) as raw:
            tensors = {name: torch.from_numpy(raw[name]) for name in raw.files}
        obs = planner.observation_normalizer(tensors)
        ids = packet["ids"][: decoder._predicted_neighbor_num]
        tokens = ["ego"] + ids + [None] * (decoder._predicted_neighbor_num - len(ids))
        return planner._planner.encoder(obs), obs, tensors, tokens

    class GuidedSession(SamplingSession):
        """Guide DPM steps using a smooth, speed-matched lane-change reference."""

        def __init__(self, *args, reference, **kwargs):
            self.reference = reference
            # Spend the last evaluation on a regular solver step instead
            # of an extra unconstrained denoise-to-zero prediction.
            kwargs["steps"] += 1
            super().__init__(*args, **kwargs)

        def finish(self):
            self.advance(self.steps)
            physical = self.decoder._state_normalizer.inverse(self.x.reshape(self.shape))
            return physical[:, :, 1:]

        def _set_condition(self, encoding, inputs):
            super()._set_condition(encoding, inputs)
            normalizer = self.decoder._state_normalizer
            anchor = self.current.new_tensor(self.reference)
            if anchor.shape != (30, 2) or not torch.isfinite(anchor).all():
                raise ValueError("Invalid lane-change reference")
            target = (anchor - normalizer.mean[0, 0, :2]) / normalizer.std[0, 0, :2]
            u = torch.arange(len(anchor), dtype=anchor.dtype) / len(anchor)
            weights = (1 - u.square() * (3 - 2 * u))[:, None]

            def guide(clean, _time):
                result = clean.clone()
                xy = result.view(self.shape)[:, 0, 1:31, :2]
                xy.lerp_(target, weights)
                return result

            self.solver.correcting_x0_fn = guide

    torch.set_num_threads(1)
    directory = Path(sys.argv[1])
    config = Config(str(directory / "args.json"), None)
    config.device = "cpu"
    planner = DiffusionPlanner(
        config,
        str(directory / "model.pth"),
        TrajectorySampling(num_poses=20, time_horizon=2),
        TrajectorySampling(num_poses=80, time_horizon=8),
    )
    planner.initialize(SimpleNamespace(map_api=None, route_roadblock_ids=[]))
    decoder = planner._planner.decoder.decoder
    emit(ready=True)
    pending = None
    with torch.no_grad():
        for line in sys.stdin:
            packet = json.loads(line)
            start = time.monotonic()
            if pending is None:
                if packet["stage"] != "start" or packet["mode"] not in (
                    "finish",
                    "refresh",
                    "restart",
                    "ego_only",
                    "original",
                ):
                    raise ValueError("Missing initial observation")
                mode = packet["mode"]
                seed = packet["seed"]
                enc, obs, _, tokens = encode(packet)
                anchor = packet.get("reference")
                session_type = GuidedSession if anchor is not None else SamplingSession
                session = session_type(
                    decoder,
                    enc,
                    obs,
                    steps=11 if mode == "finish" else 10,
                    **({"reference": anchor} if anchor is not None else {}),
                    generator=torch.Generator().manual_seed(seed),
                )
                session.advance(5)
                pending = packet
                emit(nfe=session.nfe, seconds=time.monotonic() - start)
                continue
            if packet["stage"] == "cancel":
                pending = None
                emit(cancelled=True)
                continue
            if packet["stage"] != "complete" or packet["stamp"] <= pending["stamp"]:
                raise ValueError("Missing fresh observation")
            extra = 0
            detail = None
            if mode not in ("finish", "original"):
                enc, obs, raw, ids = encode(packet)
                if mode in ("refresh", "ego_only"):
                    if isinstance(session, GuidedSession):
                        session.reference = packet["reference"]
                    detail = session.refresh(
                        enc,
                        obs,
                        raw,
                        pending["pose"],
                        packet["pose"],
                        tokens,
                        ids,
                        packet["stamp"] - pending["stamp"],
                        generator=torch.Generator().manual_seed(seed + 100000000),
                    )
                else:
                    extra = session.nfe
                    session = SamplingSession(
                        decoder, enc, obs, steps=5, generator=torch.Generator().manual_seed(seed)
                    )
            xy = session.finish()[0, 0, :, :2].cpu().numpy()
            if not np.isfinite(xy).all() or xy.shape != (80, 2):
                raise ValueError("Unexpected prediction")
            np.save(packet["output"], xy)
            emit(
                nfe=session.nfe + extra,
                seconds=time.monotonic() - start,
                transport=detail,
                ready_at=time.monotonic(),
            )
            pending = None
