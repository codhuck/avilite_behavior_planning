"""Optional CPU inference worker for the local Diffusion Planner checkpoint."""

if __name__ == "__main__":
    import argparse
    import time
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import torch
    from diffusion_planner.planner.planner import DiffusionPlanner
    from diffusion_planner.research.refresh_sampler import SamplingSession
    from diffusion_planner.utils.config import Config
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    config = Config(str(args.checkpoint / "args.json"), None)
    config.device = "cpu"
    planner = DiffusionPlanner(
        config,
        str(args.checkpoint / "model.pth"),
        TrajectorySampling(num_poses=20, time_horizon=2),
        TrajectorySampling(num_poses=80, time_horizon=8),
    )
    planner.initialize(SimpleNamespace(map_api=None, route_roadblock_ids=[]))
    with np.load(args.inputs, allow_pickle=False) as raw, torch.no_grad():
        tensors = {name: torch.from_numpy(raw[name]) for name in raw.files}
        start = time.perf_counter()
        normalized = planner.observation_normalizer(tensors)
        encoding = planner._planner.encoder(normalized)
        sampler = SamplingSession(
            planner._planner.decoder.decoder,
            encoding,
            normalized,
            steps=10,
            generator=torch.Generator().manual_seed(args.seed),
        )
        xy = sampler.finish()[0, 0, :, :2].cpu().numpy()
        np.savez(args.output, xy=xy, nfe=sampler.nfe, seconds=time.perf_counter() - start)
