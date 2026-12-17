# Town10 urban scenes in CARLA

Six urban fixtures were executed with the native AVLite road planning stack in
CARLA 0.9.16. Three reached the route endpoint and stopped. None passed all
acceptance criteria. This is a scene-transfer and baseline test, not a diffusion
experiment.

## Results

The primary matrix uses seed 301 and a requested cruise speed of 10 m/s
(36 km/h). Each episode has a 90 s simulation-time limit. Actor counts exclude
ego and include ten Traffic Manager vehicles in each scene.

| Scene | Actors | Time, s | Peak speed, km/h | Outcome |
| --- | ---: | ---: | ---: | --- |
| Junction crossflow | 10 | 69.4 | 31.8 | Route completed; acceleration/braking limits exceeded |
| Pedestrian group | 15 | 71.3 | 31.9 | Route completed; acceleration/braking limits exceeded |
| Occluded crossing | 16 | 28.6* | 33.4 | Aborted: physical walker disappeared |
| Stopped bus | 11 | 90.0 | 24.3 | Blocked behind bus; 17.9 m progress |
| Queue spillback | 14 | 90.0 | 30.3 | Blocked behind queue; 24.9 m progress |
| Signal and observation dropout | 15 | 77.0 | 27.3 | Route completed; acceleration/braking limits exceeded |

\* Last complete trace sample. The recording contains one subsequent frame.

Five episodes produced full audit results. Those five recorded no ego collision
sensor events, footprint contacts, red-light entries, occupied-crossing entries,
STOP violations or time outside the drivable mask. The three completed routes
each contain one valid STOP passage. This does not establish that all background
traffic was collision-free or that the ego had a comfortable safety margin.

All five audited episodes exceeded the unchanged motion limits: 3 m/s²
acceleration and 4.5 m/s² braking. Measured peaks were 8.3–10.0 m/s² acceleration
and 11.1–14.6 m/s² braking. Bus and queue waiting times were 81.6 s and 80.6 s,
respectively, against a 35 s limit. Safe stationary waiting alone does not count
as mission completion.

The occluded-crossing video shows fallen pedestrians among the van and nearby
traffic. The runner then aborts on `Lost physical actor walker_0`. The seed 302
diagnostic repeat also aborts, with a last complete sample at 28.9 s. Neither
episode has a complete collision audit; neither is counted as collision-free.
The available evidence does not identify every collision participant or its
precise cause. Both recordings and incomplete traces are retained. Pedestrian
invulnerability was not enabled to turn the failure into a completed run.

## Execution

- Packaged `Town10HD_Opt`, not a regenerated straight-road world.
- AVLite `PlanningSyncExecuter` runs perception, road behavior, path planning,
  velocity planning and control. Ego receives throttle/brake/steering commands;
  it does not use CARLA autopilot.
- Traffic Manager controls physical background vehicles; walkers receive
  walking commands. The bus, van and queue remain stationary. No actor is
  teleported during the episode.
- Current simulator state supplies observations. Occlusion uses the fixture's
  distance gate and dropout removes observations for two seconds. These are
  not RGB/LiDAR perception evaluations. The camera records video only.
- Native ego collision sensing supplements the sampled 2D footprint audit.
- Physics timestep: 0.1 s, with 0.01 s substeps. Video: 960×540, 10 frames per
  simulation second, Low rendering quality. Playback duration is simulation
  time, not a wall-clock throughput measurement.

The primary groups and diagnostic repeat share source fingerprint
`4c3bb5337cf42a0bbc97833aaa9d5312f109b54ae1b4d04033e19b412e1d410a`.
The physical map hash is
`5d883b799f634030af92be1e9d79d107845540ba04338e8c60e095be1aef7be7`.

## Artifacts and reproduction

Machine-readable results: [urban-carla-20261206.json](urban-carla-20261206.json).
Local run index with links to all seven videos:
`~/avlite/logs/urban-carla-20261206/README.md`.
Raw groups are in sibling directories with suffixes `-a`, `-b`, `-c`, and
`-repeat`. The index directory also contains the source snapshot, dependency
versions, test output, console logs, video hashes and cleanup evidence.

From the plugin checkout, with an idle CARLA server:

```bash
python tools/check_urban_town.py --backend carla --record \
  --cases junction_crossflow crosswalk_crowd occluded_crosswalk \
          stopped_bus queue_spillback signal_and_dropout \
  --seeds 301 --speeds 10 --output ../logs/urban-carla-new
```

Use a fresh output directory. Exit code 1 indicates failed driving criteria;
it does not mean that the server never started. The diagnostic repeat uses
`--cases occluded_crosswalk --seeds 302` and a different output directory.

The host initially had NVIDIA kernel driver 580.178.04 and newer userspace
libraries. CARLA ran in a separate container with matching libraries extracted
from the [official NVIDIA archive](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/).
No host driver installation or reboot was performed. The temporary libraries
under `/tmp/carla-nvidia-compat/extracted` must remain available for that
container to restart. This workaround is environment-specific.

## Checks and remaining work

The adapter and related scenario tests passed: **54 tests**. Ruff and formatting
checks passed. FFprobe verified all seven recordings; the five full episodes
have exactly one recorded video frame per simulation step. Source files match
the archived hashes. Post-run inspection found no remaining vehicle, walker,
sensor or controller actors, and synchronous mode was restored to false.

The next implementation work is to diagnose the occluded-crossing traffic and
walker contacts with participant-level event logging, calibrate physical
longitudinal control, and add a verified continuation around persistent lane
obstructions. A dedicated dynamic-scene interface and paired comparisons are
still needed before testing the diffusion task selector on these fixtures.
One primary seed per scene and one diagnostic repeat are insufficient for
statistical performance claims or real-vehicle readiness.
