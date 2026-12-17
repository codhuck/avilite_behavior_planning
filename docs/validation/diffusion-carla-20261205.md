# Frozen task selectors in CARLA — 5 December 2026

This comparison uses actual CARLA 0.9.16 vehicle physics with AVLite’s
`PlanningSyncExecuter` and `ComputeParkingTask`. The model selects the bay,
search effort, approach speed and move/wait action. Search runs in a separate
process and hands over only after stopped-pose and obstacle validation.

All 18 primary episodes completed without recorded collision contacts or
drivable-boundary violations. Every dispatch used its named neural model;
none used the rule fallback. The refined diffusion policy did not consistently
outperform the original diffusion or the classifier.

## Primary comparison

Three fixed cases, sampling seeds 41 and 42, a common 120 s simulation deadline,
24 chains for diffusion, direct classifier evaluation and a 50 ms inference cap.
Checkpoints were frozen before testing;
no CARLA outcome was used to fit or select weights. Method order rotated.
The primary series did not prefilter occupied goals; path and handover
collision checks remained enabled.

| Case | Method | Completion | Simulation time, seed 41 / 42 (s) | Search dispatches, total |
| --- | --- | --- | --- | --- |
| `open` | Original diffusion | 2/2 | 83.75 / 81.00 | 2 |
| `open` | Refined diffusion | 2/2 | 92.30 / 86.10 | 2 |
| `open` | Matched classifier | 2/2 | 80.10 / 82.35 | 2 |
| `occupied_near` | Original diffusion | 2/2 | 89.45 / 86.05 | 2 |
| `occupied_near` | Refined diffusion | 2/2 | 88.30 / 90.60 | 6 |
| `occupied_near` | Matched classifier | 2/2 | 111.25 / 90.45 | 6 |
| `delayed` | Original diffusion | 2/2 | 79.85 / 83.20 | 2 |
| `delayed` | Refined diffusion | 2/2 | 79.25 / 78.95 | 2 |
| `delayed` | Matched classifier | 2/2 | 85.05 / 89.25 | 2 |

The delayed case adds 4 s after each actual search. This is an injected
result delay, not a measured harder solver problem. Runtime calibration does
not know that future delay. Timing includes controller and handover effects;
with only two runs per case, small differences are not a statistical ranking.

The classifier uses substantially less inference time. Median measured
selection overhead across dispatches in the primary series:

- Original diffusion: 5.92 ms.
- Refined diffusion: 5.56 ms.
- Matched classifier: 1.04 ms.

## Occupied-goal correction

The refined diffusion and classifier each tried both search efforts for the
occupied first bay before switching. The executor rejected these paths, so
there was no collision, but the unnecessary searches wasted time. The
original diffusion selected the free second bay immediately in both runs.

A common geometric prefilter now excludes a goal when the inflated final
vehicle footprint intersects a current obstacle, leaves the drivable area or
does not fit the bay. This applies equally to all selectors. It is refreshed
on each dispatch and does not permanently blacklist a temporarily occupied bay.

The six follow-up episodes use the same checkpoints, occupied case and seeds.
They are a separate integration ablation, not extra evidence for training
improvements. Their calibration is a fresh independent set of worker timings.

| Method | Completion | Simulation time, seed 41 / 42 (s) | Search dispatches before → after |
| --- | --- | --- | --- |
| Original diffusion | 2/2 | 89.75 / 86.60 | 2 → 2 |
| Refined diffusion | 2/2 | 89.75 / 83.05 | 6 → 2 |
| Matched classifier | 2/2 | 84.75 / 85.95 | 6 → 2 |

Any reduction in search attempts here belongs to the shared geometric
prefilter, not to the diffusion model learning to understand parked vehicles.

## Transfer fixes and discarded diagnostics

The first body-centered physics pilot stopped with `goal_pose_not_reached`:
its endpoint heading was about 7.8 degrees off. It had no contact. CARLA
needs a consistent rear-axle reference for this controller. Asynchronous
solutions now carry that offset, validate direction/curvature at the axle,
retain full-body collision checks, and reject a mismatched worker or planner.

The old 8 × 8 m maneuver fixture had no path in the bounded curve family
with that rear reference. The controlled pad fixture uses a 12 × 11 m
maneuver instead; the unsuccessful pilot remains recorded.

An initial comparison with the Audi’s unpadded dimensions invoked the domain
guard and used the rule fallback. Six completed diagnostic runs from that
interrupted series are excluded from the neural-policy results. The final
adapter uses a conservative 4.5 × 1.8 m planning envelope, checks that it
contains the physical bounding box including offsets, and logs both sizes.
The model’s domain guard was not relaxed. The runner now refuses to count a
fallback episode as a neural-policy experiment.

## Scope and limitations

- One generated flat OpenDRIVE pad, one vehicle and three fixed cases.
- Simulator localization and parked-vehicle bounding boxes; no sensor detector.
- Model inference is CPU NumPy; CARLA uses the local RTX 4060 Laptop GPU.
- Fixed 50 ms physics ticks; execution is wall-paced while search is pending.
- Rear offset is half the measured wheelbase, matching the existing parking harness.
- A 120 s deadline was set after the integration pilot; it is not a held-out deadline benchmark.
- Maneuver-duration estimates are still analytic, not calibrated CARLA predictions.
- No pedestrian, city-driving, unseen-map or real-vehicle generalization claim.
- Small repeated fixtures establish integration; they do not establish superiority or safety guarantees.

## Artifacts and commands

Raw traces and pre-run hashes are in:

- `logs/carla-diffusion-frozen-20261205/` — primary 18 runs.
- `logs/carla-diffusion-goal-filter-20261205/` — six correction checks.
- `logs/carla-diffusion-pilot-20261205/` — body-center failure.
- `logs/carla-diffusion-pilot-axle-20261205/` — bounded solver infeasibility.
- `logs/carla-diffusion-pilot-pad-20261205/` — integration pilot.
- `logs/carla-diffusion-comparison-20261205/` — interrupted fallback-only diagnostic.

The primary directory also contains `source-before-goal-filter.zip`, whose
source files match the hashes recorded before the run. The companion
[JSON report](diffusion-carla-20261205.json) preserves summaries, checkpoint
hashes and per-trace hashes. Raw logs are local and excluded from release archives.

```bash
python tools/check_diffusion_carla.py --output logs/carla-primary --no-goal-prefilter
python tools/check_diffusion_carla.py --output logs/carla-goal-filter --cases occupied_near
```

See the [CARLA experiment guide](../diffusion-carla.md) for server ownership
and cleanup details. These commands replace the map on an exclusive server.

## Repository checks

- Full standalone suite: **548 passed** in 186.70 s.
- Ruff lint and formatting passed.
- Repository check: 302 local links and consistent root exports.
- Regression tests cover rear-axle solution transport, reference mismatch,
  full-body collision validation and occupied-goal vetoes that can clear.
- Final source hashes match the six-run follow-up protocol.

The simulator container was stopped after evaluation to release GPU resources.
Changes remain local on `research/diffusion-planning`; no commit or push was made.
