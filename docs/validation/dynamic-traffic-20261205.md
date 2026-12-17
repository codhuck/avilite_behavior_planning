# Dynamic parking traffic — 5 December 2026

Twelve declared CARLA episodes completed parking, with no recorded ego contacts,
footprint overlaps or boundary violations. This is a controlled parking-pad
integration test, not validation of urban driving or a learned interaction policy.

## Setup

- CARLA client/server 0.9.16, Audi A2, fixed 50 ms physics steps.
- Native AVLite synchronous executor, asynchronous path search and frozen refined
  diffusion selector. Every dispatch was audited as `diffusion`, with no fallback.
- Parking cruise override: 1.2 m/s; unchanged model approach choices up to 2 m/s.
  Existing static collision, boundary, stopped handover and terminal pose checks
  remain active. No physics disabling or trajectory replay during the episodes.
- Independent constant-velocity guard: 3 s horizon, 0.5 m footprint margin and
  0.5 s clear-gap hysteresis. The guard receives current actor footprints and
  velocities, never future actor schedules.
- Ground-truth localization and actor tracks. RGB is for recording only.
- Four conditions × seeds 61, 62, 63, selected before the final series. Seeds
  change actor start times slightly; geometry is shared. These are not twelve
  independent maps or held-out traffic distributions.
- The previous duration forecaster is disabled: its slow, static parking setting
  does not cover this speed profile and interacting traffic.

## Results

| Condition | Completed | Duration, s | Dynamic yield events per run | Minimum dynamic clearance, m |
| --- | ---: | ---: | ---: | ---: |
| Clear | 3/3 | 32.10–32.65 | 0 | — |
| Pedestrian crossing | 3/3 | 35.20–35.80 | 1 | 0.614 |
| Crossing car | 3/3 | 33.85–34.30 | 1 | 3.766 |
| Three pedestrians, crossing car, occupied bay A | 3/3 | 45.95–46.80 | 2 | 4.183 |

The mixed case selected bay B in every run; the other cases selected bay A.
Each scripted participant physically travelled more than 20 m. A vehicle shown
in a scene was not merely a static visual prop. All yields were followed by
resumption and successful completion. The guard is deliberately conservative;
the clearance numbers do not establish a formal minimum-distance guarantee.

The old 0.4 m/s parking profile completed a separate clear-scene control run in
81.25 s. The new clear-scene runs took 32.10–32.65 s. This compares two speed
profiles, not two neural methods; it is not evidence of a diffusion advantage.
The legacy default is retained for other callers.

## Execution audit

The initial mixed development scene assigned a pedestrian a route overlapping
the occupied bay. A later invalid walker footprint aborted that run. The route
was moved outside the parked vehicle before declaring the final cohort. The
failed development recording was retained; it is not counted as a success.

After the first six final episodes, the runner exited with SIGTERM (143), with
the cause unknown. The in-flight crossing-car attempt has no completed outcome
and is marked interrupted. All six completed records were kept. One server
restart exited with code 139; the next succeeded. The remaining six episodes
ran in two batches using the byte-identical original runtime calibration and
the same checkpoint, planning, control, scenario and guard sources. Only the
runner changed: explicit calibration reuse, interrupt cleanup, and a correction
to the video-only projection of bay outlines. No completed failure was replaced.

One extra pedestrian demonstration was recorded after correcting those video
annotations. It does not replace any of the twelve declared episode records.
Live videos use actual camera frames paired by CARLA frame ID to telemetry;
dropped frames are counted and held so the presentation remains at 1× speed.

## Evidence and checks

The machine-readable [aggregate](dynamic-traffic-20261205.json) contains twelve
source record hashes, outcomes, clearances, actor travel distances and yield
counts. Local raw evidence is in
`~/avlite/artifacts/dynamic-traffic-20261205`, including
`protocol.json`, `interruption.json`, and the continuation directories.

Validation: 563 tests passed, including predicted crossing, fast actor sweeps,
stationary ego protection, clear-gap resumption, stale observations and duplicate
track rejection. The changed Python files pass Ruff. See
[the guide](../dynamic-traffic.md) for commands and API boundaries.

The next research step is broader scenario coverage and perception uncertainty,
with matched baselines and repeated runs. This result does not demonstrate
occluded pedestrian detection, road rules, high-speed traffic, evasive planning,
mission-level recovery, or a benefit from learning the interaction policy.
