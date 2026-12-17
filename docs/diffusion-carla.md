# Diffusion selection in CARLA

This experiment runs `ComputeParkingTask` through `PlanningSyncExecuter`, with
CARLA advancing the vehicle physics. The frozen model selects a parking bay,
search effort, approach speed and whether to move during search. A separate
worker computes the parking path; the task checks the returned path against the
measured vehicle pose and current obstacle polygons before handing over.

The experiment uses simulator localization and bounding boxes of parked cars.
It does not test a camera detector, LiDAR inference, traffic lights or pedestrians.
The generated OpenDRIVE pad is a controlled parking experiment, not a city route.

## Run

Use an environment with AVLite and a matching CARLA Python client. From the
plugin root, with an otherwise unused server on port 2000:

```bash
python tools/check_diffusion_carla.py --output logs/carla-diffusion
```

The command refuses to replace a world containing vehicles. It then replaces the
map with a flat test pad, enables synchronous 50 ms ticks, and disables rendering.
It restores the pad's previous simulation settings and destroys experiment actors
on exit. It does not reload the original map or stop the server.

The default comparison uses three frozen models, three cases and two sampling
seeds: eighteen episodes. Checkpoint hashes, source hashes and the protocol are
written before the episodes; each completed episode is saved separately.

| Case | Change |
| --- | --- |
| `open` | Both surveyed bays are empty. |
| `occupied_near` | A physical parked car occupies the first bay. |
| `delayed` | Each search worker has an additional, explicitly labelled 4 s delay. |

All methods use the same vehicle, controller, geometry, 120 s mission deadline
and 50 ms inference cap. Their execution order rotates. The refined diffusion
and matched classifier are the checkpoints selected on the earlier validation
set; these experiments do not retrain or select weights from CARLA outcomes.

For a shorter diagnostic run:

```bash
python tools/check_diffusion_carla.py --output logs/carla-diffusion-pilot \
  --methods refined_diffusion --cases open --seeds 41
```

## Vehicle geometry

The test vehicle is an Audi A2. Its physical bounding box, wheelbase and steering
limit are read from CARLA. Planning uses a conservative 4.5 × 1.8 m envelope,
matching the frozen models' admitted domain. The adapter checks that this
envelope contains the actual car, including bounding-box offsets; it refuses
a larger car rather than shrinking its footprint. Both dimensions are logged.
The scheduler's domain guard remains enabled, and a run using the rule fallback
is saved but stops the comparison as invalid evidence for the learned policy.
The parking controller and search use the same rear-axle offset.
Paths are stored as body-center poses, while direction and curvature are checked
at the rear axle. Collision checks still cover the full body footprint.

The worker response carries the reference offset. A response with a different
offset from the request is rejected. Installing a path into a planner with a
different offset is also rejected. A missing offset in an older body-centered
response defaults to zero.

Worker-time calibration uses the same vehicle dimensions and rear reference as
the experiment. While a search is outstanding, execution is paced so that one
simulation second does not run faster than one wall second. Other phases may
run faster than real time. The injected delay is recorded separately from
ordinary search timing.

## Reading results

`summary.json` contains completion, reasons for stopping, geometry violations,
CARLA contact events and dispatch/handover logs. Individual files additionally
contain the vehicle trace. A safe stop is not counted as mission completion.
Compare methods within this protocol; do not mix its physical durations with
BasicSim or label derived training-context scores as CARLA success rates.

The current maneuver-duration input is an analytic estimate. It is not a
calibrated CARLA completion-time predictor. A model can propose a nominally
feasible action that later reaches the mission deadline; the executor still
stops at that deadline.

## Early rejection of occupied goals

Before model selection, the task can reject goals whose inflated vehicle
footprint intersects a current obstacle or does not fit the surveyed bay and
drivable area. This avoids launching coarse and full searches for a destination
that cannot fit the vehicle. The veto uses the same observed geometry for every
model. It is recomputed on each dispatch and is not stored as a permanent search
failure. An obstacle touching a bay away from the goal footprint does not by
itself reject the goal.

The final runner enables this prefilter. To reproduce the earlier selection
ablation, pass `--no-goal-prefilter`. Collision checks along the trajectory and
at handover remain enabled in both modes. Report these two series separately:
an improvement from a common geometry check is not an improvement to diffusion
training or a learned capability.

The [5 December validation report](validation/diffusion-carla-20261205.md)
separates primary runs, correction checks and unsuccessful integration pilots.
