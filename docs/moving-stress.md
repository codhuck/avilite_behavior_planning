# Moving handover at road speeds

This opt-in stress runner tests the moving task at 14, 22, 28 and 33 m/s
(50.4, 79.2, 100.8 and 118.8 km/h). It does not enable these speeds in installed
profiles. The ordinary handover speed ceiling remains 15 m/s; only the explicit
stress course supplies a 36 m/s envelope. Other admission and dynamics thresholds
remain unchanged.

## Run

Start an exclusively owned, empty CARLA 0.9.16 server on localhost:2000. The tool
refuses a world with vehicles, walkers or sensors. It replaces the empty map with
a generated 3 km straight test pad, enables synchronous physics with substeps and
runs without RGB rendering. It destroys its own actors and restores world settings
on exit; the generated map remains loaded.

```bash
python tools/check_moving_stress.py --backend carla \
  --output logs/moving-stress-carla --seeds 201 202 \
  --speeds 14 22 28 33 --efforts coarse
```

For an isolated kinematic comparison, use a separate output directory:

```bash
python tools/check_moving_stress.py --backend basicsim \
  --output logs/moving-stress-basicsim --seeds 201 202 \
  --speeds 14 22 28 33 --efforts coarse
```

Both paths use `PlanningSyncExecuter`, `MovingManeuverTask` and the same geometric
worker. The CARLA bridge advances actual vehicle physics through throttle, brake
and steering commands. Vehicle speed is stabilized before recording, and measured
initial speed must be within 5% (or 1 m/s) of the requested speed. Traffic is placed
at its initial scene positions after drivetrain warm-up. No actor teleportation
or velocity override is applied during the recorded episode.

## Cases

| Case | Environment |
| --- | --- |
| `clear` | Unobstructed lane transition; control baseline |
| `dense_flow` | Ten vehicles: a slower leader, faster rear car and adjacent traffic |
| `lead_brakes` | The leader changes its target speed with 7 m/s² deceleration after two seconds |
| `cut_in` | An adjacent vehicle begins a two-second lane change after two seconds |
| `pedestrian_group` | Four walkers start crossing at staggered times amid the ten cars |
| `stale_sensor` | Ten vehicles remain active while observation updates stop after two seconds |

The search gets current actor geometry and velocity, never their future scripts.
These are simulator tracks, not camera/LiDAR detections. The pedestrian case at
high speed is an adversarial boundary test, not a claim that driving at 119 km/h
through a pedestrian crossing is appropriate.

The background cars follow prescribed speed/lateral targets. They do not contain
a collision-avoidance or yielding driver. Rear impacts during ego braking are
therefore part of this adversarial test, not a calibrated estimate of real traffic
risk. CARLA dynamics and BasicSim actor scripts produce different actual tracks;
their counts must not be presented as perfectly paired physical experiments.

## Outcome definitions

- `route_completed`: the ego reached the end of the lane-transition reference and
  stopped without a recorded contact or drivable-boundary violation.
- `success`: route completion plus measured longitudinal and lateral acceleration
  within the declared 4.5 m/s² limits throughout the episode, including stopping.
- `motion_limit_exceeded`: finite-difference measured speed/heading exceeds either
  acceleration threshold. This includes CARLA's low-speed stopping transients;
  the metric is not smoothed to remove them.
- `invalid_environment_actor`: a traffic actor disappears or loses valid geometry.
  The episode is retained as invalid and cannot count as a pass. A previous
  footprint is used only for termination bookkeeping, not to continue driving.

Contact flags include conservative swept full-body overlap between frames and a CARLA
collision sensor. Swept overlap can precede actual contact, especially for close
vehicles moving in the same direction. The report separates these flags from
sensor-confirmed CARLA collisions. Either kind of flag terminates the trial; this is not a simulation
of the full aftermath of a crash. Every trace records actual speeds, positions,
actor footprints, task events and natural worker runtime. Protocol/source snapshots
are saved before the series. Interruptions leave an incomplete manifest.

```bash
python tools/summarize_moving_stress.py \
  --input logs/moving-stress-carla logs/moving-stress-basicsim \
  --output logs/moving-stress-audit.json
python tools/plot_moving_stress.py --input logs/moving-stress-carla \
  --output logs/moving-stress-speed
```

This is a straight-road stress test of a finite geometric maneuver, not a trained
urban/racing diffusion policy, an A2RL race, or public-road validation. The task still
brakes at reference completion and on cancellation; it has no traffic-aware return,
continuation or recovery maneuver. These limitations are deliberately exposed by
the faster rear vehicle. See the [recorded results](validation/moving-stress-20261205.md).
