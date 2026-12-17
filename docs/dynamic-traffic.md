# Dynamic parking traffic

This experiment extends the computation/parking task with physically moving
CARLA pedestrians and a crossing vehicle. It runs through AVLite's synchronous
executor. The ego vehicle and crossing car use CARLA physics; walkers use
`WalkerControl`. No actor is teleported during a run.

## Run

Use an exclusively owned CARLA 0.9.16 server. The command replaces its map with
a flat OpenDRIVE test pad and refuses a world containing vehicles, walkers or
sensors. It does not start or stop the server.

```bash
python tools/check_dynamic_compute_carla.py \
  --port 2010 --output logs/dynamic-traffic \
  --cases clear pedestrian crossing_vehicle mixed_occupied \
  --seeds 51 52 --parking-speed 1.2 --video
```

`--video` records the first seed of each case directly from an RGB camera during
execution. Delayed camera frames are matched to their physics-frame telemetry.
Missing frames are held, counted in `*.frames.json`, and never silently speed up
the video. These are live recordings, unlike the separate trajectory replay tool.
Recording requires FFmpeg, Pillow and a rendering-capable CARLA server.

The output directory must be new. It contains the declared actor schedules,
checkpoint and source hashes, runtime calibration, all episode traces, selected
options, yield/resume events, minimum footprint clearance and actor travel
distances. Exceptions leave `complete: false` and an error record. Development
runs and final validation must be kept in separate directories.

## Responsibility of each component

- The frozen categorical diffusion model selects the parking candidate, search
  effort, approach speed and whether to wait for computation. Occupied goals
  are rejected by the existing geometric checks.
- The worker computes the parking path. Existing handover, boundary and static
  collision checks remain active.
- `DynamicClearanceTask` consumes current tracked polygons and velocities. It
  holds motion when a constant-velocity swept footprint intersects the upcoming
  path corridor. It requires 0.5 s of continuously clear observations to resume.
  Missing or stale tracks keep the vehicle stopped. Actor schedules never enter
  this guard or the selector.
- The legacy parking speed remains unchanged by default: 0.4 m/s with the rear
  axle reference, 0.6 m/s otherwise. The experimental `cruise_speed` override is
  bounded to 1.5 m/s; terminal slowing and pose checks remain active.

The experiment uses a three-second prediction horizon and a 0.5 m footprint
margin. It checks a spatial corridor conservatively, rather than optimizing a
joint trajectory through moving traffic. A persistent obstruction can still
exhaust the task deadline. Waiting is not counted as successful completion.

## Cases and limits

`pedestrian` crosses the maneuver corridor. `crossing_vehicle` drives across
the route. `mixed_occupied` combines three walkers, a crossing car and an
occupied first bay, requiring selection of the second bay and repeated yields.
Seeds vary actor start times slightly; this is not a held-out city/map benchmark.

Positions, velocities and occupied bays are ground-truth simulator observations.
The RGB camera only records the demonstration. This does not validate detection,
occlusion handling, right-of-way interpretation or operation on public roads.
The model has not been retrained on these dynamic cases. Yielding comes from an
independent guard, not a learned interaction policy. The earlier duration model
is disabled because the changed parking speed and traffic lie outside its
validated setting. Results cannot be claimed as a diffusion-method advantage.
