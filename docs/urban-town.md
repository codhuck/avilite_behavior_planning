# Town10 urban scenarios

See the [paired speed control runs](validation/urban-control-20261217.md) for
the baseline and urban profiles, the Audi braking correction and the
turning traffic regression on CARLA 0.9.16.

See the [shared entrance tests](validation/urban-early-detour-20261214.md) for early diversion and blocked missions.
See the [Town10 junction and detour tests](validation/urban-detour-20261214.md) for the current checks.
See the [CARLA run report](validation/urban-carla-20261206.md) for recorded
physical runs and their failures.
The [development follow-up](validation/urban-development-20261206.md) records
the subsequent control and participant-policy changes, including regressions.

These fixtures exercise the native AVLite road planning stack on the
`Town10HD_Opt` OpenDRIVE map. The default backend uses BasicSim vehicle motion
and scripted observations. `--backend carla` runs the packaged Town10 map with
physical ego/traffic vehicles and walkers. Both use simulator-state observations,
not camera detection. Neither selects the research diffusion policy.
The separate [urban recourse experiment](urban-recourse.md) adds a learned
route choice before a junction; it does not change these six baseline fixtures.

The 155 m reference route contains turns, five mapped crossings, a STOP sign
and a traffic signal. Background vehicles follow directed lane-network edges,
including junction connections. Positive OpenDRIVE lanes are reversed before
sampling. Their paths extend beyond the episode horizon, so a vehicle does not
stop merely because it reaches the end of one lane segment.

| Case | Additional conditions |
| --- | --- |
| `junction_crossflow` | Ten nearby moving vehicles on connected lane routes, including routes intersecting ego's route |
| `crosswalk_crowd` | Five pedestrians cross at staggered times and different walking speeds |
| `occluded_crosswalk` | A parked van and a synthetic visibility gate: the crossing is unknown until ego comes within 18 m |
| `stopped_bus` | A stationary 7 m bus blocks the reference lane |
| `queue_spillback` | Four stationary cars queue across the approach to the junction |
| `signal_and_dropout` | The pedestrian group, changing signal phases and a two-second observation dropout |

Traffic spawns overlapping a scenario fixture are removed; at least six
background vehicles must remain. Other initial actor overlaps are rejected.
The bus and queue are intentionally persistent obstructions. A planner that
stops safely behind them still fails mission completion; these cases expose
the need for waiting, rerouting or a verified passing maneuver.

## Run

From the plugin checkout, in the AVLite Python environment:

```bash
python tools/check_urban_town.py \
  --map ../avlite/data/Town10HD_Opt.xodr \
  --seeds 301 302 --speeds 10 \
  --output ../logs/urban-town-new

python tools/plot_urban_town.py \
  --input ../logs/urban-town-new \
  --output ../logs/urban-town-new/overview
```

Use a new output directory for each run. `--cases` accepts one or more names
from the table. `--prepare-only` writes the resolved inputs without executing
them. Speeds are in m/s and are limited to 10 m/s (36 km/h) by the shared
road-scenario schema. This is the requested cruise speed, not a guarantee
of achieved speed: crossings, turns, obstacles and stopping rules reduce it.

The execution command exits with 1 when any run fails its criteria, and 2 if
the source fingerprint changes during the matrix. A completed matrix and a
successful driving test are different outcomes. Read `summary.json`.

## CARLA

Use a dedicated idle CARLA 0.9.16 server with `Town10HD_Opt` installed. The runner
rejects existing vehicles, walkers or sensors rather than destroying someone
else's simulation. Run a small batch at a time:

```bash
python tools/check_urban_town.py --backend carla --record \
  --cases junction_crossflow crosswalk_crowd --seeds 301 --speeds 10 \
  --output ../logs/urban-carla-new
```

`--record` saves a 960×540 chase-camera video in each case directory. The camera
does not supply planning observations. CARLA GPU cameras can lag simulation
frames; recording consumes the ordered frames without pretending they are
current-frame detections. Without recording, no-rendering mode is enabled.

To compare speed control on the same layout, run each profile in a separate
output directory on the same idle server. For example, with CARLA on port 2290:

```bash
for profile in baseline urban; do
  python tools/check_urban_town.py --backend carla --port 2290 \
    --control-profile "$profile" --cases crosswalk_crowd --seeds 821 --speeds 8 \
    --output "../logs/crowd-821-$profile"
done
```

`baseline` keeps the original Town10 controller and configured stop envelope.
`urban` plans stops at 1 m/s² and limits increases in commanded acceleration
to 2.5 m/s³. Both profiles use the same Audi pedal tracker, braking authority
and evaluation thresholds. Compare `control_profile`, `controller_class` and
`stop_deceleration_mps2` in each run's `result.json`. The case ID identifies
the scenario, so keep the profile alongside it. A common seed matches the
initial layout. Traffic can respond differently to the two ego vehicles.

AVLite commands ego throttle/brake/steering through a physical vehicle bridge.
The Audi A2 bridge uses acceleration feedback instead of treating a 3 m/s²
request as full throttle. First gear is engaged while held at startup, avoiding
neutral rev-up before launch. The Audi tracker selects gears explicitly to
reduce sudden engine braking as the car slows. The urban controller requests
at most 1.4 m/s² acceleration and 4 m/s² deceleration. On the 100 ms step
that changes from third to second, the Audi tracker accounts for engine
braking when setting the brake pedal. Both profiles use this correction.
The original pedal calculation resumes on the next step. The audit still
measures actual motion and can fail the run. Pedal gains are vehicle-specific.
The Town10 CARLA runner enables `profile_clear_crossings` for its session and
restores the prior value on exit. With a fresh, explicitly clear crossing and
a cruise decision, the approach speed tapers from at most 4.5 m/s to the
configured crossing limit (2 m/s). The target is reached two metres before
the buffered stopping point. The nearest crossing constrains the velocity
profile even if another clear crossing is also visible. Occupied or unknown
crossings still require a yield. Other profiles retain the original uniform
limit unless explicitly enabled.

The trace includes acceleration requests and measurements, pedals, steering
and target speed. Measured velocities are never clipped for scoring.

Traffic Manager follows the resolved lane paths, with lane changes disabled,
a fixed random seed and a 3 m following-distance setting. Unlike the BasicSim
actors, this traffic reacts to other vehicles and signals. Walkers receive
physical walking commands toward the far end of their crossing path. Bus,
van and queue vehicles remain stationary. Actors are never teleported during
an episode. Blueprint dimensions are read from CARLA, so this is a transfer
experiment, not a bit-identical dynamics comparison with BasicSim.

Mapped traffic lights are matched by OpenDRIVE ID. The physical lights follow
the scenario timetable; observations read the corresponding actors' actual
states. Other lights are held green during the fixture. Previous light states,
world settings and weather are restored, and only owned actors are removed.
The measured actor history remains separate from delayed or missing observations.

Background vehicles have a fixture-level pedestrian guard: current position
and velocity predict conflicts over four seconds, followed by braking and an
0.8 s clear interval before resuming the route. Walkers pause before an occupied
immediate path segment instead of being commanded through a stationary car.
When a stationary vehicle cuts off a walker's original path, the walker can
follow the crossing axis to a separate exit on the far side. The immediate
path check still applies at every step. This is a change to the simulated
pedestrians, independent of ego's controller.

At a STOP just before a busy crossing, a stopped ego waits upstream if
another vehicle is stationary next to the crossing. The hold ends on fresh
evidence that the crossing is empty. See `junction_hold` in the trace.
Neither guard reads future actor start times. This changes the background
policy relative to the original runs and must be reported in comparisons.
It can still deadlock; it is not a calibrated model of human road behavior.

The independent footprint audit remains active. A native CARLA collision-sensor
event also fails the run, including contact with a static object absent from the
scripted actor list. Lost actors or invalid physical dimensions abort the run.

Collision sensors also identify background participants and impulses. Aborted
runs retain these records under `diagnostics` in `result.json`. Dynamic
background contacts above 0.1 impulse fail a completed run; zero-impulse events
remain in the raw log. Encoding errors do not skip traffic-manager or signal
cleanup.

The frame's `route_blockage` distinguishes `clear`, `unknown`, `waiting` and
`reroute_required`. A stationary vehicle on the reference path must persist
for five seconds while ego is stopped and observations are fresh. Dropout
resets this dwell. In the bus and queue fixtures, the runner prepares a second
lane route to the same endpoint by excluding the first turn. The coordinator
can install it once, upstream of the shared STOP. It requires a fresh matching
obstacle, a stationary ego, and 0.5 s of clear observations on the alternate
approach through 24 m past the sign. Both the original and alternate paths
exclude lane changes. If the same stationary vehicle blocks both exits and
ego has already passed the previous fork, the mission ends with
`mission_status=blocked_common_access`. The runner counts this as a failure.
Inspect `active_route` and `mission_blocked` in the trace and `detour_events`
in the result.

### Divert before entering the blocked approach

```bash
python tools/check_urban_town.py --backend carla --upstream \
  --cases stopped_bus queue_spillback --seeds 417 --speeds 10 \
  --output ../logs/urban-before-fork
```

Add `--free-traffic` with a different output directory to let Traffic Manager
choose routes and lane changes. Use `--upstream` only with these two cases.
The test moves ego back one junction and extends the time budget from 90 to
180 seconds. The original traffic spawns, obstruction and destination stay
in place. Compare the two starting positions separately.

The map supplies a third lane path that avoids the shared entrance and its
downstream continuation. A stationary vehicle within 65 m must overlap both
exit corridors for five seconds. An observation gap over 0.3 s, a moving
obstruction or a change of location over 1 m resets confirmation. Ego waits
before the fork and checks the first 24 m past it for another 0.5 s. The
coordinator installs the diversion only while stationary. Look for
`active_route=upstream` after the `installed` event. The audit follows the
signs and signals on that route.

After a switch, the Town10 adapter limits closing speed on slower vehicles
ahead in the same or adjacent lane. The trace records `control.merge_limit`
in m/s. Obstacle positions and headings come from delayed simulator states.
The test does not model occlusion of the shared entrance.

In runs longer than 90 s, the adapter briefly holds the brakes of background
cars stationary for a minute and re-enrols them with Traffic Manager. This
keeps the same actors and collision sensors in the scene. The result records
`idle_hold` and `resume` under `traffic_guard_events`. A lost actor still
invalidates the run.

For a separate positive control use:

```bash
python tools/check_urban_town.py --backend carla --clear-branch \
  --cases stopped_bus queue_spillback --seeds 417 --speeds 10 \
  --output ../logs/urban-open-branch
```

This moves the first blocker from 45 to 55 m along the route, excludes
background spawns within 22 m of the target crossing and allows 180 s for the
longer trip. Do not count these two cases as passes on the original fixtures.

Each case directory contains `scenario.json`, `route.json`, and `layout.json`
with every actor's resolved path, the crossing polygons and regulatory positions.
The `run/` directory contains map/route copies, the source and input manifest,
`trace.jsonl`, `result.json` and a short report. Keep `layout.json` with the run:
the generic straight-road replay command cannot reconstruct this adapter.

## What is measured

The runner constructs `PlanningSyncExecuter`, `PlanningCoordinatorTask`,
`HDMapLaneFollowingPlanner`, `HDMapBehaviorPlanner`, `ReferencePathPlanner`,
`HDMapRuleVelocityPlanner` and `BehaviorStanleyController`. Every tick goes
through the native AVLite perception/planning/control execution path.

The independent audit measures ego contacts, occupied-crossing entries,
red-light entries, STOP dwell, time outside the drivable area, progress,
waiting, acceleration and braking. Completion requires reaching the endpoint
and stopping. The motion limits are 3 m/s² acceleration and 4.5 m/s² braking;
they are not relaxed for emergency braking or to make results pass.

## Limits

- BasicSim actors follow scripted kinematics. They do not negotiate priority, respond
  to ego, or obey signals automatically. Background-to-background interactions
  are not a validated traffic simulation.
- The occlusion case is a distance-based observation test, not ray casting or
  an image-based detector. Unknown occupancy must not be treated as clear.
- The dropout removes observations, not the actual world actors.
- The drivable mask is a union of lane-centerline buffers. Geometric contact
  auditing uses sampled 2D footprints; the CARLA backend also records a native
  collision sensor. Traffic Manager behavior is a different actor policy from
  BasicSim and must be reported separately.
- These runs validate scene generation and the existing road baseline. They
  cannot establish a benefit from diffusion or real-vehicle readiness.

CARLA requires a working GPU server. The dedicated adapter is
`scenarios/urban_carla.py`; the straight-road CARLA adapter generates a different
road and does not reproduce these junctions.

## Matched pedestrian trials on the upstream route

Start CARLA with Town10HD_Opt and use one directory per condition. This
example fixes the initial traffic and the vehicle controller across runs.

```bash
for mode in curb together staggered; do
  python tools/check_urban_town.py --backend carla --port 2290 \
    --upstream --free-traffic --walkers "$mode" --speeds 10 \
    --cases stopped_bus queue_spillback --seeds 821 934 \
    --output "../logs/walkers-$mode"
done
```

Each scene starts with three walkers on the same sidewalk at crossing 1139.
The fixture starts its clock when ego comes within 20 m of the crossing.
In `curb` everyone stays on the sidewalk. In `together` all three start
walking at the trigger. In `staggered` they start at offsets of 0, 2 and
4 seconds. These offsets replace absolute pedestrian start times only in
this trial. The target speed is 1.3 m/s. Walkers can wait for a vehicle.
The ego planner sees the delayed observations, without the trial clock.

The runner records the trigger under `crossing_trigger_s`. Check
`walker_events`, `traffic_guard_events` and the actual footprints in
`run/trace.jsonl`. Traffic Manager cars yield to walkers on the crossing
ahead and receive a confirmed brake command at each held tick. This
background policy can change traffic after the trigger. Compare time
from trigger to crossing entry within a matched case and seed. Check the
total stopped time separately. The 35 s limit includes waiting at a
crossing even when yielding is the correct response.
