# Two-lane bypass and pedestrian trials in CARLA

The road fixture drives an Audi A2 on two surveyed straight sections of
Town03_Opt and Town05_Opt. It calls the plugin's `RuleBehaviorPolicy` and
`RecoveryGate` in a synchronous loop. A local steering and speed controller
executes the decisions in CARLA. This isolates those parts of the plugin.
The AVLite executor, the earlier fork geometry, traffic light handling,
camera fusion and Diffusion Planner are outside this experiment.

## Reproduce

Use an empty dedicated CARLA 0.9.16 server. The runner loads maps, selects
a 50 ms step and disables camera rendering. It restores the world settings
and removes its own actors. From this checkout with the AVLite dependencies
and CARLA Python client installed, run

```bash
python tools/check_city_stress.py --port 2290 --output /tmp/city
python tools/audit_city_stress.py /tmp/city
python tools/check_city_stress.py --port 2290 --cruise-bypass --output /tmp/city-fast
python tools/audit_city_stress.py /tmp/city-fast
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_city_stress.py
```

Use `--town Town05_Opt --speed 60 --seed 0 --event closure --mode lag`
to record one case. Repeating the command without filters fills in the
other cases. Each output directory belongs to one protocol and source
manifest. The audit expects the entire case set. It checks the trace hashes,
clock and packet sequence, the first second of traffic motion, scan samples,
event order, stop before re-entry and the reported scores. Only three
filtered scans near each triggered event are stored. The frame log supports
a review of the decisions, not a full replay of perception.

## What changes between drives

The 72 configurations combine two towns, 20/40/60 km/h, two starting
conditions, two events and three LiDAR channels. The two seed values select
different initial offsets, event positions, traffic speeds and walking speeds.
The original and revised versions face the same scripts. Opposing traffic
starts with 15 cars in each of two lanes at 12 m spacing. Cars leave the
fixture as they reach its ends. Adjacent traffic includes a passing vehicle
in the bypass cases. These actors follow scripted poses and do not react to
the ego vehicle. The ego uses a rolling start through the first event frame.
Thereafter CARLA applies throttle, brake and steering commands.

- A pedestrian appears near the edge of the lane and crosses at 1.35 or
  1.65 m/s. The conflict point moves farther ahead at higher speeds. Credit
  requires a yield. A full stop is optional if the pedestrian clears the lane.
- A car blocks the main lane. After the ego passes its station at a lateral
  offset above 2.9 m, a second vehicle blocks the bypass. Credit requires
  stopping and returning to the main lane. The gate needs 40 frames of
  blockage and six consistent clear-exit votes while stopped.
- The normal bypass caps the target at 9 m/s. The extra 24 cruise-speed
  probes retain 40 or 60 km/h during the bypass, start the passing car at
  station 85 m instead of 36 m and extend the second gap at 60 km/h.
  These are separate scenarios. Both measured event speeds must be within
  2 km/h of the request. The normal series applies that tolerance only
  to the first event.

The controller receives a 64-channel CARLA ray-cast scan in the road
frame, the surveyed lane geometry and ego pose and speed from the simulator.
The latter are exact odometry in this fixture. Actor labels and collision
callbacks are used for scoring. The lag arm delivers scans five frames late
throughout the drive. The loss arm omits 20 successive scans when the
pedestrian or second obstacle appears. A missing scan requires braking.
The clean arm uses the current frame.

A finish means crossing station 165 m within 0.55 m of the main lane centre
before the 60 s recording ends. The score also requires the specified event,
speed and sensor treatment, no reported contact, positive measured actor
clearance and the ego footprint inside the surveyed two-lane strip. The
strip check uses a straight rectangular envelope. It does not assess lane
markings, junction rules or comfort.

## Findings

The initial fixture misread roadside returns as a reason to yield in Town03.
In Town05, cropping a vehicle's visible face at the detection horizon could
trigger a persistent yield. The revision limits obstacle candidates to the
lane, measures the full front of a candidate and allows a stopped vehicle
to reconsider a yield after six consistent wide returns with enough room
to change lanes. Missing data breaks that sequence.

| Configuration | Initial fixture | Revised fixture |
| --- | ---: | ---: |
| Town03 pedestrian | 0/18 | 18/18 |
| Town03 bypass | 0/18 | 18/18 |
| Town05 pedestrian | 18/18 | 18/18 |
| Town05 bypass | 16/18 | 18/18 |
| All specified cases | 34/72 | 72/72 |

The denominator includes every requested configuration. In 20 original drives
the car never reached the second closure. In two other drives the rolling
speed was outside tolerance. Only 50 initial drives met the exposure checks.
Both recordings in each pair were scored, including early holds. No contacts
were recorded. These are regression cases used to develop the fixes. They
give no independent estimate for new streets or reactive traffic.

The revised series contained 32,762 simulation steps. All 36 bypass attempts
included a stopped return. Of 36 crossings, 30 included a full stop. At the
remaining six, the ego slowed and the pedestrian cleared the lane before it
arrived. Minimum measured actor clearance was 1.53 m. The smallest margin
to the two-lane boundary was 0.73 m. At the second blockage the 40 and
60 km/h cases had already slowed to approximately 32 km/h.

## Closure at cruising speed

The additional 24 cases all finished with a stopped return and no reported
contacts. The measured speeds at the second obstruction were 39.29–39.30
and 60.03 km/h. Four of the twelve faster probes passed the road edge
by less than the previous fixture's 0.50 m margin. All four used lagged
scans. The strip criterion passed in every case. The CSV reports the
stricter clearance check separately as `half_meter`.

To reproduce the follow-up, run all twelve 60 km/h cases with the steering
lookahead capped at 8 m on the bypass. This option leaves the behavior
policy and speed target unchanged.

```bash
python tools/check_city_stress.py --port 2290 --short-lookahead --output /tmp/city-short
python tools/audit_city_stress.py /tmp/city-short
```

| 60 km/h steering lookahead | Finishes | At least 0.50 m to edge | Minimum edge gap | Minimum actor gap |
| --- | ---: | ---: | ---: | ---: |
| Default, about 11 m at cruise | 12/12 | 8/12 | 0.492 m | 1.684 m |
| 8 m cap | 12/12 | 12/12 | 0.598 m | 1.656 m |

The shorter lookahead is an optional controller setting. The improvement
was measured on the same roads that exposed the problem. A change in
one clearance measure does not establish a general safety improvement.

## AVLite execution and free traffic

Use a separate output directory for the following runs. The previous sections
describe the scripted fixture. With `--tm-port`, 30 vehicles run under CARLA
Traffic Manager with no assigned routes. Some start in nearby traffic, others
at map spawn points. The ego still has a rolling start, simulator localization,
a surveyed straight road and one scripted conflict. The case index selects
the starting offset and Traffic Manager seed (417 or 418). Vehicle motion can
vary between runs, even with the same seed.

`PlanningSyncExecuter` passes the roof scan to perception. After road-frame
projection, the delivery queue applies the requested lag or dropout. The local
planner calls the same rule policy and recovery gate as the standalone fixture.
It emits a two-point lookahead and target speed in an AVLite local plan. The
controller converts that plan to pedals and steering. Each recorded step
requires one perception, planning, control and bridge call. The fixture uses
its own strategies for this road and does not enable the Town10 road rules.

From the plugin root, with a dedicated server on port 2290 and port 8290 free,
run the following commands. The higher-speed closure runs retain cruising
speed during the bypass. At 60 km/h the steering lookahead is capped at 8 m.

```bash
out=/tmp/city-live
for town in Town05_Opt Town03_Opt
do
    python tools/check_city_stress.py --tm-port 8290 --town "$town" --short-lookahead --output "$out/live60" || exit 1
    python tools/check_city_stress.py --tm-port 8290 --town "$town" --speed 40 --cruise-bypass --output "$out/live40" || exit 1
    python tools/check_city_stress.py --tm-port 8290 --town "$town" --speed 20 --event closure --output "$out/live20" || exit 1
    python tools/check_city_stress.py --tm-port 8290 --town "$town" --event crossing --output "$out/walk" || exit 1
done
python tools/audit_city_stress.py --live "$out"
```

An occupied spawn point ends the run without credit. The crossing fixture
also marks a missing walker or a walker overlapping a background car as an
environment failure. Keep these rows when reporting coverage. Count ego
collision events separately from zero footprint clearance, since an overlap
can end a trace before CARLA reports a contact. A timeout only establishes
the vehicle's position at the 60 s observation limit.

For the full road-rules stack use the independent Town10 runner. The second
command leaves route and lane selection to Traffic Manager. Both variants
retain the pedestrian guard, the scenario speed settings and simulator-state
observations. Each output path must be new. Inspect both summaries even if
a command exits with code 1 because a scenario missed its criteria.

```bash
python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 --speeds 10 --output /tmp/town10-routed
python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 --speeds 10 --free-traffic --output /tmp/town10-free
```

## Predictive review

Add `--predictive` to **each** of the four live runner commands above and
use a new output root. The audit reads the protocol from each directory.
Omitting the flag keeps the original policy. To run one case from the
two-lane experiment and its offline tests, use

```bash
python tools/check_city_stress.py --tm-port 8290 --predictive --town Town03_Opt \
    --short-lookahead --seed 1 --mode lag --output /tmp/predictive/live60
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_city_stress.py tests/test_predictive_behavior.py
```

The local planner first asks the rule tree for an action. It builds the
proposed lateral path without changing the path used by the controller.
The following steps run every 50 ms when the stream is healthy.

1. Group road-frame returns into connected cells at 0.55 m resolution.
   Match objects to extrapolated track positions by minimum total distance.
   Estimate velocity from five to nine acquisition timestamps. Changes in
   the visible width can move a stationary surface's centre, so the fit
   also checks the two visible edges. Tracks expire after 0.35 s without
   a match. Small moving clusters can be pedestrians. There are no class
   labels or actor IDs from the simulator in this calculation.
2. Project the ego along the proposed path for four seconds in lane or
   five during a lane change. Advance each track from its acquisition
   time, including scan age. Check relative swept bounds in 100 ms
   intervals. For crossing traffic and oncoming vehicles encroaching on
   the lane, also check a lateral acceleration of 2.5 m/s² for up to two
   seconds followed by constant velocity. Use the earlier conflict.
   Check static returns between the lanes during transitions. The
   existing occupancy masks still handle stationary traffic in lane.
3. A conflict can veto a proposed change or interrupt one in progress.
   Brake while retaining the previous steering path. A straight moving
   car requires five successive observations of the same track for a
   distant warning. A predicted conflict within 1.8 s, a lane change,
   or a stopped car bypasses that filter. After a veto, require five
   consecutive clear proposals before moving again. A temporary blockage
   in the bypass can clear after ten consecutive clear scans at rest.
   Persistent obstructions continue through the stopped return gate.

The log records the proposal, candidate phase and track count. A warning
also stores the responsible track and `ttc`, the start of the first
overlapping interval in seconds. A warning can precede a veto. The
`predicted_conflict` reason means the controller must brake. The audit
checks timestamps, actual commands, retained phase and release timing.
It cannot reconstruct the tracker from three saved scans.

This is an opt-in experiment in the two-lane fixture. It assumes a surveyed
straight road, simulator odometry and an approximate acceleration model.
The swept rectangles are conservative in some situations and cannot cover
all motion of an occluded or turning vehicle. Braking can reduce speed at
the next event below the protocol tolerance. Report these finishes
separately. Both the prediction and the new clearance rule are enabled by
one flag, so a comparison against the original runner measures their
combined effect.

## Returning after a pass

In predictive mode, the controller checks whether there is room to pass
the visible obstacle and complete a lane change before the 165 m finish.
If there is too little room, it follows the lead vehicle with a speed cap
based on the gap. After passing, it needs six consecutive clear scans in
the destination lane and at least 10 m beyond the observed face. A missing
packet cancels this count. A visible obstacle in the bypass keeps the
stopped recovery procedure active.

A queue can leave a car alongside the ego while both vehicles wait. Eight
consistent scans of the obstruction and adjacent traffic allow the ego to
advance straight at a target speed up to 2 m/s. This requires more than
25 m ahead and a clear corridor around the ego. The controller checks the
rear gap again before turning. A forecast veto or loss of data still
applies 0.75 brake. The 0.38 brake setting only applies to distant yields
with stopping distance in reserve. A conflict more than 2.5 seconds
away beyond both the proposed lane change and the braking horizon uses
the straight-road confirmation rule. Static returns there remain under
the lane occupancy check.

### One obstacle with fresh traffic seeds

Run the following commands against the dedicated server. They cover both
towns, two initial conditions and three sensor modes at 40 km/h. The
traffic seed is the base plus the case seed. Sensor faults start at the
first obstacle in this test. The standard double-closure test injects
them at the second obstacle.

```bash
python tools/check_city_stress.py --predictive --tm-port 8290 --single-obstacle \
    --traffic-seed-base 9417 --output /tmp/city-pass
python tools/audit_city_stress.py --live /tmp/city-pass
```

The normal pass test requires the car to clear the obstacle in the
adjacent lane and start its return while moving. A stop followed by
recovery can reach the finish and still fail that criterion.

### Occupied event locations

Use `--reserve-events` in a separate output directory to test the response
when the scripted event can be staged. The fixture leaves the event area
free at spawn and requests a stop from approaching Traffic Manager cars
until the walker clears the crossing or the second barrier appears.
The request applies only to background actors. Their names appear in
`yielding_npcs`. The planner still receives LiDAR and odometry. The audit
checks the recorded actors and rejects mixed protocols. This changes
background traffic. Report these results separately from free traffic.

### Reacquiring the scene

While approaching, a blackout resets the target speed limit to the
current speed with a 2 m/s floor. The brake remains active throughout
the blackout. After scans resume, the target limit rises by 1.5 m/s
each second until it reaches cruise speed. This bounds the requested
speed ramp, not measured acceleration.

A yield can expose a distant object behind crossing traffic. If its
observed position spans less than 0.5 m over eight consecutive scans
and it is still more than 26 m away, the car can approach straight at
a target speed of 2 m/s to get another view. The yield stays latched.
Conversely, when a moving obstacle disappears before the car has left
its initial pose, ten scans of open road can cancel the turn. This
requires a stop, less than 0.4 m of longitudinal motion from the
decision point and less than 0.15 m of lateral offset. A car already
in the next lane must use the return procedure.
