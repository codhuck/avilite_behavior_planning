# Town10 speed control comparison

## Original comparison before shift compensation

AVLite 0.6.7 drove an Audi A2 in CARLA 0.9.16 on Town10HD_Opt. Each row
pairs two runs at seed 821 with a requested cruise speed of 8 m/s. Both
used the same scenario layout, NPC blueprints, physical map and plugin
source fingerprint. The traffic responded to ego in each run. Observations
came from simulator state. The server ran without rendering.

| Case | Baseline time (s) | Urban time (s) | Baseline peak braking (m/s²) | Urban peak braking (m/s²) |
| --- | ---: | ---: | ---: | ---: |
| Queue at junction | 150.5 | 153.8 | 4.459 | **4.545** |
| Stopped bus | 156.2 | 158.3 | 4.285 | 4.336 |
| Pedestrian group | 68.7 | 75.5 | 3.893 | 3.368 |
| Signal and observation dropout | 68.7 | 76.1 | 3.893 | 3.523 |
| Occluded crossing | 76.2 | 78.0 | 3.893 | 3.372 |
| Junction crossflow | 67.8 | 69.3 | 3.899 | 3.368 |

All 12 runs reached the goal. Six baseline runs and five urban runs met
all criteria. Neither profile recorded ego contacts, occupied crossing
entries, red-light entries or stop sign violations. In the occluded case
the background sensors logged 64 baseline and 71 urban walker-to-walker
callbacks, all with zero impulse.

The urban queue run exceeded the 4.5 m/s² braking limit at 67.7 s while
yielding at the occupied crossing on the diversion. The command was
−4 m/s² and the gear changed from third to second over the measurement
interval. The trace alone cannot isolate the contribution of the downshift.
Keep the baseline as the default. Urban reduced peak braking in four
cases and took longer in all six. Each comparison covers one seed.

## Audi A2 downshift follow-up

An isolated test on the same map varied the gear while holding the
starting speed and brake input fixed. At 2.392 m/s, after one tick with
0.342 brake, a 0.35 brake input gave 2.272 m/s² in third gear and
4.137 m/s² when shifting into second. A repeat with 0.22 brake on the
shift tick gave 3.645 m/s².

The tracker now reserves part of the 4 m/s² braking budget for engine
drag on the 3-to-2 shift at 10 Hz. The calibration uses 1.25 times the
speed in m/s for the drag contribution and 4 m/s² per unit of brake input.
These are approximate values for this simulator vehicle near the shift
speed. The tracker only reduces the pedal when the ordinary calculation
would exceed the budget. The planner and evaluation limits are unchanged.

In the Urban queue run at 67.7 s, the requested acceleration stayed at
−4 m/s². Brake input fell from 0.351 to 0.226 and measured deceleration
fell from 4.545 to 4.070 m/s². From 67.5 s to the first speed sample
below 0.1 m/s, the vehicle travelled 1.73 m compared with 1.88 m before
the change. Total route time increased from 153.8 to 155.1 s.

Replaying the original 11,991 speed and acceleration command samples through
both trackers changed four pedal inputs, one per profile on the queue and bus
routes. All four occurred on a 3-to-2 shift. The other pedal and gear outputs
matched. This replay isolates the tracker from the rest of the simulation.

All 12 closed-loop reruns at seed 821 passed the original criteria. The
peak measured decelerations in m/s² were:

| Case | Baseline | Urban |
| --- | ---: | ---: |
| Queue at junction | 4.070 | 4.070 |
| Stopped bus | 4.018 | 4.016 |
| Pedestrian group | 3.893 | 3.518 |
| Signal and observation dropout | 3.893 | 3.310 |
| Occluded crossing | 3.893 | 3.372 |
| Junction crossflow | 3.899 | 3.368 |

Traffic timing varied across runs, including on routes where the original
command replay showed no pedal changes. Avoid attributing all differences
in the table to the compensation.

## Additional queue layouts

The Urban profile also ran with seeds 822 and 823. Each row keeps the same
starting layout across the original tracker, the brake correction alone
and the brake correction with the revised approach check. Values are peak
measured deceleration in m/s².

| Seed | Original | Brake only | Both changes |
| --- | ---: | ---: | ---: |
| 821 | 4.545 | 4.070 | 4.070 |
| 822 | 18.124 (impact) | 18.124 (impact) | 4.112 |
| 823 | 4.569 | 4.101 | 4.101 |

On seed 822, a vehicle turning across the approach struck ego at 19.2 s.
The original merge check ignored heading differences greater than 30°.
The impact occurred in third gear. Its deceleration is not a measure of
brake performance.

On an installed diversion the revised check projects the approaching
vehicle's footprint into ego's frame. When the projected footprint can
enter the corridor within two seconds, the check limits closing speed.
It uses observed motion, without access to the Traffic Manager route.
At 19.2 s the two footprints were 4.84 m apart in the revised run.
The minimum clearance over that entire run was 1.71 m. All three final
queue runs reached the destination and passed the original checks.

Across both profiles at seed 821 and the two additional Urban layouts,
11 of 14 runs met all checks before the changes, 13 of 14 with brake
compensation alone and 14 of 14 after both changes. The final set had no
ego contacts, occupied crossing entries, red-light entries or stop sign
violations. The largest measured deceleration was 4.112 m/s². The three
versions used the same 4.5 m/s² threshold. These runs cover one CARLA map
using simulator observations.

## Reproduction

Use the [Town10 CARLA setup](../urban-town.md#carla) and fresh output paths.
Before the fix, the queue run with the urban profile returned exit code 1
for the failed criterion. Inspect each summary even when the route completes.

```bash
for profile in baseline urban; do
  run_case() {
    local scene="$1"
    shift
    python tools/check_urban_town.py --backend carla --port 2290 \
      --control-profile "$profile" --cases "$scene" --seeds 821 --speeds 8 \
      --output "../logs/town10-821-$scene-$profile" "$@"
  }
  run_case stopped_bus --upstream --walkers staggered --free-traffic
  run_case crosswalk_crowd
  run_case signal_and_dropout
  run_case occluded_crosswalk
  run_case junction_crossflow
  run_case queue_spillback --upstream --walkers together --free-traffic
done

python tools/check_urban_town.py --backend carla --port 2290 \
  --control-profile urban --cases queue_spillback --seeds 822 823 --speeds 8 \
  --upstream --walkers together --free-traffic --output ../logs/town10-extra-queue
```

The original runs alternated which controller went first. Results may
vary with simulator timing. Check `carla_verified`, `complete` and
`sources_unchanged` before comparing the two profiles.
