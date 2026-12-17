# Resuming after a lost crossing observation

13 December 2026. This opt-in AVLite test follows the
[missing neighbour study](behavior-occlusion-20261213.md). A vehicle
crosses the S-bend near the 12 m mark. The previous study used a vehicle
pulling away along a tangent. Results from those two geometries cannot
be paired.

## Inputs and decision

[SensorCrossing](../../scenarios/sensor_crossing.py) runs the AVLite
behavior task, route skills and controller at a target of 3 m/s on an
OpenDRIVE pad. CARLA 0.9.16 supplies ego physics and localization. The
other vehicle has a scripted motion. The planner's world detection
capability is disabled. Requesting simulator detections or receiving
agent boxes in the perception callback fails the run. The scorer uses
the physical footprints separately.

The camera and ray-cast LiDAR are mounted 2.2 m above the vehicle origin.
The camera is pitched down 12 degrees with a 100 degree horizontal field
of view and 640 by 360 pixels. The 64-channel LiDAR makes a full rotation
every 50 ms. The reader checks frame numbers and timestamps before use.
Missing transport frames abort the trial. The outage trials deliberately
withhold a captured input from perception while the clock continues.

The primary observation is a binary LiDAR occupancy signal for one
crossing. The test suppresses this signal at 2.6 s. It does not simulate
a multi-object tracker. Recovery uses the raw sensor measurements without
needing that signal to return. The two LiDAR computations share the same
cloud. They are not independent sensor modalities.

The [crossing check](../../perception/crossing_evidence.py) tests a surveyed
3 by 4.6 m patch on flat ground. Each of eight cells needs at least two
ground returns. Elevated points prevent clearance. The RGB check compares
projected ground pixels with the row background on the untextured pad.
Both must report clear for 11 consecutive frames spanning 0.5 s. The
behavior task rechecks the result every 0.2 s. With less than 5.8 m to
the crossing centre, a confirmed approach can continue when the camera
loses sight of the ground. A positive LiDAR obstacle remains a veto.
The test assumes a single crossing with no new arrivals.

## Results

The runner wrote all 11 complete logs and 27 raw pairs before its shell
was interrupted. The independent audit replayed all 27 samples and checked
7,745 time steps. No swept overlap, sensor contact or permitted-area
violation was recorded. Seven missions finished. Four control runs were
still yielding at the limit. Only the empty crossing finished within 24 s.

| Scenario | First release after loss | Finish or hold |
| --- | ---: | ---: |
| Empty pad | — | 22.15 s |
| Continuous observation | — | 29.05 s |
| Lost at 2.60 s | 7.65 s | 29.05 s |
| Recovery disabled | — | Held 45 s |
| Obstacle stays | — | Held 45 s |
| Mirrored, 1.25 m/s crossing | 8.85 s | 30.25 s |
| Departure delayed to 9 s | 11.60 s | 33.05 s |
| Camera or LiDAR restored at 10 s, two runs | 10.50 s | 31.85 s each |
| Camera or LiDAR withheld, two runs | — | Held 45 s each |

In the ordinary loss run the physical footprint cleared the zone at
7.25 s. The paired sensors first indicated clear at 7.15 s. The guard
released at 7.65 s, the task switched to follow at 7.70 s and ego speed
exceeded 0.05 m/s at 8.10 s. Over all 2,009 occupied frames, RGB alone
reported clear 35 times and LiDAR 18 times. Both reported clear together
12 times. No occupied frame passed the temporal confirmation. Adjacent
frames are correlated. This is a diagnostic on a single test pad.

## Reproduction

Use a dedicated idle CARLA server with rendering enabled. The runner
generates a pad and restores the previous map on exit. Run from the plugin
checkout with AVLite and the matching CARLA Python API available.

```bash
python tools/check_sensor_crossing.py --port 2290 --output out/crossing
python tools/audit_sensor_crossing.py out/crossing
```

The [runner](../../tools/check_sensor_crossing.py) saves per-tick telemetry
and selected raw pairs, including the release frame. With the same arguments
it skips completed runs. Use a fresh directory if the manifest changes.
The [audit](../../tools/audit_sensor_crossing.py) recomputes the saved
sensor decisions and checks the clock, conflicts, actual progress and
expected holds. A hold through 45 s counts as an incomplete mission.

## Limits

These runs isolate the decision to resume at one crossing. The raw RGB
test relies on uniform road colour. The LiDAR test assumes a known flat
surface and calibrated transforms. There is no physical camera blackout,
traffic interaction, arbitrary urban scene, diffusion inference or real
vehicle trial here. The default plugin profiles are unchanged.
