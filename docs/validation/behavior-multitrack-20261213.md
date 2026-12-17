# Tracking traffic through an occlusion on the S-bend

13 December 2026. This opt-in AVLite experiment extends the
[RGB and LiDAR crossing](behavior-sensors-20261213.md) to several vehicles.
It also reuses the bend and the 10.5 s tangent departure from the
[late pull-out experiment](behavior-occlusion-20261213.md), with a second
moving vehicle. The control here uses the crossing patch in both layouts.
The earlier rolling policy had access to simulated object tracks and is
outside this comparison.

## What the task can see

CARLA 0.9.16 simulates the ego vehicle and provides synchronized RGB and
LiDAR at 20 Hz. AVLite receives localization and uses the sensor rig's
calibrated poses. The other vehicles are kinematic. Their positions
and IDs are available to the scoring code. The perception callback rejects
populated actor lists and the simulator detection API is disabled.

The [detector](../../perception/crossing_tracks.py) transforms elevated
returns into a surveyed lane frame. It splits points along the lane,
uses a rear-face estimate on the longitudinal approach and a 10 m length
prior for a tall bus seen end-on. The camera checks the road patch. It
does not supply identity or speed. The tracker associates detections
one-to-one within lanes with a gated assignment and estimates position
and speed with a Kalman filter. It predicts through missing observations
for up to 4 s after three hits. New detections can veto movement immediately.

In [the trial](../../scenarios/multi_crossing.py), a three-second transverse
prediction tests whether a vehicle may enter the conflict strip. On the
inside tangent, a separate following rule checks the head start against the
remaining travel time at 3 m/s. Before commitment both policies require 11
clear sensor pairs. Within 5.8 m the camera can lose the patch. LiDAR
occupancy can still stop either policy. The tracking policy also accepts
a veto from a predicted conflict after commitment. The control computes
tracks for logging only. Both use the same AVLite follow and yield skills.

## Results on the development pad

| Case | Patch only | With tracking | Minimum tracked gap |
| --- | ---: | ---: | ---: |
| Moving car behind bus | 28.25 s | 32.05 s | 5.876 m |
| Late re-entry | Overlap at 12.30 s | 33.95 s | 0.795 m |
| Tangent pull-out | 22.15 s | 40.80 s | 7.136 m |
| Early re-entry | 32.95 s | 33.95 s | 5.938 m |
| Three vehicles | 30.25 s | 30.65 s | 3.089 m |
| Stationary car behind bus | Overlap at 13.30 s | Yield at 45 s | 7.073 m |
| Empty road | 22.15 s | 21.95 s | — |

In the seven matched pairs, tracking finished six drives and held one.
The patch alone finished five. Both overlaps were geometric. The collision
sensor reported no events before termination. Only one tracked drive and
two controls finished by 24 s. The pull-out took 18.65 s longer with tracking.

On late re-entry, the task had already committed. The tracker vetoed motion
at 11.20 s. Cancellation began at 11.25 s and speed fell below 0.05 m/s at
11.60 s. The patch first registered LiDAR occupancy at 11.85 s. The ego
restarted above 0.2 m/s at 15.90 s. Times refer to the end of each step.

Three additional mirrored runs with tracking finished without overlap.
Across the two tracked bus passes the moving car kept its ID through gaps
of 3.45 and 3.40 s. A stationary car hidden for 4.15 s received a new ID.
The bus still prevented a release during that gap. Across ten tracked runs,
12,927 of 12,971 actor positions matched, including predictions. There was
one ID change. The audit replayed 10,130 steps across all 17 drives and
reprocessed 12 saved RGB and LiDAR pairs. Development runs used to adjust
the handling of partial views are excluded from these figures.

## Reproduction

From the plugin checkout, use an idle CARLA server with rendering enabled.
The runner replaces its world with a flat OpenDRIVE test surface and restores
the previous map on exit. Use a dedicated instance. The full suite writes
one directory per case and can resume with the same manifest.

```bash
python tools/check_multi_crossing.py --port 2290 --output /tmp/traffic-trials
python tools/audit_multi_crossing.py /tmp/traffic-trials
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_crossing_tracks.py
```

The audit compares the scripted participants at every common tick in a
pair. It checks timestamps and source hashes, replays every logged cluster
list through the tracker and guard, and recomputes detections and patch
evidence on selected raw pairs. It matches estimates with at least three
hits to recorded centres in the same lane within 2 m, including predicted
positions during gaps. A switch means the matched ID changed for the same
actor. The gap uses swept footprints over a 50 ms step. A run stops at a
swept overlap or a simulator collision event, whichever comes first.

## Scope

This is a development set on one surface. It assumes a known lane layout,
known directions of travel, an untextured road, short occlusions and specific
vehicle dimensions. Prediction can be wrong when an unseen target changes
speed. Track expiry cannot certify that a hidden lane is empty. These runs
do not validate unrestricted urban driving or physical vehicle deployment.
The learned motion correction is disabled throughout.
