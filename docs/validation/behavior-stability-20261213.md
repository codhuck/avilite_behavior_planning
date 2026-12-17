# Speed regulation and split bus returns

This CARLA 0.9.16 experiment follows the [track recovery
trials](behavior-recovery-20261213.md). It addresses two faults observed
after the car was allowed to move.

## Following a slower vehicle

The old limiter switched off at exactly 3 m/s. When the permissible
speed dipped just below cruise, a single update could cut throttle and
clear the entire Stanley speed integral. With less speed the gap grew,
the limiter switched off and the controller had to build up throttle
again. This produced several cycles of slowing down and catching up.

The [gap policy](../../planning/traffic_follow.py) now keeps the stopping
and following ceiling before clipping the requested speed to cruise.
The [task](../../scenarios/traffic_recovery.py) uses this ceiling to
bound acceleration continuously across the cruise threshold. Only the
current tick's contribution toward additional throttle is undone when
positive acceleration is limited. A braking intervention still clears
the integral. An existing stronger brake request takes priority. Missing
tracks and the stopping-distance veto retain their previous semantics.

## Distinguishing a split return from a second vehicle

From an oblique angle the bus can produce a dense near face and a few
separate roof returns. The detector assigns both clusters a full bus
length. In one recording, 18 returns became 17 on the next tick and
the apparent centre moved 43 cm. A second filter inferred an approaching
vehicle and triggered a stop.

[Association](../../perception/occluded_identity.py) filters the
measurements before creating tracks. In the first pass, the dense group
needed at least 100 returns and ten times the support of the sparse one.
Both had to look like buses in the same surveyed lane, with a centre
separation below 6 m. This left a split at 6.10 m and did not handle
two weak fragments from a distant bus.

The final filter checks whether the farther face lies inside the 10 m
bus body, allowing 1.6 m at the far end for the detector's cluster gap.
It uses the same density check. When the near face is weak or missing,
it also checks a bus confirmed on at least three observations and
seen within 0.2 s. This second rule applies only to groups of at most
24 returns more than 0.85 m beyond the predicted centre. Neither rule
rejects a closer obstacle on the strength of a farther measurement.
Raw detections remain in the log. The bus length and support thresholds
are specific to this rig and vehicle model.

## Reproduction

Use a dedicated idle CARLA instance with rendering enabled. The runner
loads its own OpenDRIVE surface. From the plugin checkout run

```bash
python tools/check_traffic_recovery.py --stability --port 2290 --output /tmp/avlite-stability
python tools/audit_traffic_recovery.py /tmp/avlite-stability
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_recovery.py
```

The stability comparison enables recovery in both arms. The control
uses the previous acceleration limiter and unfiltered detections.
The twelve earlier pairs are joined by two buses, two cars, a target
stopping behind a bus and a new stop-and-go queue. The audit replays
tracking, checks the command sent, and compares the scripted participants
at every common tick. It reprocesses the first recorded split in addition
to fixed camera and LiDAR samples. Scoring uses actor labels only after
the drive. Each speed loss is the sum of all downward speed changes
from lead departure until the ego reaches 30 m along the local tangent.
This measure includes intentional slowing in queues.

## Results

The paired run used the first filter and the final longitudinal limiter.
It comprised 23,397 ticks and 94 raw RGB/LiDAR pairs. Scripted actors
matched at all 11,620 common ticks. The second filter was evaluated
separately. Running the commands above now uses that filter in the
revised arm.

| Profile | Pairs | Mean cumulative speed loss, m/s | Mean time to finish, s |
| --- | ---: | ---: | ---: |
| Leader keeps moving | 4 | 2.39 → 0.58 | 36.11 → 34.78 |
| Stop and restart | 3 | 3.23 → 2.07 | 36.22 → 35.55 |
| All longitudinal drives | 7 | 2.75 → 1.22 | 36.16 → 35.11 |

Speed loss fell in all seven pairs. The reserved lead case finished
0.25 s later. Minimum longitudinal clearance fell from 4.885 to 4.860 m.
The closest encounter was late re-entry, at 0.884 and 0.712 m. Neither
arm reported contacts, swept overlaps or boundary exits. Both completed
14 of 16 drives. Both waited for the full 45 s with a stationary car and
with a car stopping behind a bus. No drive finished within 24 s.

In the paired run the first filter reduced single-bus duplicate frames
from 35 to four. Neither arm vetoed motion due to a duplicate on these
particular drives. In a separate replay of the ten earlier occlusion logs,
the unfiltered tracker produced 63 duplicate frames including seven with
a veto after commitment. The final filter produced none and retained
7,372 frames with a bus track matching the recorded centre. Replay checks
association on identical inputs and cannot measure a change in travel time.

The first filter also produced two ID switches in the two-bus drive.
Seven fresh CARLA drives with the final filter covered the four moving
targets behind buses, two buses, two cars and the hidden stop. They had
5,126 ticks, 26 saved sensor pairs, no surplus tracks on the near lane,
no ID switches and no overlaps, contacts or boundary exits. Both tracks
matched both centres on all 614 frames with two detectable buses and all
531 frames with two detectable cars. Six drives finished. The hidden car
remained in the way and the ego yielded to the 45 s limit.

These checks use a flat surface with known lanes, scripted traffic
and a single bus model. Sparse observations can still be ambiguous.
They do not establish performance on other sensors or on public roads.
