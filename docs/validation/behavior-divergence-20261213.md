# Crossing a tangent and releasing a lead vehicle

The [previous trial](behavior-reserve-20261213.md) exposed two faults on
the CARLA test pad. A parked car could disappear as the ego vehicle drew
level with it. On a bend projecting both cars onto the original
lane kept limiting the ego vehicle long after their routes had split.

## Side view

The normal transverse detector requires 3.15 m of visible vehicle length.
Viewed end-on, the camera and LiDAR rig may see only the bumper and roof.
The [supplementary measurement](../../perception/crossing_faces.py)
applies only within 2.6 m of a surveyed lane with no primary detection.
It requires 30 elevated returns on that side, including at least 20 within
45 cm of the nearest face. The face must span at least a metre and
straddle the lane centre. The position estimate uses the compact car
prior on this pad. A primary bus detection takes precedence.

The tracker remembers confirmed cars near the crossing. If a track
expires while the lane is still relevant, the crossing stays blocked.
Reassociation requires one fresh candidate in the same lane with at
least six hits and a position within 60 cm of the last observation.
This conservative rule can keep the car waiting when a lost object
moves far away. The test does not establish general object recognition.

## Ending following

[RouteFollowing](../../planning/traffic_divergence.py) starts with the
previous approach and stopping rules. It checks one admitted, freshly
observed lead moving along a known tangent. The lead can stop or move
forward at any time. Its remaining occupancy is a half-infinite strip
starting at the estimated rear minus twice the position uncertainty.
The half-width is 1.1 m.

Distance from every nominal point to the strip must exceed the ego
circumradius, 0.5 m tracking allowance, half the largest spacing between
route samples and 1 m clearance. Checking the whole line also catches a
route that curves back into the lead lane. Six consecutive confirmations
remove the following limit. Each new scan rechecks the geometry before
considering the old projected gap. Stale data, a new conflict or an
approaching lead withdraw permission. The route speed cap, finish test
and stopping checks for relevant traffic remain unchanged.

The [audit](../../tools/audit_traffic_divergence.py) checks the same
decision using recorded detections. It separately checks the continuous
line against a box swept from the nearest actual rear position during
release. Only scoring uses simulator actor centres. The model assumes
straight moving traffic on surveyed lanes. It does not predict cut-ins.

## Time budget

The earlier bound assumed following until the finish. Here we consider
the last 50 ms tick before the lead reaches 25 m on the shallow bend.
Even a lead centre at 25.5 m still overlaps the inflated route corridor
in the forward projection. Before release the nominal centre spacing
is at least 5 m. Allowing 0.5 m slack leaves the ego centre at most
20.5 m along the tangent. The audit checks this spacing, route tracking
and the absence of an earlier release in the actual recording.

The calculation considers all reachable route samples up to that position
plus the tracking and sampling allowances. It subtracts those allowances
and the 0.8 m finish tolerance from the shortest straight-line distance
to the goal. It allows instant acceleration to 3 m/s and instant stopping.
The scan precedes the control tick by 50 ms. The result is conditional
on this corridor and following order. A different route or ordering
would need a separate evaluation. The CSV also reports the first time
the measured position alone rules out arriving by 24 s at the speed cap.

## Running the comparison

Use an idle CARLA 0.9.16 server with rendering enabled. The runner
loads its own OpenDRIVE pad. From the plugin checkout run

```bash
python tools/check_traffic_divergence.py --port 2290 --output /tmp/avlite-divergence
python tools/audit_traffic_divergence.py /tmp/avlite-divergence
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_traffic_divergence.py tests/test_traffic_reserve.py tests/test_traffic_recovery.py
```

The matrix pairs the previous reserve policy with the new one on
identical scripted traffic. The first pilots included a more aggressive
gap law that caused an extra stop. The final comparison retains the
previous gap law. A pilot at 2.6 m/s was followed by a probe at 2.45 m/s
near the time threshold. Both speeds are included in the final runs.
These are exploratory controls on one pad, with one run per arm per
condition. No learned trajectory correction is active.

## Recorded results

Each policy finished 14 of 15 conditions and waited for the stationary
leader in the remaining one. The audit found no contact, overlap or
boundary violation in 19,052 ticks. It also replayed 90 RGB and LiDAR
pairs. The two side passes had 53 missing measurements over 83 ticks
with the previous policy and none over 64 ticks with the new one.
Nine releases had no subsequent longitudinal veto. In the three
late-return cases the minimum clearance changed from 3.480 to 3.479 m.

The number of finishes by 24 s rose from two to four. Both gains were
at 2.45 m/s on mirrored bends (24.05 to 23.85 s). The four original slow
leads still missed the deadline. Mean time fell from 34.61 to 33.34 s.
The optimistic bounds for those runs ranged from 24.12 to 29.62 s
given the fixed corridor, ordering and speed cap.

Two separate repeated pairs are excluded from those counts. On the
side pass the old policy took 38.70 s and the new one took 32.55 s.
On the 2.45 m/s bend they took 24.05 and 23.65 s respectively.
Repeated times varied even with matching traffic scripts.
