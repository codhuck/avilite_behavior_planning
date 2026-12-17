# Recovering a lead vehicle after a LiDAR outage

In the [blocked detour experiment](behavior-return-20261213.md), the ego car
stopped after turning. It had to yield to a vehicle on the original road.
Three seconds of missing LiDAR split that vehicle into two tracks. The
tracker eventually dropped the old ID, but the following policy still
required clearance from it. The car waited for the rest of the recording.

## How a match changes the decision

[LeadLink](../../perception/lead_link.py) watches the stopped car in the
[return trial](../../scenarios/lead_link.py). It remembers a single stable
lead on the relevant lane immediately before the outage. Empty scans alone
cannot start a match. After the outage, the new track must move forward
within the measured lane, agree with the detection and have a compatible
length and displacement. A break in frame timing, extra candidates or an
unresolved identity invalidate the match. The window ends 5.5 s after
the last observation before the outage.

The tracker can keep predicting the old vehicle while the new track settles.
During this overlap, the car can collect evidence but must still yield.
For six consecutive scans, LiDAR rays hitting the new rear must pass through
the centre and front half of the old footprint at vehicle height, on both
sides of the lane centre. Raised returns in the intervening corridor block
confirmation. A failed scan breaks the streak.

Once the old track expires and the evidence holds, the following policy
retains the new ID and drops only the obsolete obligation. Raw tracks keep
their original IDs. The current tick still has the veto. The next tick
runs the usual following checks. A route change still requires 40 occupied
frames, six consecutive clearance checks, a feasible exit and AVLite route
admission. The matching code cannot issue a motion command.

## Reproduction

This page reports the original seven pairs with a 45 s recording limit.
The [current runner](behavior-progress-20261213.md) records up to 120 s
and includes a closed-road control. The commands below request the same
24 s scheduling target. For the previous measurement, count only valid
finishes at or before 45 s in the original seven pairs. Use a new output
directory when changing the source or deadline.

Run from the plugin root with the AVLite environment and a dedicated
CARLA 0.9.16 server. The runner loads the OpenDRIVE fixture and drives the
server synchronously at 20 Hz. Keep camera rendering enabled.

```bash
python tools/check_lead_link.py --port 2290 --deadline 24 --output /tmp/avlite-lead-timed \
    --case loss-linked --case loss-original
python tools/check_lead_link.py --port 2290 --deadline 24 --output /tmp/avlite-lead-timed
python tools/audit_lead_link.py /tmp/avlite-lead-timed
python -m pytest --rootdir=.. --import-mode=importlib -q \
    tests/test_lead_link.py tests/test_fork_recovery.py tests/test_traffic_fork.py
```

The [runner](../../tools/check_lead_link.py) resumes completed cases only
if the sources and cases in the manifest match. The [audit](../../tools/audit_lead_link.py)
requires all eight pairs. It replays the tracker and both policies, checks
each saved association scan, and verifies motion and clearances using the
[return audit](../../tools/audit_fork_recovery.py). After replay it matches
the old track and every confirming observation to a unique simulator actor
within 0.5 m along and across the lane. Only the scorer uses actor labels.
The output files are `results.csv` and `audit.json`.

## Scope

This is an opt-in, low-speed CARLA experiment. Both arms can return from
a blocked detour. Only the linked arm can transfer the pending lead ID.
The fixture has two parallel lanes, one scripted lead per lane and a
known direction of travel. A different vehicle taking the same position
during an outage could look identical in an open traffic scene. The
experiment does not establish general vehicle re-identification. The
regular AVLite profiles and the earlier experiment remain unchanged.

## What happened on this fixture

In the first pair, the sensor stream lost 60 frames between 14 and 17 s.
At 18 s the old prediction expired. The new policy had accumulated 15
consecutive positive scans for track 3, which replaced track 1. Both
tracks matched the same simulator actor. The car rejoined at 19 s and
stopped at the goal at 43.70 s. The original policy was still waiting at
45 s. An exact repeat gave the same timing. On the mirrored road, the car
with association finished at 39.20 s.

A one-second outage preserved the original identity. Both cars finished
at 41.70 s without any transfer. Neither version rejoined when both roads
remained occupied. With the later obstruction and the connector, the new
version did rejoin at 19 s but still had 2.73 m to travel at 45 s. This
counts as unfinished. The 24 s deadline is unchanged.

With uninterrupted sensing, both versions finished at 41.45 s. In total
the linked version finished 5 of 7 drives and the original version 2 of 7.
Neither met the deadline in any drive. All 14 recordings passed the physical
checks. The smallest measured traffic gap was 3.80 m. All four transfers
matched the same actor before and after the outage in their respective
drives. These are paired regression cases with one intentional repeat.
