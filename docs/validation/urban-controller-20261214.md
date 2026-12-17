# Longitudinal control at crossing 1139

This experiment measures the effect of changing the positive acceleration
request in an AVLite closed loop with CARLA Audi A2 physics. It uses the
[previous 12 pedestrian runs](urban-crossing-20261214.md) as fixed input.
Ordinary Traffic Manager reruns can react to ego even with the same seed.

## Reproduction

Use a dedicated idle CARLA 0.9.16 server with Town10HD_Opt. From the plugin
root, point the first argument to the prior experiment's final folder. Each
case needs the layout, result, run manifest, assets and original JSONL trace.

```bash
INPUT=../artifacts/behavior-crossing-20261214/final
python tools/check_controller_pair.py "$INPUT" /tmp/avlite-check-input --prepare-only
python tools/check_controller_pair.py "$INPUT" /tmp/avlite-controller-results --port 2290
```

The tool alternates order across cases. A rerun using the same output
directory checks source identity and existing trace hashes. An interrupted
trial needs inspection and a separate destination. Keep failed runs.

## Design

Only ego is simulated physically. Each observation of a vehicle or walker
comes from the corresponding tick of the source recording. The planner
receives those observations through its normal delay. Walkers do not
reschedule their departure in response to ego. The scene uses the same
traffic signal schedule. NPC contact is checked geometrically at 25 ms
spacing using interpolated oriented boxes. The native ego collision
sensor covers physical objects in the world.

Both arms run from the original start. The recorded 20 m approach tick
marks the start of the intervention. The comparison requires identical ego
history up to that tick. The baseline uses BehaviorStanleyController and
TownAudiTracker. In the other arm, positive demand may rise by at most
0.1 m/s² per 100 ms from the previous nonnegative command. Negative commands
pass immediately. This limits the command, not the measured vehicle jerk.
The other limits and the steering law stay unchanged. Closed-loop feedback
can change downstream planner decisions.

Use the first intersection of the ego footprint and crossing polygon for
entry. The horizon ends 32 s after the trigger. Keep the original violation,
acceleration and dwell limits. Completion of the whole 465 m route is outside
the measurement window. Check entry separately, since the scenario runner's
window criteria alone cannot establish it.

For the restart breakdown, count from the last occupied sample. The
perception marker uses a 1.5 m buffer beyond the crossing. A command stored
in row i+1 acts over the interval starting at i. Mark motion at the first of
three consecutive speed samples above 0.1 m/s after positive demand.
Compute longitudinal jerk from second differences of speed at 10 Hz.
All differences are within pairs. The 12 pairs share a single crossing
and two background seeds.

## Observations

All 24 runs reached the crossing within the window. The 11,292 paired
samples matched on traffic, signal schedules and observation timestamps.
Every baseline reproduced its original ego trajectory over the full window.
No contacts or occupied entries were recorded.

In all eight pairs with moving pedestrians, the first positive demand
followed the last occupied sample by 1.3 s in both arms. The extra
perception margin accounted for 1.1 s of this interval. Time from the
last occupied sample to entry rose from 3.6 s to 4.0–4.1 s. Across pairs,
the extra time averaged 0.39 s before sustained motion and 0.10 s after.
The first two seconds of acceleration showed lower RMS jerk in six pairs
and higher RMS jerk in two. In the four curb controls there were no stops
and entry differed by at most one sample. The production settings remain
unchanged.
