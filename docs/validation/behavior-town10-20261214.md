# Town10 transfer of the stopped road selector

## Two separate tests

The existing urban runner covers a STOP sign, traffic light, crossings,
a stopped bus and a queue on one 155 m route. We ran six cases at seed 417
with routed and free background traffic. The ego uses CARLA physics and
the AVLite urban stack. This test supplies scenario observations. There is
no second path for the road selector to choose.

The second test uses a separate 72 m corridor with two same-direction
lanes and a common stopping point. It loads the [previously fitted
selector](behavior-selector-20261214.md) without changing any coefficients.
The selector runs only in this experimental fixture. CARLA provides a
64-channel LiDAR scan at 20 Hz and the ego pose. AVLite runs perception,
local planning and control through the synchronous executor. Other actors
follow scripted transforms. Their positions are used for scoring, never as
decision inputs.

## Matching the alternatives

We compare following the leader with a bypass that rejoins the same lane.
The two 23 m lane changes were checked against the corridor with the same
cancellation test used at the fork. A shorter 20 m transition failed that
check. The experimental controller targets at most 2.85 m/s. A common
speed servo regulates both policies. A pilot exposed overlap with a moving
leader during the return. Both arms now check the original lane from 8 m
behind to 13 m ahead before committing to the return. Six consecutive clear
scans release the hold. This is a local, surveyed test and does not check
all junction priorities, lane markings or road rules.

Both policies decide after 16 scans at rest. We fit a line to up to twelve
rear-surface observations. The input coordinate places the last conflict
21 m before the goal as in the fork experiment. Each request includes
remaining time and distance, branch travel time and worker state. The
requested branch must pass admission again after waiting. Main-road
decisions can start immediately. The no-wait comparison recomputes a
ranking offline from the same observation and does not execute a third car.

The matrix uses free flow, a slow leader, a stationary vehicle, a pedestrian
crossing beyond that vehicle, an occupied entry, a late obstruction and a
slow leader with a pedestrian. The worker starts on scan 1 or scan 16.
Seven scripts times two preparation modes give 14 pairs. The scripts are
reused across modes. Worker time is measured on the host, while the wait
and travel times use simulation steps. This is a transfer and debugging
exercise with pilot runs on this map. The scripts are not an independent
statistical sample.

The 32 s deadline starts at the request. Continue for up to 50 s to record
late finishes. Require ten consecutive stopped frames below 0.05 m/s within
1 m longitudinally and 0.5 m laterally of the endpoint. Reject contact,
a measured footprint gap below 0.5 m, departure from the corridor or speed
above 3 m/s. These criteria differ from the urban runner's comfort and
regulatory checks. Never pool the two success rates.

## Reproduction

Use a dedicated CARLA 0.9.16 server with Town10HD_Opt loaded, no actors
and a local RPC port of 2290. Run these commands from the plugin directory
with the earlier selector JSON in MODEL. The existing urban tool can return
a failing status for a fully recorded experiment. Check both summaries for
complete, carla_verified and sources_unchanged before interpreting failures.

```bash
OUT=$(mktemp -d)
python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 \
  --speeds 10 --output "$OUT/routed"
python tools/check_urban_town.py --backend carla --port 2290 --seeds 417 \
  --speeds 10 --free-traffic --output "$OUT/free"
python tools/check_town_choice.py --port 2290 --model "$MODEL" --output "$OUT/paired"
python tools/audit_town_choice.py --model "$MODEL" --output "$OUT/paired"
python -m pytest --rootdir=.. --import-mode=importlib -q tests/test_town_choice.py
```

The audit checks the frozen model digest, frame continuity, actor scripts,
decisions replayed from logged tracks, worker readiness and recorded scores.
The compressed traces contain pose and control telemetry. They do not
include original point clouds for replaying perception.

## What transferred

Two of twelve urban controls reached the goal. All twelve exceeded the
deceleration bound. Four runs overran their stop target, two waited at an
occupied crossing, and four requested a route change with no second path.

All 28 corridor runs finished without recorded contact or footprint overlap.
Both policies met the deadline in 6 of 14 runs. The model chose the bypass
instead of following in four pairs and lost 0.10 to 0.20 seconds in each.
With a slow leader and a prepared route, the model predicted 26.55 seconds
for a bypass that took 38.90 seconds. The car spent 4.80 seconds yielding
before rejoining. The branch estimate assumes a fixed correction to the
geometric profile and does not account for occupancy at the merge.

Preparing early eliminated a mean 0.15 seconds of simulation wait across the
eight matched bypasses. Neither the deadline count nor any of the 48 eligible
rankings in the zero-wait replay changed. Four more calls had a blocked entry.
These results do not establish a time advantage from learning or preparation.
