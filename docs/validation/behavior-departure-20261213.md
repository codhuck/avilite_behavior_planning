# Waiting for a possible pull-out on an S-bend

13 December 2026. The [previous check](behavior-gate-20261213.md) found two
contacts on mirrored bends. Yielding to every stationary neighbour could hold
the ego indefinitely. This follow-up changes the yield decision in an opt-in
[AVLite fixture](../../scenarios/departure_monitor.py). Installed profiles and
model weights are unchanged.

## Decision

The [monitor](../../planning/departure_monitor.py) tracks a stopped vehicle
whose heading intersects the upcoming route. The ego yields near its projected
position. Once the ego stops, 2.5 seconds of continuous observations within
10 cm and 0.05 m/s permit a provisional parked classification. A missing frame
or a gap over 300 ms resets the quiet interval. A missing track cannot clear
an existing hold. This requires persistent identities and can hold indefinitely
on permanent track loss. Motion reopens the decision. The launch time is
available only to the traffic fixture.

Before passing a stationary vehicle, the fixture tries a smooth offset of up
to 1.2 m inside the surveyed area. It checks the stopping region against the
neighbour's projected travel line and submits the path to AVLite for admission.
Both endpoints stay fixed. A late starter can reach the ego from behind if it
brakes in the crossing. During active following only, the experiment permits
continuation to the checked yielding area when the rear vehicle alone would
veto a hypothetical stop. Normal path occupancy, road limits and cancellation
checks for other actors still apply. This alternative assumes a straight rear
track at up to 2 m/s and sustained ego progress. It is a simulation heuristic.
No guarantee is made for arbitrary acceleration, turns or lost observations.

## Paired runs

The BasicSim grid has 13 configurations in each direction of the same bend.
At 3.25 m lateral offset we tested a parked car and starts at 4, 7, 9, 10.25,
10.5, 11, 12 and 15 s. Further pairs use parking and 10.85 s at 3.15 m,
and 6.25 and 11.25 s at 3.35 m. The ego reference speed is 3 m/s.
Some starts were used in development. These are diagnostic cases, not
independent estimates of traffic risk.

The original deadline remains 24 s. The earlier 35 s cutoff is reported
separately. Both policies were observed for up to 45 s, until completion
or first contact. A clean finish requires completion without a contact
or leaving the permitted area. The check uses swept footprints per 50 ms
tick and any CARLA contact events. No CARLA contact sensor events were
recorded. The reported conflicts came from swept footprints.

| Simulation and policy | Clean by 24 s | By 35 s | By 45 s | Contacts |
| --- | ---: | ---: | ---: | ---: |
| BasicSim baseline | 20/26 | 22/26 | 22/26 | 4 |
| BasicSim monitor | 4/26 | 8/26 | 26/26 | 0 |
| CARLA baseline with selective refresh | 1/3 | 2/3 | 2/3 | 1 |
| CARLA monitor with selective refresh | 0/3 | 2/3 | 3/3 | 0 |

BasicSim parked runs completed in 23.05 s with the monitor and 18.75 s
without it. The smallest observed clearance with the monitor was 0.325 m
at the 10.25 s start, below the 0.5 m planning margin. The alternative rear
check was used in 10 of 26 monitored runs. In CARLA 0.9.16 it was unused.
The 10.5 s departure was observed while the ego was still beside the other
car. The monitored run finished in 38.3 s, while baseline footprints overlapped
at 18.95 s. Two more pairs without the model reproduced this conflict in
both directions, with monitored finishes at 37.9 and 38.3 s.

With selective refresh, six BasicSim pairs matched the reference-arm traces
tick for tick. None of the 54 BasicSim or 28 CARLA model proposals executed.
The benefit in these cases comes from the behavior change. The lower rate
of on-time completion remains unresolved. CARLA uses ego physics on a test
pad with scripted neighbours and simulator observations. Camera and LiDAR
perception were outside this test.

## Reproduction

From the plugin checkout with AVLite available, choose fresh output directories.
The [runner](../../tools/check_departure_monitor.py) also accepts zero-based
partitions via `--part` and `--parts` in BasicSim. The paired suite uses both
directions and three conditions (7 s, parked, 10.5 s). CARLA uses one direction
and requires a dedicated idle server that permits map replacement.

```sh
python tools/check_departure_monitor.py --output /tmp/departure-basic
python tools/check_departure_monitor.py --suite paired --diffusion \
  --python "$DP_PYTHON" --checkpoint "$DP_CHECKPOINT" --output /tmp/departure-paired
python tools/check_departure_monitor.py --suite carla --carla-port 2290 --diffusion \
  --python "$DP_PYTHON" --checkpoint "$DP_CHECKPOINT" --output /tmp/departure-carla
```

Set DP_PYTHON to the Diffusion Planner interpreter and DP_CHECKPOINT to the
directory with args.json and model.pth. Each drive stores the actor schedule,
telemetry, behavior history and update decisions. The reference arm runs
without the model. The clock budget for selective refresh is 350 ms per
window with 12 decoder calls.
