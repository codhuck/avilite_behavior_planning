# Observing a possible pull-out on approach

13 December 2026. The [previous policy](behavior-departure-20261213.md)
always waited for 2.5 seconds of evidence after stopping. This experiment
starts collecting evidence on approach. It is opt-in and uses the same
3 m/s target, 24 s deadline, 35 s secondary cutoff and 45 s limit.

## Decision

The [monitor](../../planning/approach_yield.py) can count quiet observations
while moving only when a route to a yielding area has been admitted for
that neighbour. After 0.5 s of observations the [fixture](../../scenarios/approach_yield.py)
tries a path with a smooth lateral buffer of up to 0.65 m beside the parked
vehicle and the previous 1.2 m offset farther along the bend. The current
skill, controller and speed limits are retained. A rejected path leaves
the original stationary observation rule in effect.

A first sign of motion with less than one planning cycle of lead beyond the
two half-lengths and clearance triggers yielding. This prevents a delayed
stop in the crossing. When approaching the yielding area with the neighbour
behind, AVLite can continue if its ordinary route check, including stopping
clearance, passes. The earlier option to reach a checked refuge still applies
before that decision. The assumptions about straight neighbour motion at up
to 2 m/s and sustained ego progress remain in force.

An ID change transfers history only for a unique position, heading and size
match between consecutive observations no more than 300 ms apart. A missed
detection, prolonged occlusion or ambiguous pair does not qualify. Permanent
track loss during a hold remains a limitation.

## Results

The controls are archived drives from the previous experiment. The BasicSim
comparison checks the case definitions and the first 30 ticks. It includes
mirrored bends and cases used during development. The controls with contacts
terminate early, so their stop times are not directly comparable.

| BasicSim, 26 conditions | By 24 s | By 35 s | By 45 s | Contacts | Mean stopped time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original baseline | 20 | 22 | 22 | 4 | — |
| Stationary observation | 4 | 8 | 26 | 0 | 13.45 s |
| Observation on approach | 20 | 22 | 26 | 0 | 3.06 s |

Stopped time counts 50 ms ticks below 0.05 m/s. The minimum swept clearance
rose from 0.325 to 1.344 m compared with stationary observation. For a start
at 10.25 s and offset of 3.25 m the new policy finished in 19.5 s with
1.442 m clearance. The 7 s departure took 35.85 s, up from 35.2 s.

A separate 60-run grid varied side, offset and start time near the decision
boundaries. All 60 finished without footprint overlap or leaving the area.
Only 18 met the deadline. Minimum clearance was 0.601 m. During development
the initial policy had contacts at 5.8 and 5.85 s. After the lead check,
both directions at 5.85 s also finished with 0.701 m clearance in two extra
runs. Eight paired ID changes preserved the action, pose, speed and gap at
every tick. These runs do not simulate a complete disappearance.

| CARLA 0.9.16 with selective refresh | Stationary observation | On approach |
| --- | ---: | ---: |
| Parked | 26.55 s | 21.80 s |
| Start at 7 s | 34.50 s | 34.55 s |
| Start at 10.5 s | 38.30 s | 39.20 s |

One CARLA drive per condition cannot establish a speed advantage. In a
diagnostic repeat, the ordinary cancellation check predicted a conflict
during the stopped dwell at 10.5 s. Starts at 11.5 and 12.5 s both cleared
the check and finished in 21.8 s. Six additional CARLA drives with starts
at 5.85, 10.25 and 10.5 s on both sides completed without contact. No
camera or LiDAR inference was used. The ego used CARLA dynamics and
neighbours followed scripts. Scoring stops at the end of each drive.

None of the 30 BasicSim or 15 CARLA diffusion proposals executed. BasicSim
traces with the worker matched the corresponding six runs without it.
The measured change is attributable to the combined behavior and path
changes. Their individual effects have not been isolated.

## Reproduce

Use the [previous environment](behavior-departure-20261213.md) and a
fresh output directory for each invocation. Omitting the approach flag
in the basic suite runs the original two controls. The boundary suite runs
the new policy alone. The identity suite runs both members of each pair.

```sh
python tools/check_departure_monitor.py --approach --output /tmp/approach-main
python tools/check_departure_monitor.py --suite boundary --output /tmp/approach-boundary
python tools/check_departure_monitor.py --suite identity --output /tmp/approach-identity
python tools/check_departure_monitor.py --suite paired --approach --diffusion \
  --python "$DP_PYTHON" --checkpoint "$DP_CHECKPOINT" --output /tmp/approach-paired
python tools/check_departure_monitor.py --suite carla --approach --carla-port 2290 --diffusion \
  --python "$DP_PYTHON" --checkpoint "$DP_CHECKPOINT" --output /tmp/approach-carla
```
