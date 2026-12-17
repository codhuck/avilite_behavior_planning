# Bypass admission and the cost of waiting

13 December 2026, branch `research/diffusion-planning`. The optional
[admission check](../rule-behavior.md#checking-a-waiting-area-before-entry)
asks where the car could stop if a bypass were interrupted. The application
marks the original lane as a waiting area. At each sampled stop the car needs
either room there or a clear route back. The controller still checks a return
again at execution time. Both versions use the same speed preparation.

## CARLA

Each row uses a separate reset for each version in CARLA 0.9.16. Times start
at the decision point, 1.5 s into the simulation. Successful cases include
another 5 s of observation after arrival, excluded from the time shown.

| Condition | Previous | With admission |
| --- | --- | --- |
| Oncoming vehicle accelerates at 7 s | Contact at 30.60 s | Finished in 45.80 s |
| Oncoming vehicle brakes at 13 s | Finished in 45.70 s | Finished in 45.80 s |
| Pedestrian enters at 7 s, 0.8 m/s | Finished in 65.65 s | Finished in 45.95 s |
| Pedestrian enters at 12 s, 1.6 m/s | Contact at 11.20 s | Finished in 45.95 s |

The previous version completed two of the four cases without contact. With
admission enabled the car completed all four by staying in its lane. In both
previous failures it had already chosen to wait at 1.90 s of simulation time,
before the speed change or pedestrian appearance. The pedestrian was first
observed later. These runs do not demonstrate prediction of unseen pedestrians
or successful recovery from an already blocked opposing lane.

The test used a dedicated flat road, CARLA ego physics, scripted kinematic
traffic and simulator observations. Geometric overlaps count even if the
collision sensor reports no event. Each configuration ran once per case.

## BasicSim

| Grid | Previous | With admission | Bypass requests crossing the lane boundary |
| --- | --- | --- | --- |
| 20 regression conditions | 40/40 | 40/40 | 8 of 20 → 0 of 20 |
| 8 dynamic conditions | 14/16 | 16/16 | 8 of 8 → 0 of 8 |

Each condition has two initial decisions and two identical runs per decision.
The 112 runs with admission yield 56 distinct condition–decision pairs. All
repeat checks passed. Comparisons use the archived speed-prepared baseline
with matching observable inputs. Entry was measured by the vehicle center
crossing y = 2.1 m. Both late pedestrian cases finished without contact.

The mean completion-time changes on pairs successful in both versions were
−0.26 s over 40 regression pairs and −4.40 s over 14 dynamic pairs. Both
medians were zero. The largest regression slowdown was 5.15 s. In every
condition a guarded bypass request finished at the same time as waiting.
These data provide no preference signal for learning when to bypass.

## Additional controls

On an empty closed course where the full roadway permits waiting, one explicit
detour request led to a completed bypass in 32.70 s. The original test driver
kept requesting the maneuver after completion and timed out. The corrected
driver issues a single request. Both traces are retained.

A separate BasicSim probe exposed a missed opportunity. A bus stayed until
65 s and an oncoming vehicle started 245 m away. With the same observable
initial state the previous version completed the bypass in 32.70 s. With
admission enabled the car waited, began following at 66.90 s and reached
39.11 m of the 80 m route at the 80 s cutoff. There was no contact. This
timeout is a failure. The check can reject a useful bypass even when the
realized traffic would have allowed it. This probe is outside the fixed grids.

## Evidence

The full suite passed 823 tests. An overlapping set of 111 targeted checks
passed on stock AVLite `1df512a3718d78a4d737e07178a9db03cf5d4f05`.
Local records are in `artifacts/behavior-admission-20261213/` in the parent
workspace. Eight complete BasicSim conditions survived interruption. The
remaining twenty were rerun and checked against the same source hashes.
Only the complete final eight-run CARLA series is counted.
