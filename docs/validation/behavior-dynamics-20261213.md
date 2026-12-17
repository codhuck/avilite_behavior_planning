# Cancellation speed and changing traffic

13 December 2026. Development branch: `research/diffusion-planning`.

The optional `smooth_cancellation` setting prepares a route speed that fits its
retained-steering stopping geometry. It preserves the path, terminal stop and
runtime guards. Both `GlobalPlan.velocity` and the trajectory tracker receive
the cap. The method and commands are in [rule behavior](../rule-behavior.md).

## BasicSim

The previous grid contains 20 conditions, two decisions and two exact repetitions
per decision. This produces 80 runs and 40 distinct outcomes. Initial observations,
RNG state and repeatability checks passed for all conditions.

| Measure, counting each outcome once | Before | Prepared speed |
| --- | ---: | ---: |
| Safe completion | 40/40 | 40/40 |
| All cancellation transitions | 90 | 76 |
| Cancellations above 0.1 m/s | 47 | 32 |

Mean completion-time difference was −0.30 s; median 0 s, range −6.65 to +0.95 s.
The moving-cancellation count separates braking interruptions from cancelling
an already stationary WAIT skill. This is a development regression set.

Eight additional conditions were declared before execution: opposing traffic
accelerates from 2 to 6 m/s or brakes from 5 to 1 m/s, with two start times;
pedestrians cross at two speeds and two start times. Each condition uses both
decisions, both implementations and two exact repetitions: 64 further runs.
Safe completion improved from 12/16 to 14/16 distinct outcomes. Both remaining
failures involve a pedestrian appearing close to a moving vehicle. All current
actor observations, yield activation and scripted speed changes were checked.

The same road geometry is used throughout. These are additional dynamic
conditions, not held-out maps. Event times stay in the simulator script and do
not enter the policy. Waiting for the bus was successful and faster in all eight
new conditions, so these results do not establish a benefit from learned selection.

## CARLA

CARLA 0.9.16, a dedicated test map, ego physics, kinematic NPCs and ground-truth
observations. Four declared representatives were run with each implementation,
with fresh sequential resets. These are eight runs, not identical physics forks.

| Condition | Before | Prepared speed |
| --- | --- | --- |
| Acceleration starting at 7 s | Contact | Contact |
| Braking starting at 13 s | Completed | Completed |
| Crossing at 7 s, 0.8 m/s | Completed | Completed |
| Crossing at 12 s, 1.6 m/s | Contact | Contact |

Both versions passed 2/4 scenarios. No CARLA improvement was observed. Swept-body
contacts count as failures even when the collision sensor reports no event.
Completion includes another five seconds of observation after the final stop.
Initial Docker port-forwarding timeouts were retained separately and are not
driving outcomes. The completed set used a directly exposed dedicated port 2100.

## Remaining failures

- A late pedestrian triggers yielding, but braking can leave the vehicle on the
  pedestrian's crossing line. A stop acknowledgement does not establish a safe
  waiting pose. These scripts do not make the pedestrian avoid the stopped car.
- After cancellation, the CARLA vehicle can remain in the opposing lane while
  all return connectors fail predicted-occupancy checks. The approaching vehicle
  then reaches the stopped ego. No safety checks were bypassed to force recovery.

The next change needs to address waiting/escape feasibility before entering a
conflict area, changing actor motion and visibility assumptions. The current
20% speed allowance is not a calibrated physical bound. Perception noise, long
waits, independent maps and real-vehicle validation remain untested.

## Code checks and records

The complete suite passed 813 tests. Another 96 targeted checks passed against
stock AVLite core `1df512a3718d78a4d737e07178a9db03cf5d4f05`, imported from an
isolated checkout. Counts overlap. Ruff, formatting and repository checks passed.

Local evidence is stored in the parent workspace under
`artifacts/behavior-dynamics-20261213/`: per-run manifests and telemetry,
`comparison.json`, `comparison.csv`, `sources-v2.zip`, test logs and a Russian
report. Earlier failures and the tracker-speed preparation bug found during
the first smoke test are retained. No model was trained, no GUI profile was
changed, and the dedicated CARLA server was stopped after testing.
