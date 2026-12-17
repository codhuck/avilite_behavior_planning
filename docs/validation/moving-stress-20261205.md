# Road-speed moving-handover stress tests

The current one-shot maneuver task is **not ready for high-speed traffic**. The
CARLA series completed 48 recorded episodes, but none passed all declared criteria.
Sixteen completed the reference and stopped without a contact flag. That is route
completion, not full success: measured stopping dynamics still exceeded the
4.5 m/s² acceleration limit.

## Protocol

- CARLA 0.9.16 vehicle physics, native AVLite `PlanningSyncExecuter`, 0.05 s outer
  steps and 0.01 s physics substeps; no RGB rendering.
- Six scenarios × two placement seeds (201, 202) × four speed targets: 14, 22, 28
  and 33 m/s (50.4, 79.2, 100.8 and 118.8 km/h). Coarse geometric search in a real
  subprocess; no injected delay and no neural selector.
- Actual initial ego speeds ranged from 13.997 to 32.664 m/s. The setup verified
  stable speed before submitting a plan. Traffic used physical controls during
  the episode; initial positions were set after drivetrain warm-up.
- Ten background cars in populated cases; four additional walkers in the crossing
  case. Search received current simulator geometry/velocity, without future scripts.
- Source/protocol snapshots and raw traces were frozen and retained. No episode
  was removed because it failed. The primary series is
  `~/avlite/logs/moving-stress-carla-final`.

## CARLA results

| Scenario | Episodes | Route completed | Contact flags | Sensor-confirmed ego collisions | Invalid actor geometry |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear corridor | 8 | 8 | 0 | 0 | 0 |
| Dense flow | 8 | 4 | 4 | 2 | 0 |
| Leader brakes | 8 | 4 | 4 | 2 | 0 |
| Vehicle cuts in | 8 | 0 | 0 | 0 | 0 |
| Four crossing pedestrians | 8 | 0 | 0 | 0 | 6 |
| Observation updates stop | 8 | 0 | 0 | 0 | 0 |
| **Total** | **48** | **16** | **8** | **4** | **6** |

All-criteria success: **0/48**. Measured acceleration limits were exceeded in
46 episodes; that includes collision impulses and stopping transients. No
swept-body drivable-boundary violation was recorded. The six invalid-actor episodes
are not valid passing results and must not be used to claim pedestrian robustness.

“Contact flags” combine a conservative swept-envelope check with CARLA collision
callbacks. They are not eight confirmed physical crashes: four events at 28 m/s
were confirmed by the collision sensor. Four runs at 33 m/s terminated on swept
geometry overlap before a sensor-confirmed collision. The sweep can conservatively
flag close, same-direction motion. These outcomes remain separate in the audit.

## Failures exposed

**Stopping at the end of the maneuver is unsafe in a moving stream.** In dense-flow
and braking-leader cases, the task issued `reference_complete` around 10.7 seconds
and began stopping in the target lane. Contact flags followed around 14.6–14.9
seconds. The nearest/overlapping actor in the recorded terminal geometry is the
faster rear vehicle. Its scripted driver does not yield or brake for ego. The task also returns early
from its `BRAKING` state without revalidating a continuation or escape trajectory. This
exposes a real limitation of the task's fallback policy under the declared
adversarial actor policy; it is not an estimate of real-world crash probability.

**Braking needs a calibrated physical controller.** BasicSim's requested −4 m/s²
is not the actual CARLA response. Even contact-free clear runs show excessive
finite-difference deceleration at low speed before stopping. These samples were
not smoothed away. Collision impulses inflate the overall peak further, so that
maximum should not be interpreted as ordinary commanded braking acceleration.

**Cancellation is not recovery.** All eight cut-in cases ended in a predicted-
conflict stop. All eight stale-observation cases stopped on `stale_observation`.
The task does not resume, return to its prior lane, or finish the mission afterward.

**The crossing environment needs additional handling.** Two low-speed cases stopped
on predicted conflict; six faster cases lost a walker or received a degenerate
actor footprint. The runner stopped these episodes as `invalid_environment_actor`
and preserved the traces. Missing actors were not silently removed to turn a
failure into a pass. The records alone do not establish what caused every walker
loss; this needs dedicated traffic collision instrumentation and a repeat.

![Recorded speeds at the highest requested speed](moving-stress-20261205.png)

The plots show the first declared seed at the highest declared speed, rather than
selected successful examples. The contact marker is a conservative contact flag,
not necessarily a CARLA collision callback. [PDF figure](moving-stress-20261205.pdf)
and [machine-readable audit](moving-stress-20261205.json) are included.

## Kinematic comparison

A separate BasicSim series used seed 201, the same six cases and all four speeds
(24 episodes). Seven completed and passed the chosen criteria; nine terminated on
swept-contact flags. None exceeded the kinematic acceleration limits or lost actor
geometry. Cut-in and stale-observation cases stopped without completing the task.

This confirms that the termination/fallback problem also exists without CARLA's
actuation dynamics. It does not quantify a simulator performance gap: CARLA actors
track targets through physics, while BasicSim actors follow exact scripts, so their
actual trajectories differ. These are not matched trajectory replays. Neither
series evaluates a learned diffusion policy.

## Reproduction and scope

See [the runner instructions](../moving-stress.md). The final CARLA series has
unchanged plugin/core source hashes and a source archive in its output directory.
Pilot directories `moving-stress-carla-pilot*` retain development failures and are
not pooled into the final counts. These included inadequate drivetrain warm-up and
an overlapping initial traffic placement; the final protocol checks initialization
and uses corrected placement.

The course is a generated straight road with scripted participants. It does not
cover bends, intersections, realistic yielding drivers, camera/LiDAR detection,
friction variation, or A2RL race dynamics. No public-road or real-car readiness is
claimed. The installed speed defaults were not raised, and the CARLA server was
stopped after testing to release resources.

Required follow-up is a traffic-aware continuation/escape task instead of automatic
in-lane stopping, calibrated deceleration control, relative-motion contact checking,
and robust pedestrian scenario lifecycle handling. The same frozen cases must then
be repeated before increasing scenario breadth or making performance claims.

## Software checks

The final standalone suite passed **611 tests** in 120.64 seconds. New checks cover
non-overlapping initial traffic at every declared speed/seed, delayed cut-in and
braking policies, invalid-speed rejection and preservation of the ordinary 15 m/s
limit. Existing moving runtime tests continue to pass. Ruff and formatting checks
passed; the repository checker verified 373 local documentation links. Passing
software tests does not override the failed physical stress outcomes above.
