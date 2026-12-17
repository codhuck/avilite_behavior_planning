# Plan-and-Patch comparison — 7 December 2026

Branch: `research/diffusion-planning`. No commit or push was made.
The [implementation guide](../plan-patch-reproduction.md) separates the
published experiment, the prepared 8B checkpoint pilot and the AVLite study.
This report contains results from the AVLite study only.

## Paired component study

There are 24 held-out contexts, each repeated twice, with nine methods: 432
search calls. Thirteen contexts initially conflict with observed traffic.
The 48 calls per method are not 48 independent tasks. Each method receives
the same observations, compiler, 24-candidate limit and 0.4-second budget.
Method order rotates. Existing checkpoints selected before this study are
unchanged; no retraining or test-set model selection was performed.

| Variant | Geometrically accepted / 48 | Conflicts repaired / 26 | Median search |
| --- | ---: | ---: | ---: |
| Diffusion, current decision | 36 | 14 | 55 ms |
| Diffusion, dependency scope | 42 | 20 | 134 ms |
| Diffusion, learned scope | 42 | 20 | 59 ms |
| Diffusion, learned scope + feedback | 46 | 24 | 60 ms |
| AR, current decision | 36 | 14 | 55 ms |
| AR, dependency scope | 43 | 21 | 149 ms |
| AR, learned scope | 43 | 21 | 60 ms |
| AR, learned scope + feedback | 46 | 24 | 58 ms |
| Full search | 44 | 22 | 337 ms |

Feedback permits at most two further proposal rounds inside the same budget.
Both learned model families improve with feedback and finish at the same
acceptance count. These results do not show a diffusion advantage. Snapshot
acceptance is not physical mission success.

## Native execution

Every variant runs through AVLite's executor, task, controller and world
bridge. Seven cases use seeds 101 and 102: clear road, occupied return lane,
closing gap, blocked exit, crossing pedestrian, observation dropout and
coupled blockage. Nominal cruise is 8 m/s, with a 120-second episode horizon.
All variants retain installation validation and the emergency braking guard.

| Diffusion variant | BasicSim successful / 14 | CARLA successful / 14 |
| --- | ---: | ---: |
| Current decision, no feedback | 11 | 11 |
| Dependency scope, no feedback | 13 | Not run in this study |
| Learned scope, no feedback | 13 | Not run in this study |
| Learned scope + feedback | 13 | 13 |

The 56 BasicSim and 28 CARLA runs recorded no contacts or boundary crossings.
Failed missions remain failures: restricted repair stops in `bus_return/101`,
`coupled/101` and `coupled/102`. The other variants still stop in `coupled/101`.
Feedback does not improve closed-loop completion over dependency scope in
these BasicSim trials. Its separate contribution in CARLA is not isolated by
the two-variant comparison.

CARLA uses physical actors on a generated test surface, with range-limited
simulator observations. This is not camera/LiDAR perception, a Town10 urban
benchmark or high-speed racing. The four-decision vocabulary remains fixed.
See the [earlier fixture description](plan-repair-20261207.md) for vehicle,
controller and success criteria. Earlier trials are not added to these counts.

## Delayed installation audit

Twenty-three accepted diffusion-with-feedback contexts were checked after
0.2, 0.8 and 1.2 seconds, both with unchanged predicted traffic and with a new
observed obstacle: 138 validations. At 0.2 and 0.8 seconds, unchanged cases
passed and all inserted-obstacle cases were rejected. At 1.2 seconds every
case missed the allowed installation window and was rejected.

This checks the installation guard. Rejected plans were never installed;
the audit does not measure collisions that an unguarded vehicle would have
had and is not a general safety guarantee.

## Released-checkpoint pilot

An independent Natural Plan cohort contains 24 supplied-span trip repairs,
three per city count from 3 to 10. Reference replacements pass the official
validator in all 24 cases; empty replacements fail all 24. The scoring tool
keeps missing, empty and malformed responses in the denominator and reports
official acceptance separately from a stricter parsed-length check.
These are evaluator controls, not model results.

DreamReasoner-8B and Qwen3-8B inference has not run. The GPU3 A100 has only
about 6.3 GiB free while ComfyUI models remain loaded. A pinned Dream download
to dedicated temporary storage is in progress; no existing GPU job was
stopped. The prepared pilot decoder also differs from the paper's
RelaxedConfidence and deletion-token procedure. Neither this pilot nor the
four-slot AVLite model reproduces the published result.

## Artifacts and checks

Raw protocols, per-trial results, source hashes, source snapshots and evaluator
controls are in `~/avlite/artifacts/plan-patch-20261207/`.
`summary.json` in that directory aggregates these records without changing
their success criteria. The full plugin suite passed 694 tests before adding
the five scorer accounting tests; the scorer and repair suites then passed
26 tests together. Ruff and repository checks passed.

The remaining research work is an actual released-checkpoint run, faithful
benchmark reconstruction, a larger maneuver vocabulary and independent
scenario families. The present evidence supports scoped repair and checking
at handover; it does not establish a new state-of-the-art diffusion method.
