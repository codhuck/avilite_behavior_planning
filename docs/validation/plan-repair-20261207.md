# Behavior-plan repair — 7 December 2026

The implementation and reproduction commands are in
[Behavior-plan repair during execution](../plan-repair.md).
This report covers the final source snapshot on `research/diffusion-planning`.
No commits or remote updates were made for this experiment.

## Implementation checked

The task repairs four maneuver decisions: departure, passing speed, return and
exit. It keeps committed geometry and the timed reference prefix. A compiler or
motion checker identifies the conflicting decision. The worker can revise the
dependent suffix and receive further typed conflicts, under one computation
budget. An executor-side check decides whether to install the result against
the latest state and observations. The same controller remains active.

Both BasicSim and CARLA trials use AVLite's `PlanningSyncExecuter`, a native
task and a persistent controller. Vehicle movement continues during worker
computation. Final validation runs on the executor thread; this pauses simulator
ticks and must not be described as a hard real-time guarantee.

## Training and held-out search

The data contain 96 training, 24 validation and 24 test contexts. Bus-position
ranges and random seeds differ between splits. Ten contexts have no feasible
candidate in the finite search domain; they are retained in the records.
Supervision comes from observed constant-velocity geometry, not physical
rollout outcomes. Training never reads test arrays.

Three categorical diffusion models and three matched autoregressive models
were trained with seeds 71, 72 and 73. Each uses 150 epochs. Seed 72 was selected
by validation loss separately for each family. NumPy inference was compared
with the PyTorch network for all six exports; maximum differences were below
4e-6. Diffusion uses categorical reverse posteriors and clamps unmasked slots
at every denoising step.

The held-out search experiment uses the same 24 contexts, 0.4-second budget,
compiler and checker for every method. Eleven contexts contain an initial
conflict. The following are geometric acceptance results, not mission success:

| Method | Accepted / 24 | Initial conflicts repaired / 11 | Median search time |
| --- | ---: | ---: | ---: |
| Full enumeration | 22 | 9 | 336 ms |
| Incremental enumeration | 22 | 9 | 337 ms |
| Current-action repair | 20 | 7 | 54 ms |
| Dependency repair | 23 | 10 | 335 ms |
| Diffusion, seed 72 | 23 | 10 | 56 ms |
| Autoregressive, seed 72 | 24 | 11 | 54 ms |

Across training seeds, diffusion accepted 23, 23 and 22 contexts; AR accepted
23, 24 and 22. These measurements do not establish an advantage for diffusion
over AR. Search timing includes proposal generation and candidate checks but
does not include the later executor-side installation check.

## Closed-loop trials

Seven cases were run with seeds 101 and 102: clear road, an occupied return
lane, a closing gap, a blocked exit, a crossing pedestrian, observation dropout
and coupled return/exit blockage. Nominal cruise is 8 m/s (28.8 km/h). Every
trial has a 120-second simulation horizon, a 0.4-second repair budget and a
one-second handover lead. The same final repair source hashes were verified
across all six output directories.

Success requires reaching the common destination within one metre, stopping
below 0.2 m/s, no recorded contacts or boundary crossings, and measured
longitudinal and lateral acceleration below 4.5 m/s².

| Method | BasicSim success | CARLA success |
| --- | ---: | ---: |
| Full enumeration | 13 / 14 | Not run |
| Incremental enumeration | 13 / 14 | Not run |
| Current-action repair | 11 / 14 | Not run |
| Dependency repair | 13 / 14 | 13 / 14 |
| Diffusion, seed 72 | 13 / 14 | 13 / 14 |
| Adaptive diffusion, seed 72 | 13 / 14 | Not run |
| Autoregressive, seed 72 | 13 / 14 | 13 / 14 |

There were 98 BasicSim trials and 42 physical CARLA trials. No final trial
recorded a contact or a road-boundary crossing. Unfinished missions are counted
as failures, even when the vehicle stopped without contact.

All methods failed to complete `coupled`, seed 101. At the inspected conflict
snapshot, none of the 27 unfrozen parameter combinations passed the checker.
The vehicle stopped and remained short of the destination. This is a limit of
the finite maneuver vocabulary and observed-motion prediction, not proof that
the driving problem has no solution. Current-action repair also failed
`bus_return`, seed 101, and `coupled`, seed 102; those require changes beyond
its restricted repair scope.

In the CARLA diffusion `bus_return`, seed 101, the vehicle covered 2.79 m while
repair computation was active. Its final decisions changed the return and exit
from `[1, 2, 0, 0]` to `[1, 2, 2, 2]`; it reached the destination in 53.40 s.
Both dropout trials stopped and subsequently resumed after checking a new
connector from the measured stopped pose.

## Fixes made during physical testing

Earlier development runs exposed premature terminal braking, excessive
acceleration when reconnecting after a stop, and straight-line braking while
the reference was curved. The final controller follows the retained path while
braking. The compiler slows the final approach and limits acceleration along
the stopped-recovery reference. Previous failed runs remain in the artifact
directory and are not included in the final matrix above.

The CARLA bridge uses physics and vehicle controls throughout each episode;
it does not reposition moving vehicles or override their velocity. The fixture
is a surveyed road polygon on a generated test surface. It is not a Town10
urban traffic benchmark. The stationary obstacle named `bus` is an Audi A2 in
the physical fixture. Observation inputs are range-limited simulator tracks,
not camera/LiDAR detections. These runs do not validate perception transfer,
unseen urban maps, high-speed driving or deployment on a real vehicle.

## Checks and artifacts

- Full plugin suite: **687 passed** in 159.97 s, with pytest plugin autoload
  disabled and importlib collection.
- `ruff check .`: passed. `ruff format --check .`: 346 files already formatted.
- Six model exports passed PyTorch/NumPy parity checks.
- After testing, CARLA was restored to `Town10HD_Opt`, asynchronous mode, with
  no remaining test vehicles or walkers.

Local artifacts are stored under
`~/avlite/artifacts/plan-repair-20261207/`:

- `final-data/`: dataset, context records and manifest.
- `final-models/`, `final-calibration/`, `final-model-export.json`: training,
  validation calibration and inference parity.
- `final-heldout/`: paired search results for all models and search baselines.
- `final-basicsim-{baselines,diffusion,ar}/`: all 98 native BasicSim trials.
- `final-carla-{dependency,diffusion,ar}/`: all 42 physical trials.
- `final-validation.json`: aggregate counts, failures and source/data hashes.

Each closed-loop directory includes `protocol.json`, `sources.zip`, per-trial
traces and `summary.json`. The model checkpoints and training manifest are
also included in `models/plan_repair/` in the plugin. Dataset SHA-256:
`b5dccfa60b3064d500803de36cdc84d97655cec184c34f76147fab8c917d2b4b`.

The implementation supports testing the repair hypothesis. Establishing a
research contribution still requires larger task vocabularies, independent
scenario families, repeated timing trials and evidence that diffusion adds
value over the matched AR baseline.
