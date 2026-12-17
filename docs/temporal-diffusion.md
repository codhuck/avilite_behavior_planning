# Guiding task choices by measured completion outcomes

The optional temporal scheduler extends the [categorical diffusion selector](diffusion-behavior.md).
It predicts whether a selected parking action will complete before the mission
deadline, guides reverse sampling with that prediction, and optionally selects
an inference budget from validation measurements. It remains an experimental
forward-parking API; the default road/race profiles are unchanged.

## Run

From the plugin root, in the AVLite environment:

```bash
python tools/check_compute_motion.py \
  --policies diffusion classifier guided_diffusion guided_classifier adaptive_diffusion \
  --deadline 55 --output logs/temporal-comparison
```

Each policy uses the same native BasicSim executor, parking solver, controller,
observations, retry logic and handover checks. The guided classifier receives the
same completion predictor as guided diffusion. Comparing only an informed
diffusion model with an uninformed classifier would not isolate diffusion's role.

`guided_diffusion` uses 12 transitions and 24 samples. `adaptive_diffusion` chooses
from measured `(transitions, samples)` pairs `(2, 8)`, `(6, 16)`, `(12, 24)` and
`(12, 48)`. The guided classifier performs no diffusion transitions.

## What the completion predictor learns

`tools/collect_usability.py` forces each of eight actions on a single candidate:
two search efforts, two speeds and move/wait. Each action is executed as a full
physical rollout. A failed search cannot be rescued by trying a different action
and then relabeled as success. The input contains observed geometry, approach
state, estimated runtime and the deadline; the target is actual completion before
that deadline without footprint violations. Future outcomes are never inputs.

Geometry groups retain the original train/validation/test split. The small NumPy
completion network is trained in PyTorch; checkpoint selection and temperature
calibration use validation only. It predicts completion of this forced action,
not the success of an arbitrary mission, the remaining optimal value, or the
probability that every future observation stays clear.

Nominal timing uses `max(arrival, search_ready + inference_cost)` for an approach
and `arrival + search_ready + inference_cost` for waiting. Adding inference cost
to a search that finishes before arrival should not also delay arrival. Current
timing is an analytic approximation, not a learned continuous vehicle rollout or
a calibrated stochastic survival model. The initial data have static polygon
observations and a narrow measured runtime range.

## Guidance and budgets

At each reverse transition, the scheduler adds `strength * log(p_complete)` to
the denoiser's clean-action logits, applies the common feasibility mask and uses
the resulting distribution in the categorical reverse posterior. The final action
is selected from actual reverse-chain votes, not replaced by a rule winner.

Fewer transitions use the exact collapsed uniform-corruption kernel between
scheduled times. For example, `12 -> 6 -> 0` ends at a clean action; stopping the
original chain at time 10 would not. Unit tests compare the collapsed posterior
with explicit transition matrices. A short schedule is mathematically valid but
does not guarantee that the trained network remains accurate on its samples.

Budget calibration records candidate quality and 95th-percentile sampling time
on the full-action validation geometries. Quality is the actual completion label
of the selected counterfactual. Groups without any nominally admissible action
are excluded and counted. Only two of the eight validation geometries have nominally admissible actions;
the other six are counted as exclusions. Both surviving groups succeed with
every tested budget. The initial table therefore selects the cheapest budget;
it does not demonstrate useful adaptation to difficult decisions. Repeated budget
measurements do not increase the number of independent geometries.
The selector bins predicted completion entropy and ranks admissible budgets by
`expected_utility - p95_seconds / nominal_deadline_slack`. It is a finite empirical
policy, not a learned optimal value-of-computation model. Empty calibration bins
use pooled measurements; test contexts are not used to fill them.

The calibrated budget must fit the remaining inference-time cap. Actual overhead
is checked during sampling and the selected action's deadline is checked again
after sampling. Expiry or insufficient calibrated budget produces a stop, rather
than falling back using the stale deadline. Other unsupported inputs use the
existing explicit rule fallback. Physical validation remains mandatory.

Per-dispatch telemetry includes model hashes, the actual selector source, clean
action votes, reverse time indices, selected budget, anticipated sampling time,
completion probabilities and fallback reason. The table is tied to the exact
actor and completion-model hashes and must be recalibrated after a model change.
Its timing measurements are machine-dependent; a valid hash does not establish
portability of timings to a different computer.

The completion model was trained with deadlines from 28 to 55 seconds. Outside
that range, guidance and adaptive budgeting are disabled and the source is logged
as `unguided_diffusion` or `unguided_classifier`; the ordinary feasibility checks
still apply. This range check is not a general out-of-distribution detector.

## Reproduce collection and training

```bash
python tools/collect_usability.py --output logs/full-action-outcomes
```

In an environment with the optional PyTorch training dependencies:

```bash
python tools/train_usability.py \
  --outcomes logs/full-action-outcomes/outcomes.json \
  --output logs/retrained-usability
```

Use `--usability-models logs/retrained-usability` in the evaluation tools. Both
collection and training require a fresh output directory. Frozen compact outcome
records are distributed in `data/behavior_usability/`; raw per-tick traces stay
in the local logs. A new experiment should collect new geometries, not repeatedly
tune to the frozen test set.

## Remaining research work

This adds full-action supervision, guided sampling and measurable budget choices.
It does not complete the research plan. Remaining requirements include broad
natural solver-runtime variation, future-observation uncertainty, new independent
maps, multiple training seeds, a substantially larger budget-calibration set,
and resource-matched statistical comparisons. CARLA and Robo-EV transfer
remain untested. The vehicle-size restrictions of the original scheduler still
apply; changing those restrictions alone is not vehicle adaptation.

The [fresh-geometry study](completion-generalization.md) adds a complete-cohort
protocol, ensemble support and paired geometry-level evaluation. Its new artifacts
are separate from the initial checkpoints used above.
