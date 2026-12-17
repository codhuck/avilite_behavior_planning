# Completion prediction on new parking geometries

This experiment follows the [initial completion-guidance study](validation/temporal-diffusion-20261205.md).
That study had poor test calibration and only two nominally admissible budget
calibration groups. This iteration changes the data protocol and adds a small
ensemble. The categorical diffusion actor itself is kept fixed.

## What changes

The new collection samples fresh geometry coordinates. Each train, validation
and test group contains all eight forced actions, including failed attempts.
The deadline is the fastest nominal completion estimate plus a positive margin:
0.5–4 seconds for alternating tight cases, 12–25 seconds for the others. These
margins and occupied places are specified before any execution outcome exists.
A positive nominal margin does not guarantee physical completion.

The collector saves the complete protocol before running and rotates action
execution order. The outcome manifest is updated atomically and marked complete
only after every action finishes. The trainer rejects incomplete groups, duplicate
actions, split inconsistencies, cross-split copies of geometry, and contradictory
success labels. A failed or blocked maneuver cannot become a positive example
because a subsequent retry succeeded.

The completion ensemble contains three 22-input, 16-hidden-unit tanh networks.
Normalization statistics come only from training inputs. Each member uses a
fixed initialization seed, label smoothing and weight decay; validation selects
its checkpoint. A shared temperature is fitted on validation probabilities.
Inference averages the three probabilities in NumPy; PyTorch is needed only to
train. Per-action disagreement is logged but is not a calibrated confidence
interval, an out-of-distribution detector, or a safety guarantee.

The prior single model and a single model trained on the same new data remain
comparison baselines. Improvements cannot automatically be attributed to the
ensemble: the new data, normalization and regularization also changed.

## Collect and train

From the plugin directory with AVLite available:

```bash
python tools/collect_usability.py --fresh --seed 8127 --counts 24 12 12 \
  --output logs/completion-fresh
```

In the optional PyTorch training environment:

```bash
python tools/train_usability.py \
  --outcomes logs/completion-fresh/outcomes.json --output logs/completion-single
python tools/train_completion_ensemble.py \
  --outcomes logs/completion-fresh/outcomes.json --output logs/completion-ensemble
```

Use fresh output directories. Repeating a seed reproduces the geometry protocol;
it does not reproduce operating-system scheduling or measured search runtimes.
The collection uses native AVLite BasicSim, a physical controller and a separate
search process, with geometric observations and a 0.1-second physics step.

## Compare in AVLite

```bash
python tools/check_completion_transfer.py \
  --outcomes logs/completion-fresh/outcomes.json \
  --models logs/completion-ensemble --single-models logs/completion-single \
  --output logs/completion-transfer
```

The checker runs every test geometry, including occupied ones. Classifier,
diffusion, guided classifier, guided diffusion and budget-selected diffusion
share observations, solver, controller, handover checks and retry behavior.
A blocked occupied case is recorded as an unsuccessful mission; it is not removed
from the denominator. These closed-loop runs allow retries, unlike the forced
single-action collection used as supervision.

Probability error is compared on the same test actions. Confidence intervals
resample entire geometry groups, not their correlated individual actions.
Raw prediction metrics include deadline extrapolation and explicitly report
support coverage; runtime disables guidance outside the model's deadline range.
Repeated sampler seeds do not constitute additional independent geometries.

Budget calibration uses validation only, with five sampler seeds per geometry
and budget. It records independent geometry counts separately from repetitions,
pools entropy bins with fewer than three geometries, and measures actual sampler
latency. The table is empirical and host-dependent; its quality estimate and
95th-percentile runtime are not performance guarantees.

## Scope

These remain synthetic forward-parking experiments. The new geometry split does
not establish transfer to a different map family, real perception, moving people,
or a real vehicle. CARLA sensor validation and PIX Robo-EV deployment are separate
steps. No road/race profile is automatically switched to this experimental model.


For the two-candidate evaluation, add `--candidates 2` to the checker and use
a different output directory. It pairs adjacent held-out geometry records in
their saved order; it never selects candidates by their recorded outcomes.

[The recorded evaluation](validation/completion-generalization-20261205.md)
contains the probability comparison, all 90 execution results and limitations.
Frozen artifacts are in `data/behavior_usability_fresh/`,
`models/behavior_usability_fresh/` (ensemble) and
`models/behavior_usability_fresh_single/` (single-network baseline).
