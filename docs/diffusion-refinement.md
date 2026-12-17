# Refined categorical diffusion selector

The refined checkpoints improve the original diffusion policy's decision quality
on a fresh cohort. The average across three training seeds is effectively tied
with the matched classifier. This is an improvement to the diffusion baseline,
not evidence that diffusion generally dominates direct task classification.

## Run

In the AVLite environment, from the plugin root:

```bash
python tools/check_compute_motion.py --policies diffusion classifier \
  --models models/behavior_diffusion_refined --output logs/refined-demo
```

The default road/race profiles and original checkpoints remain available.
The refined actor is a different checkpoint: an existing temporal-guidance budget
table bound to the old actor will correctly reject it. Recalibrate such a table
with the new actor before combining it with completion guidance.

## What changed

Training uses the exact distribution of clean teacher actions conditional on the
corrupted token, rather than a single sampled clean label. If the teacher supplies
`p(a)` and uniform corruption has retention `alpha`, the training distribution is
proportional to `p(a) * (alpha * [a = noisy] + (1 - alpha) / valid_action_count)`.
A terminal-prior loss also trains the fully corrupted state. These are variance
reduction and supervision changes to an established D3PM formulation.

Both diffusion and classifier baselines receive normalization fitted on valid
training actions only. Normalization is folded into the encoder for the NumPy
export. Checkpoints and training seeds are selected by validation decision quality,
not by looking at the prospective test results. The classifier comparison also
includes a larger, 64-unit network, in addition to the matched 32-unit model.

At inference, all reverse transitions still run. The refined model averages the
conditional probabilities at the final transition, integrating out the last
categorical draw. It records both this decision estimate and the realized final
sample frequencies. A caller must not assume that the selected action always
wins a histogram of chain endpoints. Legacy checkpoints retain histogram-based
selection. `selection_estimator` identifies the rule in the model and dispatch log.

Shared candidate encoding is computed once and reused across reverse chains.
The direct classifier likewise evaluates its deterministic inputs once instead
of repeating the same computation for every requested draw.

## Reproduce training

In the optional PyTorch training environment:

```bash
python tools/train_diffusion_refinement.py \
  --data data/behavior_diffusion/dataset.npz \
  --output logs/refined-training --epochs 160 --seeds 4401 4402 4403
```

The tool loads only train and validation arrays. It fits all three families for
all listed seeds before prospective evaluation. Alias files `d3pm.npz`,
`classifier.npz` and `classifier64.npz` identify validation-selected checkpoints;
all seed-specific weights and training histories are retained. `--resume` can
continue an interrupted run after validating saved checkpoint digests and settings.

## Prospective evaluation

The distributed prospective data contain 24 new geometries, seed 9137, with both
parking searches physically attempted. Four hundred derived contexts use measured
branch outcomes and an analytic approach/compute-overlap cost. They share geometry
and are not 400 independent physical missions. The actual native comparison
separately uses all twelve adjacent geometry pairs, without filtering out failures.

```bash
python tools/check_diffusion_refinement.py \
  --data data/behavior_diffusion_prospective/dataset.npz \
  --branches data/behavior_diffusion_prospective/branches.json \
  --models models/behavior_diffusion_refined --output logs/refined-evaluation
```

Every method receives the same 50 ms inference cap. Reported latencies are actual
usage, not artificially padded to exhaust that cap. The classifier is much faster.
The default command also checks inference-only ablations: posterior averaging on
the old actor and endpoint frequencies on the refined actor.

To audit every trained seed without repeating physical runs:

```bash
python tools/check_diffusion_refinement.py \
  --data data/behavior_diffusion_prospective/dataset.npz \
  --branches data/behavior_diffusion_prospective/branches.json \
  --models models/behavior_diffusion_refined --output logs/refined-seed-audit \
  --all-training-seeds --offline-only
```

[Recorded results](validation/diffusion-refinement-20261205.md) distinguish
validation-selected checkpoints, the all-seed audit, surrogate-label accuracy
and actual mission completion. No checkpoint is selected from its test score.

For physical vehicle evaluation, use the [CARLA experiment](diffusion-carla.md).
Its rear-axle path transport and physical completion results are separate from
the BasicSim and derived-context comparisons above.
