# Plan-and-Patch: reproduction and AVLite adaptation

Measured results and remaining limitations are in the
[7 December comparison report](validation/plan-patch-20261207.md).

This work separates three experiments. Results from one must not be reported
as results from another.

| Experiment | Model and task | Status |
| --- | --- | --- |
| Published experiment | DreamReasoner-8B / Qwen3-8B on the authors' splits | Not reproduced |
| Released-checkpoint pilot | Same released model families, an independent Natural Plan subset | Inputs and inference runner prepared; model execution pending |
| AVLite component study | Existing four-slot models and native vehicle execution | Paired search and closed-loop trials run |

## Reference method

[Plan-and-Patch, arXiv:2610.10786v1](https://arxiv.org/html/2610.10786v1)
uses addressable steps/subgoals, supplied repair feedback and conditional
infilling while retaining unselected text. Section 4.1 permits variable-length
replacements and allocates twice the selected token count as a diffusion
canvas. Its interactive evaluation restarts repaired plans from the initial
environment state. Section A.3.3 evaluates supplied-region repair on Natural
Plan without task-specific training.

The paper-specific implementation, trained agent checkpoints and exact repair
split were not located in the checked sources. The released
[DreamReasoner repository](https://github.com/DreamLM/DreamReasoner) and model
files provide a base model and block generation. The inspected release does
not implement the paper's RelaxedConfidence procedure or include its deletion
token. A model-family match alone is insufficient to reproduce the paper.

## What is implemented here

`planning/plan_patch.py` provides immutable, addressable text spans, exact
retention of surrounding text, variable-length replacements, canvas-size
accounting and rejection of stale source plans. It is bookkeeping, not an LLM.
It never executes generated text.

`tools/prepare_natural_plan_repair.py` constructs a separate trip-planning
cohort from the official
[Natural Plan repository](https://github.com/google-deepmind/natural-plan).
It selects the first eligible tasks in source order for each city count,
before model inference. A reference must pass the official validator and an
invalid replacement must fail. Target text appearing verbatim in the prompt
or retained plan is excluded. Inputs and reference answers are separate files.

The prepared cohort contains 24 tasks: three each for 3–10 cities. Each removes
one flight line. It does not reproduce all five repair constructions, the
meeting-scheduling domain or the original evaluation population. The official
trip validator is loaded from the pinned upstream source without modifying
its two pure scoring functions. Its acceptance is not an exhaustive check of
every natural-language constraint.

`tools/run_natural_plan_repair.py` accepts local released checkpoints. It checks
custom-code hashes before importing Dream code, requires free GPU memory and
records raw replacements, inference time and forward-pass count. It reads
only inference inputs, not reference answers. Dream's pilot decoder uses a
fixed canvas, confidence unmasking and EOS trimming; AR uses greedy
fill-in-the-middle output. These are explicitly documented deviations from
the paper. In particular, the approximate length is character-derived and
the Dream decoder is not RelaxedConfidence. Do not compare its percentages
directly with the paper's headline result.

`tools/score_natural_plan_repair.py` evaluates the complete prepared cohort.
Missing, empty and malformed responses count as failures; duplicate and
unknown identities are errors. It also reports reference/empty controls and
the official validator's score separately from an exact parsed-length check.
A correct parsed length still does not verify all natural-language constraints.

```bash
python tools/score_natural_plan_repair.py \
  --cohort /path/to/cohort --upstream /path/to/natural-plan \
  --predictions /path/to/model-output/predictions.jsonl \
  --output /path/to/model-score.json
```

Pinned checkpoints:

- `Dream-org/DreamReasoner-8B`:
  `ed62b1d2c82ccd234b05ed2463b4c0ee640f2068`.
- `Qwen/Qwen3-8B`:
  `b968826d9c46dd6066d109eabc6255188de91218`.

## Controlled AVLite comparison

The smaller AVLite model is retained as an engineering experiment. It is not
renamed to Plan-and-Patch. The following variants use identical checkpoints,
candidate count, compiler, observations and wall-time budget:

1. One conflict-associated decision; no checker feedback.
2. Dependency scope; no checker feedback.
3. Learned scope; no checker feedback.
4. Learned scope and up to two rounds of typed checker feedback.

Both diffusion and AR receive these same options. Full search is an additional
baseline. The paired evaluation rotates method order and uses repeated seeds.
Repeated runs on a context are not independent tasks.

```bash
OPENBLAS_NUM_THREADS=1 python tools/check_repair_ablation.py \
  --output /tmp/repair-components --count 24 --repeats 2

# Native AVLite: supplied single-action scope, no feedback.
OPENBLAS_NUM_THREADS=1 python tools/check_plan_repair.py \
  --output /tmp/repair-leaf --policies diffusion \
  --model models/plan_repair/diffusion-72.npz \
  --scope current --feedback-rounds 0 \
  --cases clear bus_return closing_gap exit_blocked pedestrian dropout coupled \
  --seeds 101 102

# Run the extension in a new directory with --feedback-rounds 2 and no --scope.
# Add --backend carla for the physical fixture described in docs/plan-repair.md.
```

The runtime always retains installation checks and the emergency guard. Unsafe
variants are not installed for the sake of an ablation. Instead, the separate
handover audit compares snapshot acceptance with validation after imposed
delays and an observed obstacle change. It does not claim a collision outcome
for a vehicle that was never driven with the rejected reference.

## Reproduction steps still outstanding

- Obtain or independently reconstruct the exact region-construction procedure,
  decoder details and evaluation splits, documenting any remaining ambiguity.
- Run both released checkpoints on the same prepared inputs; score all outputs,
  including malformed, empty and truncated replacements.
- Reproduce a published benchmark before claiming reproduction of its result.
- Extend the vehicle study beyond four fixed decisions and independent
  numerical parameter changes. Task-dependent causal effects and previously
  unseen scenario families remain necessary tests.

Local source snapshots, model metadata, prepared data and experimental outputs
are under `~/avlite/artifacts/plan-patch-20261207/`. They are separate
from earlier repair results and have their own protocol hashes.
