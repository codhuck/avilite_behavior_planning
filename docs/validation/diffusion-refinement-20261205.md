# Categorical diffusion refinement — 5 December 2026

The refined diffusion actor improves substantially over its predecessor on fresh
geometries. Validation-selected checkpoints show a small advantage over direct
classifiers on the context benchmark. The all-training-seed comparison is
practically tied with the matched classifier, and native mission completion is
equal. The evidence supports an improved diffusion baseline, not general
superiority of diffusion for task planning.

[Machine-readable results](diffusion-refinement-20261205.json) include the
protocol, all model/data digests, export checks and aggregate native results.
[Implementation and reproduction](../diffusion-refinement.md) describe the API.

## Fitting protocol

The original frozen 2,400 training and 400 validation contexts were retained.
The refinement tool did not load the old test arrays. All three network families
were fitted with seeds 4401, 4402 and 4403, up to 160 epochs. Candidate encoding
normalization uses only valid training actions and is shared with the baselines.
Classifier widths are 32 and 64; the diffusion width is 32 with 12 reverse steps.

The diffusion loss integrates the conditional clean-teacher distribution instead
of fitting a single sampled label, and adds a terminal-prior loss of weight 0.5.
The final sampling decision integrates out the last categorical draw. Real reverse
chains and their endpoint frequencies remain available in telemetry. Shared
candidate features are encoded once for all chains; the classifier similarly
avoids redundant deterministic evaluations.

Every 20 epochs, decision quality is evaluated on validation with sampler seeds
6301 and 6302. Selection prioritizes near-optimal action rate, then selected-branch
success, then successful-selection regret. Training seed 4402 was selected for
all three families. Prospective test scores were not used to select or change
checkpoints. All nine trained checkpoints are retained.

The initial fitting run stopped at a strict absolute export check: one large-logit
classifier comparison differed by 5.05e-5, slightly above 5e-5. The resumed run
checks both relative/absolute logit agreement and probability error below 1e-5;
the affected classifier's probability discrepancy is 4.16e-6. Previously saved
checkpoints retain their stricter absolute-logit checks. Artifact metadata and
training-source versions identify the resumed run. This correction did not use
test scores or change the training objective.

## Prospective context comparison

Twenty-four new geometries were generated with seed 9137. Both search efforts
were executed: 48 native branch attempts. Four hundred new contexts were derived
using seed 9138. The labels combine measured branch outcomes with analytic
approach/compute-overlap costs. These are conditional surrogate decisions, not
400 independent complete missions. The native experiment below retains all
adjacent geometry pairs without selecting them by solver success.

The selected checkpoints were frozen before evaluation. Every method received
24 requested samples and a 50 ms inference cap; the deterministic classifier
computes one probability vector because repetitions cannot change its answer.
Method order rotates across contexts. Both sampler seeds, 41 and 42, are reported;
the table averages them over the same 400 contexts. No method hit the time cap.

| Method | Near-optimal action | Selected branch succeeded | Mean p95 inference, ms |
| --- | ---: | ---: | ---: |
| legacy_classifier | 90.50% | 97.25% | 0.069 |
| legacy_diffusion | 82.12% | 93.25% | 3.125 |
| refined_diffusion | 95.12% | 99.12% | 3.132 |
| refined_classifier | 94.50% | 97.75% | 0.068 |
| refined_classifier64 | 94.00% | 98.25% | 0.080 |
| legacy_posterior | 81.88% | 93.62% | 3.140 |
| refined_frequency | 95.12% | 99.12% | 3.114 |

For the selected diffusion checkpoint, near-optimal selection increased from
82.13% to 95.13% and measured-branch success from 93.25% to 99.13%. The matched
selected classifier reaches 94.50% and 97.75%, respectively. Diffusion remains
roughly forty times slower than the direct classifier in this small network.
Equal time caps do not mean equal compute consumption.

The inference-only ablation on the old actor does not improve its accuracy.
Replacing posterior averaging with endpoint frequencies on the refined actor
also leaves the chosen actions unchanged in this evaluation. Therefore the gains
cannot be attributed to final-step averaging alone; the combined fitting changes
matter. No factorial training ablation has isolated their individual effects.

## All-training-seed audit

After the primary comparison, all nine already trained checkpoints were evaluated
as a robustness check. None was retrained or substituted into the selected aliases.
This follow-up averages the two sampler seeds within each training seed, then
averages the three training seeds:

| Family | Mean near-optimal action | Mean selected-branch success |
| --- | ---: | ---: |
| d3pm | 95.67% | 99.00% |
| classifier | 95.58% | 98.92% |
| classifier64 | 95.00% | 98.83% |

The matched-model gap is only about 0.08 percentage points, smaller than the
variation across training seeds. Some classifier seeds outperform some diffusion
seeds. This does not establish a stable general advantage. Contexts share geometry,
so no independence-based confidence interval over 800 repeated decisions is used.

## Native AVLite execution

All twelve disjoint adjacent pairs of the new geometries were tested, with entries
at 5 and 12 m, a 55 s deadline, sampler seed 41 and a 0.1 s physics step. Each
method uses the same observations, search process, controller, retry exclusions
and stopped-handover checks. No artificial search delay was injected.

| Method | Completed | Search dispatches | Mean simulated mission time, s |
| --- | ---: | ---: | ---: |
| legacy_classifier | 12/12 | 12 | 30.54 |
| legacy_diffusion | 12/12 | 14 | 30.53 |
| refined_diffusion | 12/12 | 12 | 30.54 |
| refined_classifier | 12/12 | 12 | 30.54 |
| refined_classifier64 | 12/12 | 12 | 30.54 |

All 60 runs recorded zero collisions and zero drivable-boundary violations.
The refined diffusion actor removes two extra searches compared with the old
actor, reaching the classifier's twelve searches. Completion and mission time
do not improve over the classifier. The 0.01 s rounded time difference for the
old actor is below one physics step and is not an efficiency claim.

The improved policy was executed inside AVLite, not in a separate policy-only
simulator. Its twelve dispatches used the posterior-mean estimator, all twelve
reverse steps, and no rule fallback. These remain static-polygon, forward-parking
experiments. CARLA sensor and physical-vehicle transfer were not tested.

## Checks and limits

The final repository suite passed 544 tests in 110.99 seconds. Separate matrix
checks verified the training posterior at four corruption levels. Tests cover
shared encoding, direct-baseline equivalence, final posterior aggregation, masks,
checkpoint provenance and native execution of the refined actor.

The main remaining limitation is the decision problem: selecting one finite
site/effort/speed/motion action is a strong setting for a direct classifier. A
claim about diffusion's special value would need evidence on richer joint task
sequences or constrained alternatives, resource-matched comparisons, and further
independent scenarios. These results are not that claim.
