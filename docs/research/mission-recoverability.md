# Preserving mission recoverability during execution

Research direction, 5 December 2026. This is a proposed contribution, not a claim
that the current parking experiment proves novelty or completes the method.

## The question

Can a task planner recognize that continuing a currently successful task will
remove its last realistic way to finish the whole mission, and repair the
remaining task sequence before making that commitment?

For example, an autonomous vehicle must collect an item and park before a gate
closes. A maneuver is progressing, but much slower than expected. Waiting until
that maneuver times out leaves no time for the alternative entrance. Finishing
the current action and completing the mission are different objectives.

A stronger contribution would be execution-conditioned repair of the remaining
mission, with a learned model of the time and shared conditions that affect its
alternatives. Diffusion would propose task/planner sequences. It should earn its
place by searching a large multimodal action space better under a fixed compute
budget, not merely by replacing enumeration over two parking spaces.

## What is already known

| Work | Relevant overlap | Consequence for our claim |
| --- | --- | --- |
| [Staniaszek et al., RAS 2025](https://www.sciencedirect.com/science/article/pii/S0921889025000120), *Time-bounded planning with uncertain task duration distributions* | Context-dependent duration uncertainty and adaptation to observations | Learning durations or adding deadline probabilities is not sufficient novelty |
| [Zhou et al., NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/893a5db6100028ec814cfd99fe92c31b-Abstract-Conference.html), *Adaptive Online Replanning with Diffusion Models* | Replanning decisions from diffusion likelihood and repair of existing plans | A diffusion replanning trigger alone is not new |
| [Puthumanaillam et al., CoRL 2025](https://proceedings.mlr.press/v305/puthumanaillam25a.html), *Belief-Conditioned One-Step Diffusion* | Belief-conditioned trajectory generation and sensor selection | Conditioning diffusion on uncertainty alone is not new |
| [Dhakal et al., RA-L 2026](https://people.cs.gmu.edu/~xiao/papers/anticipatory_tamp.pdf), *Anticipatory Task and Motion Planning* | Learned future costs reduce the adverse effects of present tasks | Looking beyond the immediate task is not sufficient novelty either |

These papers motivate the comparisons. This is a targeted review, not evidence
that no prior work addresses the proposed combination.

## Candidate method

Maintain a posterior over shared execution conditions using observed task
prefixes, including censored attempts. A slow approach may change the predicted
time of later maneuvers; a blocked common access road may affect several entrances.
A model of independent task durations cannot represent those dependencies.

Let `V(b, x, D)` be the best probability of completing the mission before deadline
`D`, given belief `b` and current state `x`, using a causal policy. Evaluate a
candidate commitment by its expected successor value after execution and new
observations. The difference from `V` measures loss of recovery opportunities.
The proposed guidance penalizes that loss when sampling a remaining task sequence.

This value must not be computed as an oracle choosing the successful alternative
after seeing the future. Likewise, multiplying independent success probabilities
would silently remove the shared-failure structure. Small task graphs should use
exact belief-space search as a correctness reference; larger graphs can use
matched scenario samples for approximate evaluation.

The diffusion sampler would hold completed tasks and irreversible facts fixed,
and regenerate only the unexecuted suffix. Preconditions and commitment checks
remain outside the network. A new plan is installed at a verified transition
point; emergency braking stays with the existing motion layer. Keeping a prefix
fixed is an implementation requirement, not by itself a novel algorithm.

The scientific hypothesis is specific: execution-conditioned estimates of lost
recovery opportunities improve deadline mission completion under shared,
unobserved changes, beyond duration prediction and ordinary receding-horizon
replanning. Whether diffusion improves the search is a separate hypothesis.

## Experiments that could falsify it

1. Match individual task-failure rates and duration marginals, but change their
   dependence through a shared access or execution condition. Keep the hidden
   cause and future schedule out of policy inputs.
2. Use paired simulator branches at the same observed decision point to estimate
   the effect of alternative commitments. Use these counterfactual branches for
   training only; test policies receive their own causal observation history.
3. Split by map topology, task composition and perturbation family. Do not split
   adjacent frames from the same episode between training and testing.
4. Compare fixed ordering, independent-duration planning, belief-space search,
   beam search, an autoregressive sequence model and diffusion. All learned
   selectors receive the same duration model, observations and computation budget.
5. Ablate shared conditions, observed progress, commitment-loss guidance and
   suffix repair separately. Report mission completion, violations, late failure
   detection, repair count and end-to-end planning latency. Include failures.
6. Evaluate small graphs against the exact solution, then increase graph size
   and alternatives. If enumeration remains competitive, do not claim diffusion
   is necessary. If an oracle with explicit shared-road information explains
   the gain, narrow the learning claim accordingly.

A real-vehicle study would need reliable task-state observations, localization,
a verified interface to the controller and separate safety validation. CARLA
geometry and a low-speed parking pad do not establish this transfer.

## Implemented foundation and remaining gap

Implemented: a right-censored remaining-time model, online prefix forecasts,
a bounded execution-clock ablation, matching duration guidance for categorical
diffusion and a classifier, exact candidate enumeration, and a prospective CARLA
protocol. These are documented in [execution survival](../execution-survival.md).
Existing mission planning already supports explicit contingent task models; its
Bayesian update and task graph are useful infrastructure, not new contributions.

Still needed for the proposed method: learned shared latent execution conditions,
training on branched multi-task rollouts, a sequence denoiser with immutable
executed prefixes, a validated commitment-loss estimator and physical suffix
repair across heterogeneous tasks. A scalar reserve for later work does not
implement these. The current single-parking tests must not be described as a
complete mission-recoverability experiment.

## Follow-up implementation

[Mission suffix planning](../mission-diffusion.md) now adds unlabelled latent
outcome fitting, sequence diffusion, causal report-conditioned recourse, retained
backups and native task/BasicSim execution. Its [method note](mission-suffix-method.md)
distinguishes this implemented finite-model contribution from the broader
proposal above. Learned duration dependence, repair during moving skills and
CARLA multi-service missions remain separate, unvalidated requirements.
