# Observation-consistent recourse for diffusion task planning

Research implementation, 5 December 2026. This note states the implemented method
and the limits of its claim. It is not a submission or a claim of acceptance.

## Question

Can a generative task planner repair a driving mission after observed failures
without discarding a useful backup or treating correlated alternatives as
independent? The objective is completion of every required service before the
mission deadline, not just successful execution of the next manoeuvre.

Consider drop-off followed by parking. A report that the common access is closed
changes the value of both a nearby entrance and a nearby parking area. Trying the
next entrance in a fixed order may consume the time needed for a distant option.
Conversely, local occupancy should not imply that every nearby option is blocked.

## Continuation of the earlier work

The saved discussion also proposed computation-aware handovers between motion
planners. That remains the separate `ComputeParkingTask` / execution-survival
experiment. The new implementation extends **mission/task selection**. It does
not silently turn the earlier categorical action selector into a trajectory
model or claim to have reproduced the following papers.

| Prior work | Relevant idea | What this implementation investigates |
| --- | --- | --- |
| [Generative Skill Chaining, CoRL 2023](https://proceedings.mlr.press/v229/mishra23a.html) | Compose skill diffusion distributions for long-horizon plans | Observable outcome branches and a deadline for completing the entire mission, with retained backup policies |
| [Adaptive Online Replanning with Diffusion Models, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/893a5db6100028ec814cfd99fe92c31b-Abstract-Conference.html) | Adapt diffusion replanning during execution | Rank repairs by causal mission completion rather than trajectory likelihood alone |
| [CoPlanner, 2025 preprint](https://arxiv.org/abs/2509.17080) | Pivot-conditioned trajectory branches and multi-scenario contingency scoring | Task outcomes and shared failure modes, with a common continuation for indistinguishable observations |
| [Task and Skill Planning, ICRA 2026 author manuscript](https://benned-h.github.io/assets/pdf/TASP-ICRA-2026.pdf) | Bridge heterogeneous black-box skills | Keep AVLite's skill contracts and verified handovers; change the mission-level selection rule |
| [Concurrent Planning and Execution, IJCAI 2025](https://ijcai.org/proceedings/2025/0943.pdf) | Dispatch-dependent value while planning and acting overlap | Related to the earlier compute/motion study; concurrent moving-skill repair is not implemented here |
| [Belief-Conditioned One-Step Diffusion, CoRL 2025](https://proceedings.mlr.press/v305/puthumanaillam25a.html) | Belief-conditioned motion and sensor selection | Belief over shared task outcomes, rather than pose covariance or sensing energy |
| [Anticipatory Task and Motion Planning, RA-L 2026](https://people.cs.gmu.edu/~xiao/papers/anticipatory_tamp.pdf) | Account for how current decisions affect later tasks | Completion of a specified deadline mission under partial observation |
| [Time-bounded planning, RAS 2025](https://doi.org/10.1016/j.robot.2025.104926) | Planning under uncertain task durations | A relevant timing baseline for future integration; current task costs are fixed |
| [LLM-enabled multi-planner scheduling, 2026 preprint](https://arxiv.org/abs/2604.08031) | Feedback-driven scheduling of vehicle motion planners | Learned shared outcome dependencies and explicit valuation of observable recourse |

The candidate contribution is the **combination of learned shared outcome modes,
observation-consistent suffix valuation and retention of report-specific backups**
for deadline driving missions. Categorical diffusion, EM, Bayesian filtering,
policy improvement and freezing executed prefixes are established tools, not
individual novelty claims. The review above is targeted, not proof that this
combination has never appeared elsewhere.

## State, model and proposals

A public state consists of completed facts `F`, consumed attempts `u`, remaining
simulation time `d` and belief `b(z)` over persistent shared modes. Action `a`
has prerequisites, a fixed duration `c(a)` and an observable report `y`.
Its likelihood is `L_a(y|z)`; successful reports add verified service facts.

Matched branches start at the same episode checkpoint. They supply an outcome
matrix, with unobserved entries left missing. A mixture of categorical products
is fitted by EM, without hidden-condition labels. Mode count and initialization
are selected on joint validation likelihood. An online report updates the belief:

```
P(y | b,a) = sum_z b(z) L_a(y|z)
b_y(z) = b(z) L_a(y|z) / P(y|b,a)
```

The sequence model is conditioned on durations, marginal report probabilities,
posterior cross-action covariance, task prerequisites, completed goals and spent
attempts. It samples priority permutations, freezing consumed actions as a prefix.
The sampled object is a contingent priority policy, not a physical trajectory:
execute the first enabled entry, update facts and attempts, and repeat. The same
bank interface accepts AR, random and beam proposals.

## Causal value of a bank

Let `V_pi(b,F,u,d)` be the probability of completing the mission by executing one
fixed priority policy `pi`. Its outcome tree is evaluated exactly under the finite
model. This includes failures, their costs, alternative attempts and prerequisites.
For candidate bank `B`, one-report recourse for a first action is

```
Q_B(a | b,s) = sum_y P(y|b,a) max_{pi in B} V_pi(b_y, T(s,a,y))
```

The maximization is **inside the sum over observable reports**, not inside a sum
over hidden states. A continuation can differ after different reports, but cannot
differ between latent states that yield the same report. A unit fixture with two
indistinguishable hidden states has value 0.5; the forbidden clairvoyant evaluator
would return 1.0. An informative observation in the corresponding fixture gives
value 1.0, provided enough time remains to act on it.

The selected action maximizes `Q_B`; expected duration breaks ties. The evaluator
is exact for this restricted policy family. It is a lower bound on unrestricted
finite belief-space search, not a learned approximation to the optimal value.

## Retaining the promised recourse

Generation alone can lose a useful continuation on the next planning call. After
choosing an action, retain the bank member selected for each possible report.
This requires at most one permutation per report, not the entire candidate bank.
After the actual report, evaluate those retained policies under the new state and
belief. Reserve one slot in the new bank for the best retained policy. Other slots
contain new proposals. The executed prefix stays frozen.

Let `pi_old` be that best retained policy at the new decision state. Then

```
max_a Q_Bnew(a | b_new,s_new) >= V_pi_old(b_new,s_new).
```

Proof: choose the first enabled action of `pi_old`. After every report,
`pi_old` is still a member of `Bnew`, so the maximizing continuation has value at
least that of following `pi_old`. Taking the report expectation gives the claim.
The terminal and no-feasible-action cases give 1 and 0 respectively.

This is a policy-improvement argument, not a new theorem specific to diffusion.
The implementation checks the inequality at every repair and records its lower
bound. Under the same correct finite model, feasible-action set and sufficient
planning budget, applying the argument at successive verified boundaries preserves
the promised fallback value. It does **not** promise monotonic real-world success
under model error, new hazards, budget exhaustion or changing skill feasibility.
The old policies are re-evaluated after new evidence; their stale probabilities
are not carried forward as guarantees.

`commitment_regret` compares the best current first-action value with the value of
the previous next action, using the same current bank. It is telemetry for the
opportunity lost by that commitment, not an oracle label or a safety certificate.

## Training and experiment separation

A bounded causal teacher generates multiple acceptable sequence targets on
training graphs. Diffusion and AR use identical targets, normalization and splits.
Three independent training seeds are retained. Validation selects checkpoints;
test outcomes are not used for selection. The diffusion decoder uses independent
uniform token corruption and a logged final permutation projection.

The task-level comparison has these controls:

1. Correlated and independent outcome regimes, with matched per-action marginals.
2. New graph instances in the known family and an unseen prerequisite combination.
3. Fixed order, independent outcome model, random, heuristic beam, AR and diffusion.
4. The same diffusion with recourse, online repair or retained backups removed.
5. An exact belief-space reference, reported separately from latency-limited methods.
6. A shared 250 ms dispatch cap, a 16-proposal ceiling and measured end-to-end latency.

Physical BasicSim runs use a separate outcome model fitted from observed physical
branch archives. Their conservative budgets and task-level actor are not claimed
to be calibrated to physical duration uncertainty. Initial visibility failures are
retained in the logs, and the corrected adapter masks out-of-range inspections.

## What the results can support

The main claim must concern mission completion from **causal recourse under shared
failures**. The role of diffusion is a separate empirical question. An advantage
over a no-recourse ablation cannot establish an advantage over AR or search.
Exact search may remain preferable on small or independent task graphs.

See [the recorded study](../validation/mission-suffix-20261205.md) for all methods,
training seeds, uncertainty intervals, physical failures and source provenance.
The current study does not establish city-scale CARLA performance, sensor-based
cause inference, variable-size graph transfer, interruption of moving skills,
uncertain duration modelling or real-vehicle safety. Those are distinct tests,
not properties implied by successful parking videos.
