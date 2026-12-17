# Choosing behavior after the handover

Research design, 13 December 2026. This is step 4 of the behavior-planning study:
a targeted literature review and a testable hypothesis, not an established new
method or a report of learned improvements.

## Question

Does predicting the outcome of **leaving the current skill and entering the next
one** improve behavior selection in changing traffic, beyond current-scene
feasibility, a switching penalty, or ordinary forward simulation?

For example, a bypass may be clear now but unavailable after braking, cancellation
and preparation of its trajectory. Waiting can then be better. Conversely,
unnecessarily abandoning a partly completed maneuver can lose an opportunity
that a validated continuation would preserve. These are proposed test cases;
neither effect has yet been demonstrated by the controlled integration suite.

The behavior tree keeps execution priorities and mandatory yielding. A learned
component would rank admissible action/planner pairs by predicted outcomes.
It would not generate steering commands or override the execution contract.

## What the literature already covers

The table records primary sources inspected on 13 December 2026. “Abstract”
means that the scope was checked from the authors' abstract, not that the full
method was audited. Comparisons are bounded by those readings; absence from
this table is not evidence that a technique has never been published.

| Work and reading scope | Relevant result or mechanism | Consequence for this study |
| --- | --- | --- |
| [Open-Ended Instruction Realization with LLM-Enabled Multi-Planner Scheduling in Autonomous Vehicles](https://arxiv.org/html/2604.08031v1), Liu et al., 2026 preprint; §§4.2, 5, 6.1, 7 | Generates scripts that switch MPC planners through feedback triggers. POINT uses nuPlan. Its latency experiment delays LLM decisions; the fast inner loop remains active. The discussion identifies trigger expressiveness as a limitation. | Planner selection, feedback triggers and separating slow reasoning from fast control are not new. Compare against a fast trigger-based scheduler using the same skills. Our proposed target is the outcome of an executable transition, rather than language-instruction interpretation. |
| [Task and Skill Planning: Hierarchical Robot Planning with Black-Box Skills](https://benned-h.github.io/assets/pdf/TASP-ICRA-2026.pdf), Hedegaard et al., ICRA 2026 author manuscript; §§III–V | Composable Interaction Primitives connect heterogeneous skills with head and tail motion plans. The planner reasons about compatibility and geometric obstructions; experiments use manipulators and a mobile manipulator. | Connecting skill initiation/termination conditions is established. The candidate distinction is learning traffic-dependent transition outcomes with preparation time, not inventing skill interfaces. |
| [Learning Feasible Transitions for Efficient Contact Planning](https://proceedings.mlr.press/v283/akizhanov25a.html), Akizhanov et al., L4DC 2025; abstract | Learns dynamic contact-transition feasibility and target corrections for quadruped contact planning, integrated with MCTS. | “Learning whether a transition is possible” is insufficient as a novelty claim. Test whether timing and active-skill state add information beyond a feasibility classifier. |
| [Concurrent Planning and Execution Using Dispatch-Dependent Values](https://ijcai.org/proceedings/2025/943), Coles et al., IJCAI 2025; metareasoning, method and evaluation sections | Values search states while accounting for incremental dispatch; implements a dual-open-list search in OPTIC and evaluates RCLL deadline problems. | Acting while planning and valuing computation time are established. A model-based dispatch/rollout comparator is needed. This review does not claim that CoPE cannot encode our problem. |
| [Effort Allocation for Deadline-Aware Task and Motion Planning](https://arxiv.org/html/2410.05828v1), Sung et al., 2024 preprint; abstract and §§II-C–III | Allocates computation under uncertain planning/execution durations using metareasoning. Includes learned transition models and model-free learning. The TAMP formulation states deterministic action effects and error-free perception. | A learned duration estimate or a deadline alone is not a contribution. Changing external traffic is a relevant test extension, but applying the method to cars alone would still be weak. |
| [The Cost of Commitment in Option-Based Hierarchical RL](https://proceedings.mlr.press/v306/lefebvre26a.html), Lefebvre and Durand, ICML 2026; abstract | Analyzes commitment duration against deliberation cost and model error, including drift of external inputs between option boundaries. | Persistence versus switching in a changing world is already studied. Physical stop/cancel/start events and their observed durations must matter experimentally. Full-PDF retrieval failed in this review; no theorem-level comparison is claimed. |
| [Opportunity-Cost Option-Critic](https://arxiv.org/abs/2611.14099), Ammoura et al., November 2026 preprint; abstract | Uses a state-dependent deliberation cost derived from the value gap between the active option and alternatives; evaluates Four Rooms and Pinball changes. | An adaptive switching penalty is a necessary comparator, not our novelty. A faithful reproduction would require further full-method review. |
| [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339), Black et al., NeurIPS 2025; abstract | RTC generates the next action chunk asynchronously, preserving actions committed to execution and inpainting the remainder; tests Kinetix and physical manipulation. | Prefix preservation and asynchronous diffusion execution are established. RTC addresses a different layer from choosing among behavior skills; do not claim to replace or reproduce it. |
| [Delayed-Decision Motion Planning in the Presence of Multiple Predictions](https://arxiv.org/abs/2502.20636), Isele et al., 2025 preprint; abstract | Plans under multiple possible traffic futures and delays commitment through a maximum-entropy formulation and MPC. | Waiting to resolve uncertainty is already a planning strategy. Distinguish deliberate waiting from time consumed preparing a replacement planner. |

The closest overlap is substantial. The defensible working claim is narrower:
**an outcome model conditioned on active-skill execution and planner preparation
can improve the choice of the next driving skill under the same handover and
safety rules.** It remains a hypothesis. A generic value network with the same
inputs may already solve the task; the experiments must allow that conclusion.

## Proposed method boundary

Use the existing [rule baseline](../rule-behavior.md) and
[choice scenarios](../behavior-choices.md). Do not replace the task interface.

```mermaid
flowchart LR
    O[Observed traffic and observation age] --> M[Transition outcome model]
    E[Active skill and executor state] --> M
    R[Planner readiness and elapsed preparation] --> M
    M --> V[Rank admissible action and planner pairs]
    V --> T[Behavior tree and executor checks]
    T --> H[Stop, cancel, validate and start]
    H --> P[Existing trajectory planner and controller]
    P --> O
```

Proposed inputs: timestamped tracks and their uncertainty, ego state, route and
permitted area, active skill/progress, outstanding request identity and age,
observed planner status, and remaining task budget when the task has one.
An unresolved request's eventual completion time is never an input.

Proposed predictions: probability of a valid start, distribution of time to
start, and task completion outcome after the transition. Retain separate
collision, boundary and rule-violation labels. Evaluate calibration as well as
ranking. A predicted high success probability is not a safety certificate.

Start with a small shared predictor and candidate-specific outputs. Compare it
with a direct action-value predictor using the same information and training
budget. Do not add a diffusion selector unless the action representation and
experiments justify it. A diffusion trajectory planner can later be one of the
candidate skills; its inference time must be measured separately.

Log the event sequence: decision, stop requested, physical standstill,
cancellation acknowledged, preparation started/finished, fresh validation,
replacement accepted, and first applied command. Record simulation time and
wall-clock time separately. Preparation and stopping may overlap in future
adapters; total delay must follow event dependencies, not an unconditional sum.
The present baseline requires standstill before replacement and does not yet
provide this learned model or an asynchronous preparation contract.

## The experiment before training

The integration suite establishes that actions execute. Since the final rule
baseline passes every selected case, those results alone cannot distinguish
selection methods. Step 5 begins by checking for meaningful alternative choices.

| Family | Controlled changes | Required evidence |
| --- | --- | --- |
| Blocked lane and approaching traffic | Gap, ego speed, active follow/bypass progress, preparation status | Both wait and bypass are admissible in some states; the better choice changes when transition timing changes |
| Bypass interrupted by a pedestrian | Crossing phase and observed clearance after the mandatory yield | Compare lawful resumption with lawful cancellation after yielding; never treat ignoring the pedestrian as an alternative |
| Parking occupied during approach | Occupancy history, approach progress, time needed for a validated parking plan | Compare waiting with continuing the route under a common mission objective; selecting a second bay requires an explicit new candidate adapter |
| Parking exit into traffic | Platoon gaps and preparation/validation duration | A gap assessed before handover can differ from the gap at actual entry; label missed opportunities as well as contacts |

For a diagnostic pair, hold the visible traffic state fixed and vary observable
execution/readiness state. This tests whether scene-only features omit relevant
information. For the main comparison, **all full-information methods receive
the same execution and readiness inputs**. Different hidden futures must not be
used as evidence that a method should have chosen differently from identical
observations.

Force each permitted alternative from a reproducible checkpoint, then use a
fixed continuation policy and horizon. Store the return of that continuation,
not an “optimal action” label unless all relevant alternatives were evaluated.
Waiting needs a specified release condition or bounded interval. Unsupported
actions must be excluded explicitly, not silently given failure labels.

A checkpoint includes actor states, task lifecycle, controller state, planner
state, observation buffers, pending requests, random generators and scripted
event position. Verify equal continuation before comparing forced alternatives.
CARLA reset/replay is not assumed to be an exact physics snapshot. If exact
restoration is unavailable, report paired repeated starts and their variation.

Use a predefined parameter grid, publish all outcomes, and split by scenario
family/layout and traffic sequence before fitting. Preserve failures and
timeouts. Canceled preparation is censored timing data, not successful zero-time
computation. Synthetic readiness delays and actual measured planner delays must
have separate labels and separate result tables.

## Comparators and decision criteria

| Comparator | What it checks |
| --- | --- |
| Existing rule tree | Integration reference and practical performance floor |
| Fast feedback-trigger scheduler with the same skill library | Benefit beyond conditional planner switching |
| Scene-only learned scorer | Diagnostic value of execution/readiness information; not the sole strong baseline |
| Full-information scorer with fixed or state-dependent switching penalty | Benefit beyond persistence penalties |
| Forward rollout with estimated handover delay | Whether ordinary scene projection already explains the effect |
| Direct action-value model with identical inputs and data | Whether explicit outcome/time factorization adds anything |
| Proposed model without timing, without active-skill state, or with mean duration only | Which inputs and uncertainty estimates actually contribute |
| Offline best tested alternative | Diagnostic upper reference, not a deployable competitor |

All deployable methods share the skill library, stop/cancel protocol, final
validation, safety overrides and compute budget. Include assessment, prediction,
search and validation time in runtime accounting. Comparing against an unsafe
instant switch would measure an execution defect, not better behavior selection.

Primary outcome: completed task within its declared horizon without contact,
boundary departure or rule violation. Report these failure modes separately,
plus completion time, delay, unnecessary switches, missed admissible windows,
calibration and latency. Use paired confidence intervals clustered by base
scenario; ticks and augmented variants are not independent episodes. Tune on
validation only. Select sample size from a pilot and target precision before
opening the held-out set; this note does not claim a powered experiment exists.

Continue to learning only after reproducible alternatives expose a selection
problem. If simple projection or a direct value model matches the proposed
factorization, report it and narrow the claim. If benefits occur only under
injected delays, retain that limitation until measured workloads confirm them.

## Relationship to earlier work in this repository

This refines the existing behavior-research hypothesis; it does not rename the
earlier diffusion result as a success. [Think in Motion](think-in-motion.md)
already considered task choice and computation. The present study isolates a
smaller stop-before-switch behavior contract with matched alternatives.
[Mission suffix repair](mission-suffix-method.md) addresses a separate mission
recourse model. Neither provides evidence for the proposed transition scorer.

Completed: targeted source review, overlap analysis, candidate contribution,
comparison protocol and data requirements. Remaining: checkpoint validation,
counterfactual runs, learned ranking, and held-out comparative evidence.
