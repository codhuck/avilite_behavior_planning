# Mission suffix planning

This experimental planner chooses a sequence of task alternatives, updates its
belief after a verified report, and repairs the remaining sequence. It uses the
existing `AdaptiveMissionTask`; it does not replace vehicle control or collision
checking. The trained model has nine action slots. It is separate from the older
single-parking-action diffusion model.

## What runs

- A latent categorical model learns dependencies from matched branch outcomes.
  Training does not require labels naming the hidden episode condition.
- A conditional D3PM proposes priority permutations of the available tasks.
  Completed attempts occupy a frozen prefix. Autoregressive, random and beam
  proposals use the same task model and outcome evaluator.
- The evaluator chooses a continuation **after each possible observable report**.
  It cannot choose separately for hidden states that produce the same report.
- Report-specific backup policies are retained. One slot in the next bank is
  reserved for the best old continuation under the new observation, preventing
  a fresh neural sample from silently discarding the promised fallback.
- The task dispatches one enabled action and waits for its adapter to verify the
  result. A successful drop-off is not undone when the parking target changes.
- Unavailable inspections can be excluded using public pose and sensing range.
  Unknown observations never authorize movement.

The selection rule is documented mathematically in
[the method note](research/mission-suffix-method.md). The
[validation report](validation/mission-suffix-20261205.md) separates task-level
comparisons from physical BasicSim integration.

## Run the comparison

From the plugin directory, in the normal AVLite environment:

```bash
OPENBLAS_NUM_THREADS=1 python tools/check_mission_diffusion.py \
  --models models/mission_suffix --output logs/my-mission-comparison \
  --graphs 24 --worlds 4 --samples 16 --budget-ms 250 --offset 90000
```

The output directory must be new. This runs 384 paired task-level worlds through
AVLite's `TaskRunner`, with ten methods (3,840 executions). These skills return
synthetic reports after their declared durations; this command does not simulate
vehicle dynamics. All methods see the same observations, graph, deadline and
learned outcome model, except the explicitly independent ablation. The exact
belief-space solver is a state-bounded reference, **not** a latency-matched method.

`--actor-seed 7101` selects one training replicate. The provided replicates are
7101, 7102 and 7103. Unsuffixed checkpoints were selected using validation loss,
not the benchmark. `--samples` changes the proposal ceiling; duplicate sequences
are counted and deduplicated before valuation. Actual proposal counts and end-to-end
selection time are recorded. A wall-time or state-budget overrun blocks dispatch.
The deadline concerns simulation time; CPU time is limited separately and is not
added to the simulated duration of a task.

The `train` label in report cohort names means **new examples from the training
graph family**, not reused training examples. `heldout` changes the combination
of drop-off completion facts and parking prerequisites. Both retain the same
nine task roles. This is not arbitrary-map or variable-task-count generalization.
The independence arm shuffles each training-outcome column separately, preserving
its marginal counts, and fits a separate latent model before evaluation.

## Train

PyTorch is needed only here. In an environment with AVLite and the optional
[training dependencies](../requirements-diffusion.txt):

```bash
OPENBLAS_NUM_THREADS=1 python tools/train_mission_diffusion.py \
  --output logs/my-mission-training --contexts 2000 --epochs 100 \
  --seeds 7101 7102 7103
```

The command creates 2,048 matched synthetic branch rows and 512 validation rows.
It fits mixtures with 1, 2, 4 and 6 modes, with three initializations each, selecting
joint validation likelihood. Missing branches are marked `-1`, not failed.
Latent modes are statistical components; their names do not identify real causes.

Sequence targets come from a bounded causal teacher on training graphs. Multiple
report-dependent continuations and near-equal first choices are retained.
Both sequence models receive the same targets. The D3PM uses eight reverse
transitions. Its uniform corruption acts independently on sequence tokens; final
samples with duplicates are projected to permutations with a perturbed assignment
solver. Projection is logged. This is constrained decoding, not exact sampling
from a diffusion process defined on permutations.

Training/validation graph IDs, arrays and prefixes are saved in `sequences.npz`.
Input normalization uses training only. Model files are NumPy arrays plus JSON,
loaded without pickle. PyTorch-to-NumPy logits are checked before export.
The pilot used 240 training graphs; the delivered models use 2,000. The pilot and
larger models remain separate in local logs.

## Connect an adapter

```python
from avlite.plugins.avlite_behavior_hdmap.execution.adaptive_mission import AdaptiveMissionTask
from avlite.plugins.avlite_behavior_hdmap.planning.task_model import MissionModel
from avlite.plugins.avlite_behavior_hdmap.planning.mission_diffusion import (
    DiffusionMissionPlanner,
    MissionSequenceModel,
)

model = MissionModel.load("models/mission_suffix/shared-model.json")
actor = MissionSequenceModel.load("models/mission_suffix/diffusion.npz")
planner = DiffusionMissionPlanner(model, ("dropoff", "park"), actor, samples=16)
task = AdaptiveMissionTask()
# ex is a paused AVLite executor supporting motion holds. skills implements
# MissionSkills for precisely these actions and verifies their postconditions.
task.configure(ex, planner, skills, deadline=ex.elapsed_sim_time + 120)
ex.task_runner.tasks.append(task)
```

Use a new planner instance when resetting the mission. Regressing attempt counts
is rejected. Each named action currently has one attempt; represent an alternative
strategy as a separate named action. The default profiles are unchanged.
Task facts only accumulate: do not represent a changing location as a permanent
fact. The sampler freezes consumed tokens, and normal prerequisites and verified
service facts constrain dispatch independently of the neural proposal.

The `unavailable` argument to `choose()` accepts action indices excluded for this
decision. The physical adapter computes it from surveyed target distance and the
45 m observation range, without reading obstacle schedules. The mask is held
constant during valuation, so it conservatively omits observations that would
become available after future movement. Unavailable is not the same as attempted.

## Physical integration

The runner uses the existing surveyed shuttle backend, including the native
`PlanningSyncExecuter`, BasicSim dynamics, controller, range-limited geometric
observations, standstill handovers and service verification:

```bash
python tools/check_mission_recovery.py --episodes 8 --regime correlated \
  --budgets 130 --output logs/my-physical-training
python tools/check_mission_diffusion_physics.py \
  --training logs/my-physical-training/training.json \
  --actor models/mission_suffix/diffusion.npz \
  --output logs/my-physical-sequences
```

The first command collects physical branches; check its output layout if using
`--regime both` (the training file is then inside `correlated/`). An existing
matched training archive can be reused explicitly instead. The second command
fits physical outcome probabilities from those observations and executes eight
missions on two new surveyed layouts. It does not fit a physical duration model:
conservative declared action budgets are scaled with the map. The actor transfers
from abstract tasks without physical fine-tuning. This is an integration check,
not evidence of calibrated physical mission probabilities or CARLA transfer.

## Limits

The mixture assumes persistent shared conditions and conditional independence
of reports given a mode. The public actions have fixed planning costs; this
module does not model right-censored durations or recover during an indivisible
moving skill. Repairs occur at verified task boundaries. The earlier execution
survival and CARLA traffic experiments remain separate.

The causal evaluator is exact for its finite suffix bank and one report of
recourse. It is not the optimal belief-space value. Its regret field compares
the previous next action with the current bank; it is not a safety certificate.
The beam baseline uses a documented greedy probability/cost heuristic, not a
reimplementation of an external paper. Neural inference, recourse and motion
safety must be evaluated separately before any deployment.
