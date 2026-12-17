# Diffusion behavior selection

The optional `DiffusionComputeScheduler` replaces the rule scheduler at the
computation/motion decision point. It chooses a surveyed maneuver, coarse or full
parking search, approach speed, and whether to move or wait during the calculation.
The trained weights and a frozen training dataset are included in this repository.

For the subsequent full-action completion predictor, guided sampling and
validation-calibrated budget selection, see [temporal diffusion](temporal-diffusion.md).

The model generates **task-level actions**, not vehicle trajectories. The existing
parking planner calculates the selected maneuver in a separate process; AVLite
continues to integrate vehicle motion. The normal collision, observation-age,
world-identity and stopped-handover checks still apply.

## Run the trained model

Activate an environment containing AVLite and install the ordinary plugin
requirements. Runtime inference needs NumPy; PyTorch and CUDA are not required.
From the plugin root:

```bash
python tools/check_compute_motion.py --policies diffusion \
  --output logs/diffusion-demo
```

This runs four scenarios through `PlanningSyncExecuter` and `PlanningBasicSim`.
The default checkpoint is `models/behavior_diffusion/d3pm.npz`. To compare the
rules, direct neural classifier and diffusion policy on the same scenarios:

```bash
python tools/check_compute_motion.py --policies joint classifier diffusion \
  --repeats 2 --output logs/diffusion-comparison
```

Each dispatch records its selector source, checkpoint digest, chosen action,
12 denoising steps, reverse chains, proposal votes and inference duration. A model
file is mandatory for a learned policy. Loading a missing or incompatible file
raises an error; it does not silently run the rules under a diffusion label.

## Model

This is a conditional categorical diffusion model with uniform corruption,
following the D3PM formulation of
[Austin et al., NeurIPS 2021](https://arxiv.org/abs/2107.03006). The formulation is
established work, not a claimed invention of this plugin.

A category identifies `(maneuver, search effort, speed, motion mode)`. There are
up to eight maneuvers, two search efforts, three speeds and two motion modes.
The implementation supports at most 96 categories; training contexts have two
to four maneuvers. Training examples retain distributions over near-optimal
choices, rather than always assigning one arbitrary tie-breaking label.

At forward step `t`:

```text
q(x_t | x_0) = alpha_bar[t] one_hot(x_0)
               + (1 - alpha_bar[t]) uniform(valid_actions)
```

A cosine schedule reaches an exactly uniform terminal distribution after 12
steps. A small shared neural encoder scores each candidate from its geometry,
observed occupancy, runtime estimate, deadline, speed, effort and the noisy token.
A pooled context makes the scorer equivariant to candidate order. The network is
trained to recover the clean action from samples of the forward corruption.

Inference starts with uniform noise and samples all 12 reverse transitions. Each
transition uses the exact mixture of `q(x[t-1] | x[t], x0)` under the network's
clean-action distribution. The final decision is the most frequent final action
among 24 sampled chains. The rule scheduler does **not** rerank the model's answer.
Unit tests compare the reverse transition with explicit transition matrices.
The [refined selector](diffusion-refinement.md) instead integrates out the final
categorical draw and records both estimates; this is opt-in checkpoint metadata.

The direct classifier uses the same action encoder and the same training data,
without the noisy-token input or reverse process. Its separate checkpoint is
`models/behavior_diffusion/classifier.npz`. The evaluation also supports an
untrained diffusion network to test whether the fitted weights affect behavior.

## Training evidence

The included dataset was collected from 144 independently sampled parking
geometries. Both search efforts were attempted on each geometry: 288 native
AVLite runs, including unsuccessful searches. A successful path was physically
executed with `ParkingController` and `PlanningBasicSim`; success, duration and
footprint violations were recorded.

The geometry split was fixed before fitting:

| Split | Independent geometries | Decision contexts |
| --- | ---: | ---: |
| Training | 96 | 2400 |
| Validation | 24 | 400 |
| Test | 24 | 400 |

Several decision contexts reuse a geometry within its own split. Therefore these
are 144 independent geometries, **not 3200 independent physical scenarios**.
Validation selects the checkpoint; test geometries are excluded from fitting.

The supervision combines measured parking success/duration with an analytic
approach and computation-overlap cost. Runtime budgets in the context generator
are declared hypothetical conditions, not measured hard-solver workloads. The
teacher is consequently a surrogate for the entire mission. Other candidates'
obstacles can invalidate a path in a composite scene; the runtime planner must
still check the complete observed geometry. No future obstacle schedules, solver
success labels or scenario identifiers are exposed as model input.

Training used CPU PyTorch 2.7.1, with a maximum of 160 epochs and validation-based
checkpoint selection. The exported NumPy network was checked against the training
network's logits. The model archive contains numeric arrays and JSON metadata;
inference loads it with `allow_pickle=False`.

The initial held-out context result is **86.5%** selected-branch success for
D3PM versus **94.75%** for the direct classifier. This is a surrogate-label metric,
not collision-free autonomous-driving success. It does not demonstrate an
advantage of diffusion. Complete physical rollouts are reported separately in
the [validation report](validation/diffusion-behavior-20261205.md).

## Reproduce

The small frozen dataset, split manifest and measured branch summaries are in
`data/behavior_diffusion/`. Training is optional and requires an environment with
PyTorch:

```bash
python -m pip install -r requirements-diffusion.txt
python tools/train_diffusion_behavior.py \
  --data data/behavior_diffusion/dataset.npz \
  --output logs/retrained-behavior
```

The training tool runs independently of an AVLite installation; it exports NumPy
checkpoints that can then be used in the AVLite environment:

```bash
python tools/check_compute_motion.py --policies diffusion classifier \
  --models logs/retrained-behavior --output logs/retrained-comparison
```

To regenerate physical branch measurements and the dataset instead of using the
frozen copy:

```bash
python tools/collect_diffusion_behavior.py --output logs/new-behavior-data
```

To evaluate on held-out geometries and compare with untrained diffusion:

```bash
python tools/check_diffusion_behavior.py \
  --branches data/behavior_diffusion/branches.json \
  --output logs/held-out-behavior --scenes 8 --seeds 41 42
```

Output directories must not already exist. Collection records actual process
runtimes; rerunning on another host need not reproduce them bit-for-bit. Dataset
and model digests identify the frozen artifacts used for a reported result.

## Execution boundary

The scheduler is an experimental module API:

```python
from avlite.plugins.avlite_behavior_hdmap.planning.diffusion_scheduler import (
    DiffusionComputeScheduler,
)
```

Pass it to `ComputeParkingTask.configure(..., policy="diffusion")`. The task
supplies current candidate geometry and observations before every selection.
See [computation/motion scheduling](compute-motion.md) for task lifecycle and
clock requirements. The default road/race dispatcher is unchanged.

Impossible stopping distances, excluded failed searches and estimated deadline
violations are masked before sampling. Unknown observations yield a stop. Inputs
outside the supported forward-parking domain or a 50 ms inference-budget overrun
trigger an explicitly logged `rule_fallback`. These checks do not turn the model
into a formal safety guarantee. Trajectory validation and stopped handover remain
mandatory even when the model strongly prefers an action.

Only straight surveyed approaches, forward bays and simulated polygon observations
have been tested. The model does not currently select arbitrary road/race/parking
stacks, generate a full mission sequence, or replace camera/LiDAR perception.
General CARLA deployment, real sensor data, moving handovers, and an empirical advantage
over the direct classifier remain unvalidated.

A later [controlled CARLA comparison](diffusion-carla.md) evaluates frozen
models with vehicle physics and simulator observations. It does not establish
the broader deployment claims above.
