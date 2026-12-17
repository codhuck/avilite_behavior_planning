# Diffusion behavior selection — 5 December 2026

This experiment tests a trained categorical diffusion scheduler inside AVLite.
It selects a parking candidate, search effort, approach speed and move/wait mode.
It does not generate trajectories or select arbitrary urban and racing stacks.
The [method guide](../diffusion-behavior.md) describes the model and commands.

## Data and training

Both coarse and full search were attempted on 144 sampled geometries, producing
288 native AVLite runs. Successful plans were executed with the parking controller.
The geometry split was fixed before training: 96 training, 24 validation and 24
test geometries. The derived decision contexts number 2400, 400 and 400 respectively.
Contexts reuse geometries within their split; they are not independent physical
scenarios. Measured branch outcomes and durations are combined with an analytic
approach/compute-overlap cost. This supervision is a surrogate for mission cost.

Training ran on CPU with PyTorch 2.7.1, seed 1027. Validation selected epoch 145
for D3PM and epoch 150 for the matched direct classifier. No test-set selection
was performed. The maximum absolute PyTorch/NumPy logit discrepancies were
4.77e-6 and 6.20e-6 respectively.

| Held-out context metric | Trained D3PM | Direct classifier |
| --- | ---: | ---: |
| Selected branch had succeeded in physical collection | 86.50% | 94.75% |
| Action within the surrogate near-optimal set | 76.00% | 88.00% |
| Mean surrogate regret, successful selections only | 0.359 s | 0.206 s |
| Median inference time | 3.055 ms | 0.321 ms |
| 95th percentile inference time | 3.210 ms | 0.334 ms |

These are 400 test contexts, not 400 complete driving missions. The direct
classifier performs better on this evaluation. Using diffusion alone is not
evidence of research novelty or an improvement over a simpler model.

## Physical evaluation

Eight composite scenes were assembled from held-out geometries, with at least
one measured feasible full-search branch. A replacement geometry can be reused
between scenes. Each of four policies ran with seeds 41 and 42, giving 64 runs.
Rules and classifier are deterministic in these cases; their repeated seeds do
not increase the number of independent scenes. The untrained ablation retains
the same diffusion architecture and reverse sampler with random weights.

All runs use native `PlanningSyncExecuter`, `PlanningBasicSim` and the parking
controller. Search runs in a separate process. Physics is wall-paced while that
process is pending; after completion integration can run faster. Observations
are simulated polygons, not camera or LiDAR detections. Every method shares
collision checks, stopped handover, failed-search exclusion and retry logic.

| Policy | Completed | Mean mission time, sim s | Total search dispatches |
| --- | ---: | ---: | ---: |
| Joint rules | 16/16 | 28.60 | 34 |
| Direct classifier | 16/16 | 28.45 | 16 |
| Trained D3PM | 16/16 | 28.45 | 23 |
| Untrained D3PM | 16/16 | 37.30 | 21 |

All 64 runs recorded zero collisions and zero drivable-boundary violations.
Every one of the trained D3PM's 23 dispatches came from its sampled reverse
chains; none used the rule fallback. The final action is the winner of 24
sampled chains, without heuristic reranking. Each chain contains the initial
noise token and all 12 reverse transitions.

The trained model improves on random weights in this small experiment, but does
not beat the classifier in mission time and needs more searches. Successful
recovery and lack of collisions also depend on the shared execution guards;
they must not be attributed to neural predictions alone.

## Delayed computation and changed observations

A separate set covers the open, coarse-search failure, missed-nearby-entry and
changed-obstacle fixtures. Each method ran once per fixture with an additional
1 s delay after actual search. The delay was excluded from initial calibration.
It represents injected latency, not an expensive geometric solver.

| Policy | Completed | Mean mission time, sim s |
| --- | ---: | ---: |
| Joint rules | 4/4 | 29.56 |
| Direct classifier | 4/4 | 28.31 |
| Trained D3PM | 4/4 | 28.65 |

All 12 runs recorded zero collisions and boundary violations. All four diffusion
dispatches used model predictions, with no rule fallback. These fixture results
are descriptive, not a statistical robustness claim.

## Artifacts and reproducibility

The [compact result file](diffusion-behavior-20261205.json) contains aggregated
measurements and artifact hashes. Frozen training inputs are in
`data/behavior_diffusion/`; checkpoints and detailed training history are in
`models/behavior_diffusion/`. Raw local traces, including per-tick vehicle state
and sampled chains, are retained under:

```text
logs/diffusion-behavior-20261205/data/
logs/diffusion-behavior-20261205/closed-loop/
logs/diffusion-behavior-20261205/stress/
```

Raw logs are excluded from release archives. Source hashes identify the local
implementation used for the rollouts. The frozen data, models and this summary
are included in the distributable source archive.

These checks use the local AVLite development core. CARLA sensor validation,
ROS execution, moving planner handovers and deployment on a real vehicle have
not been tested for this model. The experiment establishes a working diffusion
integration and reproducible initial comparisons, not a finished paper result.

## Software checks

The complete standalone suite passed on the local development core:
**524 passed in 108.45 s**, with no skipped tests. New coverage includes exact
reverse-posterior checks against transition matrices, candidate permutation
equivariance, checkpoint/dataset provenance, seeded sampling, masked actions,
inference-budget interruption, explicit fallback and native physical execution.
Ruff lint and formatting checks passed. The repository checker verified 266
local documentation links and the root export declarations. A source archive
was built, extracted outside the repository and used to run the open parking
fixture with the packaged D3PM checkpoint: `COMPLETE`, parked in 28.90 simulation
seconds. Both model files, frozen data and optional training requirements were
present in the archive; raw run logs were excluded.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m pytest --rootdir=.. --import-mode=importlib -q tests
ruff check .
ruff format --check .
python tools/check_repository.py
```
