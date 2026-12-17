# Detector weights

Run `python tools/install_sensor_model.py` from the repository root.

The installed file is YOLOv8n COCO, ONNX export distributed by
https://huggingface.co/webml/yolov8n/blob/main/onnx/yolov8n.onnx .
SHA256: `190ba5f1e61411a001683e349d6b2cdb0804c0dc67a5e34cd8ff6fd00ee54b4d`.

Upstream architecture/model documentation: https://docs.ultralytics.com/models/yolov8/ .
Weights are an external artifact, not original AVLite code; consult the upstream
Ultralytics AGPL-3.0/enterprise licensing terms before redistributing them.
# Autoware traffic-light classifier

`traffic_light_mobilenetv2.onnx`: official AutowareFoundation
`traffic_light_classifier_mobilenetv2_batch_1.onnx`, pinned tag `v4.0`.
Source: https://huggingface.co/AutowareFoundation/traffic_light_classifier
SHA256: `455b71b3b20d3a96aa0e49f32714ba50421f668a2f9b9907c30b1346ac8a3703`.
Model card declares Apache-2.0. Install with `python tools/install_signal_model.py`.
Upstream training uses Japanese traffic signals; geographic generalization is
not established. See SENSOR_PERCEPTION.md for adapter limitations and evidence.


# Trained RGB model

`signal_rgb_mlp.npz` contains locally trained NumPy MLP weights (32x32 RGB,
96 hidden units, four classes). SHA256:
`b46046d3b11e74d3390fa34de04d5dbd3377714356952b1c9e40f062cd44b712`.
Reproduce using `tools/collect_signal_training.py` and
`tools/train_signal_classifier.py`; see SENSOR_PERCEPTION.md for grouped splits,
augmentation, source data and limits. This is a new model, not an Autoware
MobileNet checkpoint. Full training metrics: `logs/signal_training/training_report.json`.

# Diffusion behavior selector

`behavior_diffusion/d3pm.npz` is a locally trained categorical diffusion network
for maneuver/search/approach selection. `behavior_diffusion/classifier.npz` is
its separately trained direct-classifier baseline. Both archives contain numeric
weights and JSON metadata; runtime inference needs NumPy, not PyTorch.

Training data and measured branch summaries are in `data/behavior_diffusion/`.
Reproduction, model limitations and evaluation are described in
[diffusion behavior selection](../docs/diffusion-behavior.md). Model digests and
training/held-out metrics are recorded in `behavior_diffusion/training.json`.

## Completion guidance and inference budgets

`behavior_usability/usability.npz` predicts completion of a forced parking action
from observed geometry and nominal timing. `training.json` records full-rollout
supervision, temperature calibration and held-out metrics. The separate
`budgets.json` calibrates finite diffusion budgets using measured completion
labels from eight validation geometries. Sampling times depend on the host.

Neither artifact certifies safety. Model-pair hashes are checked at load time.
See [temporal diffusion](../docs/temporal-diffusion.md) for the modes, reproduction
commands, machine-dependent timing assumptions and remaining research work.
These are models trained from this project's synthetic scenarios, not downloaded
foundation-model weights or evidence of real-world driving performance.


## Fresh completion cohort

`behavior_usability_fresh/` contains a three-member completion ensemble and its
validation-budget table. `behavior_usability_fresh_single/` is a single-network
baseline trained on the same new outcomes. The original `behavior_usability/`
checkpoint remains available and is not silently replaced.

The new frozen protocol and 384 full-action outcomes are in
`data/behavior_usability_fresh/`. Model metadata records training splits,
normalization, seeds, validation checkpoints and the data digest. The ensemble
runs in NumPy. See [completion generalization](../docs/completion-generalization.md)
for commands and interpretation; ensemble disagreement is not a safety bound.


## Refined categorical diffusion

`behavior_diffusion_refined/` retains three training seeds for D3PM, the matched
classifier and a larger classifier. The unsuffixed filenames are selected on
validation only. Normalization is folded into encoder weights; runtime inference
still requires only NumPy. `training.json` records selection metrics and digests.
The prospective evaluation dataset is separate from the fitting dataset.
See [refinement](../docs/diffusion-refinement.md) for commands and limitations.

## Remaining execution time

`execution_survival/progress.json` is a lognormal landmark AFT model trained on
CARLA execution prefixes. `age_only.json` omits observed motion. Timeouts supply
right-censored labels, not successful completion times. `training.json` records
layout splits, source hashes and validation-only regularization selection;
`landmarks.json` preserves the small derived fitting dataset. Models use NumPy
at runtime; fitting and likelihood analysis also need SciPy. These are separate
from the frozen diffusion/classifier checkpoints. See
[execution survival](../docs/execution-survival.md) for reproduction and limits.

## Mission sequence proposals

`mission_suffix/` contains matched eight-step categorical diffusion and
autoregressive sequence models, with three training seeds and validation-selected
aliases. `shared-model.json` is fitted without hidden-condition labels.
`branches.npz` supports the independent-marginal control; complete training
sequence arrays are under `data/mission_suffix/`. NumPy/SciPy suffice for inference.
See [mission suffix planning](../docs/mission-diffusion.md) for assumptions and
[the study](../docs/validation/mission-suffix-20261205.md) for the limits of the evidence.
