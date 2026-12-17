# Finite behavior repair checkpoints

`diffusion-{71,72,73}.npz` and `ar-{71,72,73}.npz` are locally trained, 64-unit
networks for the four-slot surveyed maneuver experiment. They use the same
training examples and validation-only checkpoint selection. Seed 72 has the
lowest validation loss for both families. JSON files contain training histories.

`training-manifest.json` identifies the source dataset and its limitations.
The dataset contains finite constant-velocity geometry labels, not real driving
data. These weights are not suitable for a vehicle deployment.

`diffusion-*-calibration.json` records validation-set generation/checking times
for three computation budgets. Those timings depend on the development machine;
recalibrate before using the adaptive policy elsewhere.

See [setup and reproduction](../../docs/plan-repair.md).
