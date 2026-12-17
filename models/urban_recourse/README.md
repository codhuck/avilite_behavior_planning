# Urban route selector

Two small NumPy checkpoints initialize the urban recourse experiment:

- `d3pm.npz`: a twelve-step categorical diffusion model with a 32-unit hidden layer.
- `classifier.npz`: a direct classifier with the same features and hidden width.

Both were trained for 100 epochs, seed 1207. `contexts.npz` contains 2,400 training,
400 validation and 400 held-out synthetic contexts. Candidate order is shuffled.
The target is the minimum observed ETA/density/turn cost among admissible routes,
including an explicit wait action. These are not CARLA outcome labels.

`training.json` records dataset/checkpoint hashes, training tool hash, PyTorch
version, export parity, loss history and held-out teacher agreement. Both models
match the teacher on all 400 held-out contexts. This is an imitation check, not
proof of generalization to another town or superiority over rules or search.

Train with `python tools/train_urban_recourse.py --output /path/to/new/models`
from the plugin checkout. PyTorch is needed only for training. Runtime inference
uses NumPy and rejects mismatched feature schemas. The evaluation runner copies
the chosen checkpoints into each experiment directory before loading them.

See [urban recourse](../../docs/urban-recourse.md) for execution and limitations.
