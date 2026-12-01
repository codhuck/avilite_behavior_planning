# Core API review checks — 26 November 2026

Plugin work stayed in `main`, based on `dec42eb`. Nothing from this update was
committed, pushed or sent. The neural-agent branch and running development core
were not changed. Core proposals were built in isolated checkouts against
AV-Lab/avlite `1df512a3718d78a4d737e07178a9db03cf5d4f05` (0.6.7).

## Results

| Check | Result |
| --- | --- |
| Full plugin suite with both proposed core patches | 371 passed, no skips |
| Full plugin suite with unmodified upstream 0.6.7 | 365 passed, 6 skipped |
| Core execution suite plus new shared observation tests, after applying distributed patches | 88 passed |
| Broader core perception/execution/common suites | 339 passed; one GUI test initially could not connect to the sandboxed display |
| The same GUI test with local display access | 1 passed |
| BasicSim scenarios: ordinary and delayed/dropout observations, road-rules and road-tree, seed 0 | 4/4 passed |
| Saved scenario replay | Passed; trace SHA-256 identical |
| Focused scenario tests, including external-adapter suite forwarding | 24 passed |
| Ruff lint and format, workflow YAML, diff whitespace | Passed |
| Patch application in another clean checkout | Both patches applied; all baseline/result file hashes matched manifest |

The six stock-core skips are the ordinary Sync/Async executor integration cases
in `test_execution_modes.py`; their required public core API does not exist in
stock 0.6.7. They all ran with the proposal installed. They are not excluded
failures or simulator tests quietly counted as passed.

The final plugin suite also checks an external scenario adapter fixture, replay
rejection when its implementation changes, and explicit recording of a requested
backend comparison. The fixture is not a simulator. Reports do not label its
output as BasicSim validation, and do not offer an unusable CLI replay command
for a Python-only adapter.

## What the shared-data checks establish

- The producer imports `EnvironmentObservation` and `TrafficSignal` from core,
  not the planning plugin. The consumer sees the same Python class identities.
- Named observation capabilities satisfy the existing hard/AnyOf/MayUse matcher.
- Custom marker subclasses remain possible; snapshots survive pickle transport.
- Reset clears the typed PM observation and its clock. Old/future evidence is
  not fresh. Signal identity and map association remain separate.
- A stock-core run uses the compatibility classes. A partially installed shared
  API is not silently hidden by fallback imports.

This does not establish multi-process ROS transport, multi-producer fusion,
calibrated confidence, hardware clock alignment or real-world detector accuracy.
No new CARLA driving experiment was run for this API preparation.

## Reproduction

Use the [review bundle](../proposals/upstream-review-20261126/README.md), which
contains the exact baseline and patches. The CI configuration adds a separate
proposed-core job; the existing stock-core job remains. The updated workflow has
not run on GitHub because it has not been pushed.

Local commands used Python 3.10 from `avlite-carla`, with pytest plugin autoload
disabled to avoid unrelated user-installed pytest plugins. The final full plugin
runs used `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and the isolated plugin copy
`/tmp/avlite-review-plugin-20261126`. `PYTHONPATH` selected the clean stock or patched
core explicitly. Native core tests used `-o addopts=''` so core marker defaults
would not silently exclude tests.

Final scenario artifacts are in `scenarios-final/` and `replay-final/`.
Raw logs and scenario/replay artifacts are in `logs/core-review-20261126/` in the
local plugin checkout (ignored by Git). Saved manifests describe the original
isolated runs. The review directory's README gives fresh-checkout instructions;
do not apply the patches again to the already modified development core.

## Still needs a team decision

Core ownership and names for observation messages/capabilities; acceptance of the
stopped-and-joined Async publication boundary; scenario-interface ownership and
which second real adapter to prioritize. Traffic-sign and richer signal schemas,
ROS publication and fusion are not claimed as completed by these changes.
