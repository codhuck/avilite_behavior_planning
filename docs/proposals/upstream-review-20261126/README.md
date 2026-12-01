# Core changes for review

Prepared locally on 26 November 2026, extended on 1 December. No upstream PR has been sent. These patches
are proposals, not dependencies of the released community plugin.

Target: AV-Lab/avlite, commit `1df512a3718d78a4d737e07178a9db03cf5d4f05`
(0.6.7). Unlike the [older local diff](../execution-api/README.md), this bundle
starts from an unmodified upstream checkout. File and patch hashes are recorded
in [manifest.json](manifest.json).

## Contents

1. [01-execution.patch](01-execution.patch): executor-owned stack update boundary,
   startup events, explicit planning/perception invalidation, and regression tests.
   Sync serializes a replacement with its tick. Async requires all workers to have
   exited; setting `stopped` alone is insufficient. Unsupported executors reject
   local publication. This is not a ROS worker-update protocol.
2. [02-environment.patch](02-environment.patch): shared immutable base/snapshot
   types, canonical traffic-signal and crossing messages, named observation
   capabilities, typed optional PM field, reset semantics and transport tests.
   The candidate places named observation keys in the shared observation module;
   moving the generic key to `c51_capabilities` remains an API naming decision.
3. [03-scenario.patch](03-scenario.patch): a one-method `ScenarioBackend` protocol
   in `c48_scenario`, with a non-road contract fixture. No road format, simulator
   SDK, runner, planner or scenario registry is moved into core. The plugin uses
   this identity when available and its compatibility protocol on stock core.
4. [04-task-lifecycle.patch](04-task-lifecycle.patch): ordered synchronous task
   callbacks before a tick/replan, at command application and before reset.
   Tasks declare required phases; unsupported executors fail during assembly.
   This lets a vehicle plugin implement parking holds without a custom executor.
   No parking or braking algorithm is added to core. Command filters run even
   when scheduled tasks are disabled; callback failures discard the old command.

The planning plugin imports the canonical core classes when present. Otherwise
it uses its compatibility types. A partial or broken shared-core installation
fails explicitly instead of silently producing duplicate class identities.
An independent detector can import only AVLite's shared modules and publish data
that the plugin consumes. No CARLA, ROS or inference library is imported by those
shared modules.

Signal states cover Red/Yellow/Green/Off/Unknown. Arrow/flashing semantics and
traffic-sign code/value/unit schemas still need agreement. This bundle does not
invent a detector or claim recognition accuracy on real roads. Named observation
keys have runtime requirement matching; world capability filter serialization
and ROS transport are not extended by this proposal.

## Apply in a separate checkout

Use a new directory. Do not apply these files to the already modified development
checkout or to an unrelated AVLite revision.

```bash
git clone https://github.com/AV-Lab/avlite.git /tmp/avlite-core-review
git -C /tmp/avlite-core-review checkout --detach 1df512a3718d78a4d737e07178a9db03cf5d4f05

# Set this to the community plugin checkout.
PLUGIN_REVIEW=/home/iaroslav/avlite/main-plugin
for patch in "$PLUGIN_REVIEW"/docs/proposals/upstream-review-20261126/0*.patch; do
  git -C /tmp/avlite-core-review apply --check "$patch" || exit 1
  git -C /tmp/avlite-core-review apply "$patch" || exit 1
done
```

In a dedicated Python environment, install that checkout and the plugin's listed
dependencies. The added CI job contains the exact installation/test sequence.
The core contract tests need no simulator or display:

```bash
cd /tmp/avlite-core-review
python -m pytest -o addopts='' -q \
  test/c40_execution test/c50_common/test_environment_observations.py
```

For plugin tests, use a plugin checkout outside a different AVLite source tree:
its demo loader intentionally prefers a sibling `avlite/` directory. Otherwise
you may accidentally test the development core instead of the review checkout.
Verify `python -c 'import avlite; print(avlite.__file__)'`, then run:

```bash
python -m pytest --rootdir=.. --import-mode=importlib -q tests
```

## Scenario boundary

The plugin now exposes `ScenarioBackend.run(emit)` and accepts an explicit
`backend_factory` in run/replay/suite. Its road schema, BasicSim implementation and
criteria remain in the plugin; this bundle does not move an unagreed road format
into core. An external contract fixture checks injection and replay identity;
it is not a simulator. Since 29 November the same runner also drives a real CARLA
ego with scripted NPCs and observations on a controlled straight road. See
[Scenario Lab](../../scenario-lab.md) for the eight live matrix runs, including
the two retained deadline failures. Race, parking and sensor-recognition adapters
have not been migrated into the shared runner.

## Review questions

- Should the shared base/snapshot and canonical road messages live in core as
  proposed? Which capability names and signal/sign schemas should the team use?
- Is the stopped-and-joined Async boundary acceptable for a first upstream API?
- Should core own only a small scenario adapter contract, leaving simulator
  adapters and domain-specific criteria in community plugins?

The [meeting draft](../majid-follow-up-20261126.md) asks these questions without
claiming upstream acceptance. See the [29 November source review and validation](../../validation/majid-audit-20261129.md)
for current checks and limits, and [26 November validation](../../validation/core-review-20261126.md)
for the earlier two-patch bundle.
