# Repository maintenance — 1 December 2026

This check covers the local `main` worktree, including the pending mission and
scenario work. No commit or remote publication was performed.

## Changes

User-facing guides now have separate navigation from proposals and historical
reports. The sensor guide no longer directs standalone users to workspace-only
scripts. Reference YAML files use plugin-name locators and no longer contain the
developer's home directory. The sensor generator still resolves actual paths.

Existing root exports are preserved. Mission execution and selection interfaces
have additional annotations; runtime contracts and planner choices are unchanged.
The release builder selects explicit source directories and normalizes ZIP
metadata. Tests cover excluded outputs, symlinks, source checksums, relocation,
overwrite refusal and byte-for-byte reproducibility after file timestamp changes.

## Checks

The plugin was archived and extracted outside the development tree. Tests ran
with Python 3.10.22, isolated configuration directories and third-party pytest
autoload disabled. Both core trees use upstream base
`1df512a3718d78a4d737e07178a9db03cf5d4f05`.

| Environment | Result |
| --- | --- |
| Unmodified AVLite 0.6.7; extracted plugin | 452 passed, 47 skipped |
| Same core with the four proposed API patches; extracted plugin | 499 passed, no skips |
| Final packaging/documentation checker regressions | 4 passed |

The stock-core skips are conditional integration tests for APIs absent from that
core. They are exercised by the proposed-core run; they are not stock support.
After the full runs, only import grouping, documentation and the offline CLI-path
check were adjusted. The final checker regressions were run separately.

Ruff lint/format checks and `git diff --check` passed. Local Markdown targets and
root export declarations were checked offline. The checker also verifies script
paths in current guides, but does not contact remote URLs or validate heading
anchors. All nine reference YAML profiles parse and contain no user-home paths.

Run logs and the extracted source snapshot are retained under
`/tmp/avlite-polish-20261201/` in the validation workspace. This directory is not
part of the distributed plugin. The archive includes its own SHA-256 source
manifest. The updated CI runs repository checks and archive inspection on future
pushes; a hosted CI run was not triggered during this work.

No live CARLA run, camera-accuracy study or real-vehicle test was performed for
this maintenance change. See [testing](../testing.md) for reproduction commands.
