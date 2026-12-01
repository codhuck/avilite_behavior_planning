# Packaging checks — 20 November 2026

Historical results for the revisions described below. See [testing](../testing.md)
for current commands.

## Package layout check — 20 November 2026

The reorganized package was checked against the same unmodified AVLite core.

| Check | Result |
| --- | --- |
| Standalone tests | 156 passed |
| Related workspace tests, including sensor and classifier regressions | 176 passed |
| Road/race handovers | 6/6 passed |
| Parking scenarios | 18/18 passed |
| Recommended, generated road and generated race profiles | 3/3 passed |
| CLI help from outside the checkout | 33 commands passed |
| Relative documentation links | 104 checked, none broken |

Reports are in `logs/plugin_layout_20261120/` in the development workspace.
The three added regressions cover default signal geometry after relocation,
profile asset paths and nested-code snapshots. These checks did not launch a
CARLA server or validate new driving behavior.

## Community-plugin release — 20 November 2026

Core: AVLite 0.6.7, commit `1df512a3718d78a4d737e07178a9db03cf5d4f05`.
The core checkout was unchanged. The plugin was copied to a separate directory
and tested with isolated configuration paths. Dependencies were installed in a
separate venv using existing system packages.

| Check | Result |
| --- | --- |
| Standalone tests, including the extracted release archive | 153 passed |
| Related development-workspace regressions | 124 passed |
| Road/race coordination | 6/6 passed |
| Parking scenarios | 18/18 passed |
| Recommended, generated road and generated race profiles | 3/3 passed |
| Ruff lint and formatting | Passed |
| Bundled classifier load from the archive | Passed |

Both race profiles contained two rivals. Profile checks did not import CARLA.
Parking runs recorded no sampled body collisions or drivable-boundary violations;
occupied and stale-input cases remained blocked as expected.

Reports are retained under `logs/community_plugin_20261120/` in the development
workspace. `completion.json` lists the individual files and archive hash. The full
workspace suite was not completed: initial Tk checks lacked display access and
subsequent runs exhausted disk space. The 124 related tests passed afterward.
Interactive GUI acceptance and new live CARLA runs were outside this check.
The [hosted CI run for the community-plugin release](https://github.com/codhuck/avilite_behavior_planning/actions/runs/44646871260) also passed.
