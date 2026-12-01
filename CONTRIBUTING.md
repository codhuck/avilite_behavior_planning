# Contributing

Use Python 3.10 or newer in an environment with AVLite installed. See
[installation](README.md) for runtime dependencies and
[testing](docs/testing.md) for scenario commands.

## Code conventions

- Follow AVLite's strategy interfaces, settings schemas and capability checks.
  Vehicle behavior belongs in the plugin; generic core APIs belong in a separate
  proposal with compatibility tests.
- Put planning algorithms in `planning/`, parking geometry and control in
  `parking/`, observations in `perception/`, and executor-owned tasks in
  `execution/`. Experimental mission models live in `missions/`; scenario
  adapters and evaluation live in `scenarios/`.
- Use `snake_case` for functions and modules and `PascalCase` for classes.
  Use relative imports within the plugin and explicit imports from AVLite.
- Annotate public interfaces. Keep optional imports under `TYPE_CHECKING` or
  inside the operation that needs them. Do not load a simulator or download
  weights during plugin discovery.
- Use short docstrings to explain contracts, units and failure behavior.
  Comments should explain a constraint or a non-obvious choice.
- Keep established imports and profile class names compatible. See
  [API boundaries](docs/api.md) before adding root exports.

Ruff defines formatting: four spaces, double quotes, a 100-character target
line length and sorted imports. The configured lint rules are in
[pyproject.toml](pyproject.toml); passing them is not a substitute for review.

## Before a change is ready

Run from the repository root:

```bash
python -m pip install -r requirements.txt pytest ruff
ruff check .
ruff format --check .
python tools/check_repository.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --rootdir=.. --import-mode=importlib -q tests
```

Use an isolated `AVLITE_CONFIG_DIR` when running profile generators. Add tests
for changed behavior, including failure paths. Check both the pinned stock core
and the proposed core when changing executor integration; the CI workflow keeps
these jobs separate. Do not require live CARLA for the default unit suite.

## Documentation and results

Keep the README focused on installation and the first run. Put detailed setup
and API contracts in `docs/`, dated measurements in `docs/validation/`, and
unaccepted core changes in `docs/proposals/`. Link new guides from the appropriate
index. State the backend, source revision, assumptions and limits of a result;
do not describe synthetic observations as camera inference.

Generated profiles, logs, caches, virtual environments and downloaded weights
are not source files. Release archives contain only the documented source and
asset directories. Use the release builder and check an extracted archive before
publishing. Never edit files inside a generated archive.
