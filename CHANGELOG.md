# Changelog

## Unreleased

### Repository maintenance

- Separate user guides, API documentation, research notes and validation reports.
- Document mission/scenario modules and contribution conventions.
- Preserve existing root exports and document explicit imports for experimental APIs.
- Add type annotations to mission execution and task-selection interfaces.
- Remove development-machine paths from reference profiles; keep generators as
  the supported way to resolve installation-specific paths.
- Archive the old sensor-development instructions and replace them with the
  standalone detector setup and data contract.
- Check local documentation links, CLI paths and root export declarations in CI.
- Build source archives from explicit directories, omit local outputs, and
  normalize archive metadata for reproducible hashes.

These maintenance changes keep existing profile class names and root imports.
They do not change the supported executor matrix or establish new CARLA or
real-road validation. See [executor compatibility](docs/executor-compatibility.md)
and the [maintenance checks](docs/validation/repository-20261201.md).
