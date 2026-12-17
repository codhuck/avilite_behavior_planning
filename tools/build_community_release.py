"""Build the standalone plugin archive without core files or downloaded models."""

# AVLite 0.6.7 discovers all Python files recursively; CLI imports must be inert.
if not __name__.startswith("avlite.plugins."):
    import argparse
    import hashlib
    import json
    import zipfile
    from pathlib import Path

    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_FILES = {
        ".avlite-registry.yaml",
        ".gitattributes",
        ".gitignore",
        ".editorconfig",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "LICENSE",
        "README.md",
        "__init__.py",
        "avlite-behavior-hdmap.yaml",
        "install.py",
        "pyproject.toml",
        "requirements.txt",
        "requirements-sensors.txt",
        "requirements-diffusion.txt",
        "settings.py",
    }
    SOURCE_DIRECTORIES = {
        ".github",
        "avlite_signal_perception",
        "data",
        "docs",
        "execution",
        "experiments",
        "missions",
        "models",
        "parking",
        "perception",
        "planning",
        "profiles",
        "scenarios",
        "tests",
        "tools",
    }
    # Only the runtime packages, fixtures and entry points used in BasicSim.
    # In particular no recordings, vehicle launchers or experiment reports.
    REVIEW_PACKAGES = {
        "avlite_signal_perception",
        "execution",
        "missions",
        "parking",
        "perception",
        "planning",
    }
    REVIEW_FILES = {
        "__init__.py",
        "settings.py",
        "avlite-behavior-hdmap.yaml",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "docs/review.md",
        "data/coordinator_road.json",
        "data/coordinator_road.xodr",
        "data/yas_marina_dispatcher.json",
        "data/scenarios/stops-light-and-crossing.yaml",
        "data/scenarios/urban-route.json",
        "data/scenarios/urban-stops.xodr",
        "scenarios/report.html",
        *(
            f"scenarios/{name}.py"
            for name in (
                "__init__",
                "backend",
                "basicsim",
                "campaign",
                "carla",
                "evaluation",
                "report",
                "rule_behavior",
                "runner",
                "schema",
                "stops",
                "timeline",
            )
        ),
        *(
            f"tools/{name}.py"
            for name in (
                "_bootstrap",
                "_review_gui",
                "_sources",
                "check_mission_profile",
                "check_missions",
                "check_rule_behavior",
                "coordinator_demo",
                "prepare_coordinator_profile",
                "prepare_mission_profiles",
                "prepare_parking_profiles",
                "review",
                "run_scenarios",
            )
        ),
    }
    EXCLUDED = {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "build",
        "dist",
        "logs",
    }

    def source_files(root: Path) -> list[Path]:
        """Select distributable source; ignore local outputs and symlink trees."""
        files = []
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if (
                relative.as_posix() not in SOURCE_FILES
                and relative.parts[0] not in SOURCE_DIRECTORIES
            ):
                continue
            if any(
                part in EXCLUDED or part.endswith(".egg-info") or part.startswith(".env")
                for part in relative.parts
            ):
                continue
            if any(
                p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents
            ):
                continue
            if path.is_file() and path.suffix not in {
                ".pyc",
                ".onnx",
                ".whl",
                ".zip",
                ".tmp",
                ".bak",
            }:
                files.append(path)
        return files

    def review_sources(files: dict[str, Path]) -> dict[str, Path]:
        missing = REVIEW_FILES.difference(files)
        if missing:
            raise FileNotFoundError(", ".join(sorted(missing)))
        selected = {}
        for name, path in files.items():
            package = name.split("/", 1)[0]
            if name in REVIEW_FILES or (package in REVIEW_PACKAGES and path.suffix == ".py"):
                selected["README.md" if name == "docs/review.md" else name] = path
        return selected

    def build(output: Path, *, root: Path = ROOT, review: bool = False) -> dict[str, str | int]:
        root = Path(root).resolve()
        output = Path(output).expanduser().resolve()
        if output.is_relative_to(root):
            raise ValueError("Write releases outside the source plugin directory")
        files = {path.relative_to(root).as_posix(): path for path in source_files(root)}
        if review:
            files = review_sources(files)
        manifest = {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()
        }
        for required in (
            "__init__.py",
            "README.md",
            "LICENSE",
            "requirements.txt",
            "avlite-behavior-hdmap.yaml",
        ):
            if required not in manifest:
                raise FileNotFoundError(required)
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
            for name, path in files.items():
                # Stable timestamps and permissions make identical source reproducible.
                info = zipfile.ZipInfo("avlite-behavior-hdmap/" + name)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes())
            info = zipfile.ZipInfo("avlite-behavior-hdmap/SOURCE_MANIFEST.json")
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, json.dumps(manifest, indent=2) + "\n")
        with zipfile.ZipFile(output) as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise ValueError(f"Damaged archive member: {damaged}")
            for name, digest in manifest.items():
                actual = hashlib.sha256(archive.read("avlite-behavior-hdmap/" + name)).hexdigest()
                if actual != digest:
                    raise ValueError(f"Source changed during packaging: {name}")
        return {
            "archive": str(output),
            "files": len(files),
            "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }

    if __name__ == "__main__":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument(
            "--review", action="store_true", help="Build the BasicSim review package"
        )
        args = parser.parse_args()
        print(json.dumps(build(args.output, review=args.review), indent=2))
