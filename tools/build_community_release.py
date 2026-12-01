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

    def build(output: Path, *, root: Path = ROOT) -> dict[str, str | int]:
        root = Path(root).resolve()
        output = Path(output).expanduser().resolve()
        if output.is_relative_to(root):
            raise ValueError("Write releases outside the source plugin directory")
        files = source_files(root)
        manifest = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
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
            for path in files:
                # Stable timestamps and permissions make identical source reproducible.
                info = zipfile.ZipInfo("avlite-behavior-hdmap/" + path.relative_to(root).as_posix())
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
        print(json.dumps(build(parser.parse_args().output), indent=2))
