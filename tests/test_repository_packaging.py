"""Release contents, relocation and source-only documentation checks."""

import hashlib
import importlib.util
import json
import os
import zipfile
from pathlib import Path

import pytest


def load_tool(name):
    path = Path(__file__).parents[1] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    for name in (
        "README.md",
        "LICENSE",
        "requirements.txt",
        "avlite-behavior-hdmap.yaml",
    ):
        (root / name).write_text("fixture\n")
    (root / "__init__.py").write_text(
        'from .settings import PluginSettings\n__all__ = ["PluginSettings"]\n'
    )
    (root / "settings.py").write_text("PluginSettings = object()\n")
    return root


def test_release_excludes_local_files_and_preserves_assets(source, tmp_path):
    builder = load_tool("build_community_release")
    excluded = (
        ".env",
        "scratch.py",
        "SOURCE_MANIFEST.json",
        ".venv/lib/local.py",
        "logs/run.json",
        "tools/__pycache__/example.pyc",
        "models/download.onnx",
        "docs/draft.bak",
        "tools/.env.local",
    )
    included = (
        "missions/example.py",
        "scenarios/report.html",
        "models/calibration.npz",
        "docs/guide.md",
    )
    for name in (*excluded, *included):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    external = tmp_path / "external"
    external.mkdir()
    (external / "unrelated.py").write_text("not part of the plugin")
    (source / "tools/linked").symlink_to(external, target_is_directory=True)
    (source / "tools/link.py").symlink_to(external / "unrelated.py")
    output = tmp_path / "release.zip"
    builder.build(output, root=source)
    with zipfile.ZipFile(output) as archive:
        prefix = "avlite-behavior-hdmap/"
        manifest = json.loads(archive.read(prefix + "SOURCE_MANIFEST.json"))
        assert set(included) <= manifest.keys()
        assert not set(excluded) & manifest.keys()
        assert not any("link" in name for name in manifest)
        assert set(archive.namelist()) == {prefix + p for p in manifest} | {
            prefix + "SOURCE_MANIFEST.json"
        }
        for name, digest in manifest.items():
            assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
        archive.extractall(tmp_path / "extracted")
    extracted = tmp_path / "extracted/avlite-behavior-hdmap"
    assert load_tool("check_repository").check(extracted)[0] == []


def test_release_is_reproducible_and_does_not_overwrite(source, tmp_path):
    builder = load_tool("build_community_release")
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    builder.build(first, root=source)
    for path in source.iterdir():
        os.utime(path, (1_700_000_000, 1_700_000_000))
    builder.build(second, root=source)
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(FileExistsError):
        builder.build(first, root=source)
    with pytest.raises(ValueError, match="outside"):
        builder.build(source / "release.zip", root=source)


def test_repository_check_reports_broken_links_and_exports(source):
    checker = load_tool("check_repository")
    (source / "README.md").write_text(
        "[valid](LICENSE)\n[missing](docs/missing.md)\n"
        "[external](https://example.invalid/page)\n```markdown\n[example](placeholder.md)\n```\n"
        "```bash\npython tools/no-longer-shipped.py\n```\n"
    )
    (source / "__init__.py").write_text('__all__ = ["Missing", "Missing"]\n')
    errors, checked = checker.check(source)
    assert checked == 2
    assert any("missing local target docs/missing.md" in e for e in errors)
    assert any("duplicate exports" in e for e in errors)
    assert any("export Missing is not imported" in e for e in errors)
    assert any("missing CLI script tools/no-longer-shipped.py" in e for e in errors)


def test_repository_check_resolves_encoded_and_reference_links(source):
    checker = load_tool("check_repository")
    (source / "docs").mkdir()
    (source / "docs/a guide.md").write_text("# Guide\n")
    (source / "README.md").write_text(
        '[guide](docs/a%20guide.md#guide)\n[guide](<docs/a guide.md> "Title")\n'
        '[ref]: docs/a%20guide.md "Guide"\n'
    )
    assert checker.check(source) == ([], 3)


def test_review_bundle_is_standalone_and_excludes_private_material(tmp_path):
    builder = load_tool("build_community_release")
    output = tmp_path / "review.zip"
    builder.build(output, review=True)
    with zipfile.ZipFile(output) as archive:
        prefix = "avlite-behavior-hdmap/"
        names = set(json.loads(archive.read(prefix + "SOURCE_MANIFEST.json")))
        assert archive.read(prefix + "README.md") == (builder.ROOT / "docs/review.md").read_bytes()
        assert {"tools/review.py", "scenarios/report.html", "execution/mission.py"} <= names
        assert not any(
            name.startswith(("docs/", "roboev/", "models/", "logs/", "tests/")) for name in names
        )
        assert not any(Path(name).suffix in {".db3", ".mcap", ".npz", ".pt"} for name in names)
        archive.extractall(tmp_path)
    assert load_tool("check_repository").check(tmp_path / prefix)[0] == []


def test_review_requires_new_workspace_and_isolates_the_user_profile(tmp_path, monkeypatch):
    review = load_tool("review")
    monkeypatch.setenv("AVLITE_CONFIG_DIR", "/existing")
    directory = review.workspace(tmp_path / "trial")
    env = review.environment(directory)
    assert Path(env["AVLITE_CONFIG_DIR"]) == directory / "profiles"
    assert Path(env["AVLITE_PLUGINS_DIR"]) == directory / "plugins"
    assert os.environ["AVLITE_CONFIG_DIR"] == "/existing"
    with pytest.raises(FileExistsError):
        review.workspace(directory)


def test_review_rejects_other_bridges_and_checkout_paths():
    review = load_tool("review")
    plugins = {"avlite-behavior-hdmap": str(review.ROOT)}
    config = {
        "c69_apps": {"c62_community_plugins": plugins},
        "c40_execution": {"c40_bridge": "PlanningBasicSim"},
    }
    review.check_profile(config)
    config["c40_execution"]["c40_bridge"] = "CarlaBridge"
    with pytest.raises(ValueError):
        review.check_profile(config)
    config["c40_execution"]["c40_bridge"] = "PlanningBasicSim"
    plugins["avlite-behavior-hdmap"] = "/other"
    with pytest.raises(ValueError):
        review.check_profile(config)


@pytest.fixture
def parking_result():
    states = ["APPROACH", "SETTLING", "SELECT_SPACE", "PARKING", "PARKING", "COMPLETE"]
    history = [
        dict(time=t, state=s, planner="ReferencePathPlanner" if i < 3 else "ParkingPlanner")
        for i, (s, t) in enumerate(zip(states, [0, 7, 8, 8, 9, 30], strict=True))
    ]
    history[3].update(
        reason="parking_path_accepted", space="bay", ego_speed_mps=-0.02, world_speed_mps=0.02
    )
    return dict(passed=True, state="COMPLETE", collisions=0, history=history)


def test_review_requires_a_parking_handover_even_if_goal_was_reached(parking_result):
    review = load_tool("review")
    assert review.check_parking(parking_result) == parking_result["history"][3]
    del parking_result["history"][2]
    with pytest.raises(RuntimeError):
        review.check_parking(parking_result)


@pytest.mark.parametrize(
    "index,key,value",
    [
        (2, "planner", "ParkingPlanner"),
        (3, "planner", "ReferencePathPlanner"),
        (4, "planner", "ReferencePathPlanner"),
        (5, "planner", None),
        (3, "reason", "blocked"),
        (3, "space", ""),
    ],
)
def test_parking_review_rejects_inconsistent_history(parking_result, index, key, value):
    parking_result["history"][index][key] = value
    with pytest.raises(RuntimeError, match="parking.json"):
        load_tool("review").check_parking(parking_result)


@pytest.mark.parametrize("key", ["ego_speed_mps", "world_speed_mps"])
@pytest.mark.parametrize("speed", [None, False, float("nan"), float("inf"), 0.021, -0.021])
def test_parking_review_requires_both_standstill_readings(parking_result, key, speed):
    event = parking_result["history"][3]
    if speed is None:
        del event[key]
    else:
        event[key] = speed
    with pytest.raises(RuntimeError, match=key):
        load_tool("review").check_parking(parking_result)


def test_parking_panel_preserves_transitions_in_one_tick(parking_result):
    gui = load_tool("_review_gui")
    rows = gui.mission_rows(parking_result["history"])
    assert len(rows) == 5
    assert rows[2:4] == [
        ("8.00 s", "SELECT_SPACE", "ReferencePathPlanner"),
        ("8.00 s", "PARKING", "ParkingPlanner"),
    ]
    assert gui.mission_rows([]) == []
