"""Town-map fixture validity, regulatory coverage and synthetic visibility."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def urban():
    spec = importlib.util.spec_from_file_location("urban_loader", ROOT / "tools/_bootstrap.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    plugin = loader.load_plugin()
    return importlib.import_module(plugin.__name__ + ".scenarios.urban_town")


@pytest.fixture(scope="module")
def scenes(urban, tmp_path_factory):
    import avlite

    map_path = Path(avlite.__file__).parent / "data/Town10HD_Opt.xodr"
    if not map_path.is_file():
        pytest.skip("Town10HD map asset is required for these integration checks")
    result = {}
    for case in urban.CASES:
        directory = tmp_path_factory.mktemp(case)
        spec, layout = urban.prepare(map_path, directory, case, 301, 8)
        result[case] = urban.UrbanTownScenario(spec, layout)
    return result


def test_positive_lane_runs_in_traffic_direction(urban):
    lane = SimpleNamespace(id="1", center_line=np.array([[0, 1, 2], [0, 0, 0]]))
    assert urban.directed_lane_path(lane)[:, 0].tolist() == [2, 1, 0]


def test_scene_spawns_are_disjoint_and_routes_keep_moving(urban, scenes):
    for scene in scenes.values():
        actors = scene.actors_at(0)
        bodies = [urban.footprint(a) for a in actors]
        assert not any(a.intersects(b) for i, a in enumerate(bodies) for b in bodies[i + 1 :])
        assert sum(a["id"].startswith("traffic_") for a in actors) >= 6
        for actor in scene.spec.actors:
            if actor.id.startswith("traffic_"):
                line, initial, end = scene.paths[actor.id]
                assert end - initial > actor.speed * scene.spec.duration
                assert line.length > 600


def test_all_route_crossings_have_observations_including_spawn(urban, scenes):
    from avlite.c10_perception.c11_perception_model import PerceptionModel

    scene = scenes["crosswalk_crowd"]
    pm = PerceptionModel(map=scene.map)
    pm.simulation_time = 0
    planner = urban.HDMapBehaviorPlanner(scene.route, pm)
    expected = {r.feature.id for r in planner.route_rules if r.feature.kind.value == "crosswalk"}
    assert expected == set(scene.crossings)
    assert len(expected) >= 5
    assert any(r.route_s < 5 for r in planner.route_rules if r.feature.id in expected)
    observed = scene.create_perception(pm, None).perceive().environment_observation
    assert expected <= {m.map_ref for m in observed.markers}


def test_walkers_really_cross_and_end_outside_crossing_margin(urban, scenes):
    for case in ("crosswalk_crowd", "occluded_crosswalk", "signal_and_dropout"):
        scene = scenes[case]
        area = scene.crossings[scene.target_crossing]
        walkers = [a for a in scene.actors_at(90) if a["kind"] == "pedestrian"]
        assert len(walkers) == 5
        for actor in walkers:
            line, _, _ = scene.paths[actor["id"]]
            assert line.intersects(area)
            assert not urban.footprint(actor).intersects(area.buffer(1.5))


def test_occluded_crossing_is_unknown_until_visible(urban, scenes):
    from avlite.c10_perception.c11_perception_model import PerceptionModel

    scene = scenes["occluded_crosswalk"]
    pm = PerceptionModel(map=scene.map)
    pm.simulation_time = 0
    perception = scene.create_perception(pm, None)
    pm.ego_vehicle.x, pm.ego_vehicle.y = scene.line.coords[0]
    observation = perception.perceive().environment_observation
    target = next(m for m in observation.markers if m.map_ref == scene.target_crossing)
    assert target.occupied is None
    assert all(a.length > 1 for a in pm.agent_vehicles)
    centroid = scene.crossings[scene.target_crossing].centroid
    pm.ego_vehicle.x, pm.ego_vehicle.y = centroid.x, centroid.y
    observation = perception.perceive().environment_observation
    target = next(m for m in observation.markers if m.map_ref == scene.target_crossing)
    assert target.occupied is not None
    assert any(a.length < 1 for a in pm.agent_vehicles)


def test_dropout_does_not_remove_world_actors(scenes):
    from avlite.c10_perception.c11_perception_model import PerceptionModel

    scene = scenes["signal_and_dropout"]
    pm = PerceptionModel(map=scene.map)
    pm.simulation_time = 19
    observation = scene.create_perception(pm, None).perceive().environment_observation
    assert observation.status == "dropout"
    assert pm.agent_vehicles == []
    assert len(scene.truth(None, 19)) >= 11


def test_traffic_moves_through_route_region(scenes):
    scene = scenes["junction_crossflow"]
    assert any(
        line.intersects(scene.line)
        for identity, (line, _, _) in scene.paths.items()
        if identity.startswith("traffic_")
    )
    before = {a["id"]: Point(a["x"], a["y"]) for a in scene.actors_at(0)}
    assert all(before[a["id"]].distance(Point(a["x"], a["y"])) > 1 for a in scene.actors_at(2))


def test_polyline_motion_follows_turns(urban):
    x, y, yaw = urban.pose_at(LineString([(0, 0), (5, 0), (5, 10)]), 8)
    assert (x, y) == (5, 3)
    assert yaw == pytest.approx(np.pi / 2)


def test_detour_crossing_variants_keep_identical_spawns_and_paths(urban, tmp_path):
    import avlite

    detour = importlib.import_module(urban.__package__ + ".urban_detour")
    path = Path(avlite.__file__).parent / "data/Town10HD_Opt.xodr"
    spec, layout = urban.prepare(str(path), tmp_path, "queue_spillback", 821, 10)
    with pytest.raises(ValueError):
        urban.add_detour_walkers(spec, layout, "curb")
    detour.attach_detour(spec, layout, upstream=True)
    from copy import deepcopy

    groups = []
    for mode in ("curb", "together", "staggered"):
        case, config = deepcopy((spec, layout))
        urban.add_detour_walkers(case, config, mode)
        walkers = case.actors[-3:]
        assert config["target_crossing"] == "1139"
        assert [a.start_time for a in walkers] == ([0, 2, 4] if mode == "staggered" else [0, 0, 0])
        polygon = urban.Polygon(
            next(c["polygon"] for c in config["crossings"] if c["id"] == "1139")
        )
        for walker, entry in zip(walkers, config["actors"][-3:]):
            line = LineString(entry["path"])
            assert line.crosses(polygon)
            assert line.interpolate(0).distance(polygon) > 1.9
            assert line.interpolate(line.length).distance(polygon) > 1.9
            assert line.coords[0] == (walker.x, walker.y)
        groups.append((config["actors"], [(a.id, a.x, a.y, a.speed) for a in case.actors]))
        with pytest.raises(ValueError):
            urban.add_detour_walkers(case, config, mode)
    assert groups[0] == groups[1] == groups[2]
