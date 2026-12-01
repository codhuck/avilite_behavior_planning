"""Scenario adapter ownership, failure search, reduction and offline reports."""

import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "scenario_lab_loader", ROOT / "tools/coordinator_demo.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    prefix = loader.plugin.__name__ + ".scenarios."
    return SimpleNamespace(
        **{
            name: importlib.import_module(prefix + name)
            for name in ("schema", "runner", "carla", "campaign", "report", "evaluation")
        }
    )


def case(api, **updates):
    spec, _ = api.schema.load_scenario(ROOT / "data/scenarios/light-and-crossing.yaml")
    data = spec.model_dump()
    data.update(
        duration=2.0,
        actors=[],
        signals=[dict(id="light", initial="Green")],
        criteria=dict(require_completion=False, max_stopped_seconds=2),
    )
    data.update(updates)
    return api.schema.ScenarioSpec.model_validate(data)


def test_carla_requires_explicit_map_generation(api):
    with pytest.raises(ValueError, match="explicit carla options"):
        case(api, backend="carla")
    spec = case(api, backend="carla", carla={})
    with pytest.raises(ValueError, match="generate_opendrive"):
        api.runner.create_backend(spec)
    with pytest.raises(ValueError, match="backend: carla"):
        case(api, carla={})


def test_busy_server_is_never_changed(api, monkeypatch):
    spec = case(api, backend="carla", carla=dict(generate_opendrive=True, port=54321))
    original = Mock()
    original.get_actors.return_value = [SimpleNamespace(id=8, type_id="vehicle.audi.a2")]
    client = Mock()
    client.get_world.return_value = original
    monkeypatch.setattr(api.carla, "probe_server", lambda _: "test-version")
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(Client=lambda *args: client))
    session = api.carla.CarlaSession(spec)
    try:
        with pytest.raises(RuntimeError, match="existing actors"):
            session.start()
    finally:
        session.close()
    client.generate_opendrive_world.assert_not_called()
    client.load_world.assert_not_called()
    original.apply_settings.assert_not_called()
    assert session.lease is None


def test_cleanup_restores_world_even_after_actor_destruction_fails(api):
    session = api.carla.CarlaSession(case(api))
    good, bad = Mock(), Mock()
    good.destroy.return_value = True
    bad.destroy.side_effect = RuntimeError("actor removal failure")
    session.actors = [good, bad]
    session.generated = True
    session.original_map = SimpleNamespace(name="Town10HD_Opt")
    session.original_settings, session.original_weather = object(), object()
    session.client = Mock()
    session.client.get_available_maps.return_value = ["Town10HD_Opt"]
    with pytest.raises(RuntimeError, match="actor removal failure"):
        session.close()
    good.destroy.assert_called_once()
    restored = session.client.load_world.return_value
    restored.apply_settings.assert_called_once_with(session.original_settings)
    restored.set_weather.assert_called_once_with(session.original_weather)


def test_external_tick_is_detected(api):
    session = api.carla.CarlaSession(
        case(api, backend="carla", carla=dict(generate_opendrive=True))
    )
    session.frame = 9
    session.world = Mock()
    session.world.get_snapshot.return_value = SimpleNamespace(frame=10)
    with pytest.raises(RuntimeError, match="another client"):
        session.tick()
    session.world.tick.assert_not_called()


def test_observation_roundoff_never_publishes_future_capture(api):
    world = object.__new__(api.carla.CarlaScenarioWorld)
    world.history = [(37.65, ["previous"]), (37.7, ["current"])]
    now = 37.6999999999999
    stamp, actors = world.observation(now)
    assert stamp <= now and actors == ["previous"]
    assert world.observation(37.7) == (37.7, ["current"])


def test_carla_invalid_control_does_not_advance_world(api):
    world = object.__new__(api.carla.CarlaScenarioWorld)
    world.spec = case(api)
    world.session = Mock()
    world.vehicle = Mock()
    for cmd, dt in (
        (SimpleNamespace(acceleration=1, steer=0), 0.1),
        (SimpleNamespace(acceleration=float("nan"), steer=0), 0.05),
    ):
        with pytest.raises(ValueError):
            world.control_ego_state(cmd, dt)
    world.vehicle.apply_control.assert_not_called()
    world.session.tick.assert_not_called()


def sample(time, x, heading=0, actors=(), speed=2):
    return dict(
        time=time,
        ego=dict(x=x, y=0, heading=heading, length=2, width=1, speed=speed),
        actors=list(actors),
        signals={},
    )


def monitor(api):
    return api.evaluation.ScenarioAudit(
        case(api), LineString([(0, 0), (100, 0)]), {}, {}, box(-10, -10, 110, 10)
    )


def test_closing_ttc_and_comfort_metrics(api):
    audit = monitor(api)
    obstacle = dict(id="car", kind="vehicle", x=10, y=0, heading=0, length=2, width=1, speed=0)
    audit.update(sample(0, 0, actors=[obstacle], speed=1.9))
    audit.update(sample(0.05, 0.1, actors=[obstacle], speed=2))
    audit.update(sample(0.1, 0.2, actors=[obstacle], speed=1.9))
    assert audit.metrics["minimum_closing_ttc_s"] == pytest.approx(3.9)
    assert audit.metrics["max_acceleration_mps2"] == pytest.approx(2)
    assert audit.metrics["max_deceleration_mps2"] == pytest.approx(2)
    assert audit.metrics["max_abs_jerk_mps3"] == pytest.approx(80)
    with pytest.raises(ValueError, match="Non-monotonic"):
        audit.update(sample(0.1, 0.2))


def test_heading_wrap_does_not_invent_a_contact(api):
    audit = monitor(api)
    obstacle = dict(
        id="ped", kind="pedestrian", x=0, y=1, heading=0, length=0.2, width=0.2, speed=0
    )
    audit.update(sample(0, 0, math.pi - 0.01, [obstacle]))
    audit.update(sample(0.05, 0, -math.pi + 0.01, [obstacle]))
    assert audit.metrics["collisions"] == 0


def test_search_finishes_a_pair_and_does_not_treat_runtime_errors_as_counterexamples(
    api, tmp_path, monkeypatch
):
    calls = []

    def run(spec, *args, **kwargs):
        calls.append((spec.seed, spec.strategy))
        return dict(
            passed=False,
            status="failed",
            failures=["collisions: 1 exceeds 0"],
            seed=spec.seed,
            strategy=spec.strategy,
            metrics=dict(collisions=1),
        )

    monkeypatch.setattr(api.campaign, "run_scenario", run)
    result = api.campaign.search(
        ROOT / "data/scenarios/light-and-crossing.yaml", tmp_path / "search", trials=3
    )
    assert len(calls) == 2 and result["trials_executed"] == 1
    assert len(result["counterexamples"]) == 2
    assert not api.campaign.failure_signature(
        dict(status="error", failures=["collisions: bad import"])
    )


def test_report_pairs_do_not_match_unrelated_or_duplicated_cases(api):
    def r(case, strategy, passed):
        return dict(
            case_id=case,
            strategy=strategy,
            passed=passed,
            status="passed" if passed else "failed",
            metrics={},
        )

    rows = [r("same", "a", False), r("same", "b", True), r("other", "a", True)]
    pair = api.report.comparison(rows)["paired"][0]
    assert pair["pairs"] == 1 and pair["improved"] == 1
    rows.append(r("same", "b", True))
    assert api.report.comparison(rows)["paired"][0]["pairs"] == 0


def test_report_escapes_script_and_refuses_directory_escape(api, tmp_path):
    directory = tmp_path / "run"
    api.runner.run_scenario(case(api), directory)
    result = json.loads((directory / "result.json").read_text())
    result["scope"] = '</script><script>alert("bad")</script>'
    (directory / "result.json").write_text(json.dumps(result))
    path = api.report.write_report(directory)
    text = path.read_text()
    assert result["scope"] not in text
    assert "\\u003c/script" in text
    assert (directory / "metrics.csv").exists()
    with pytest.raises(ValueError, match="outside"):
        api.report.child(directory, "../other")


def test_real_failure_reduction_removes_irrelevant_actor(api, tmp_path):
    # A near crossing stays occupied; far-away parked traffic cannot cause the stop.
    spec = case(
        api,
        duration=4,
        criteria=dict(require_completion=False, max_stopped_seconds=0.5),
        actors=[
            dict(id="blocker", kind="pedestrian", x=9, y=-1.75),
            dict(id="irrelevant", kind="vehicle", x=80, y=-5.5, length=4, width=2),
        ],
    )
    baseline = api.runner.run_scenario(spec, tmp_path / "baseline")
    assert not baseline["passed"] and baseline["status"] == "failed"
    result = api.campaign.minimize(
        tmp_path / "baseline/manifest.json", tmp_path / "reduced", max_runs=12
    )
    assert result["preserved"] and result["one_deletion_minimal"]
    assert result["after"]["actors"] == 1
    manifest = json.loads((tmp_path / "reduced/minimal/manifest.json").read_text())
    assert manifest["scenario"]["actors"][0]["id"] == "blocker"
