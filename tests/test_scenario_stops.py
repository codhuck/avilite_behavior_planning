"""Negative traces must fail independently of behavior labels or declared speed."""

import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "stop_test_loader", ROOT / "tools/coordinator_demo.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    prefix = loader.plugin.__name__ + ".scenarios."
    return SimpleNamespace(
        **{
            name: importlib.import_module(prefix + name)
            for name in ("schema", "stops", "evaluation", "runner", "campaign", "basicsim")
        }
    )


def ego(x, speed=0):
    return dict(x=x, y=0, speed=speed, heading=0, length=2, width=1)


def monitor(api, **updates):
    rule = api.schema.StopRequirement(id="stop", hold_seconds=1, **updates)
    return api.stops.StopDwellAudit([rule], {"stop": 10})


def hold(audit, start=0, front=8, ticks=10, speed=0):
    for tick in range(ticks + 1):
        assert not audit.update(start + tick / 10, ego(front - 1, speed), front)


def passage(audit, time=1.1):
    return audit.update(time, ego(9.1, 2), 10.1)[0]


def test_continuous_dwell_and_crossing_interpolation(api):
    audit = monitor(api)
    hold(audit)
    event = passage(audit)
    assert event["passed"]
    assert event["dwell_seconds"] == pytest.approx(1)
    assert event["time"] == pytest.approx(1 + 0.1 * 2 / 2.1)
    assert not audit.update(1.2, ego(10, 2), 11)


@pytest.mark.parametrize("front,speed,ticks", [(8, 0.2, 20), (5, 0, 20), (8, 0, 9)])
def test_rolling_far_and_short_stops_do_not_qualify(api, front, speed, ticks):
    audit = monitor(api)
    hold(audit, front=front, speed=speed, ticks=ticks)
    assert not passage(audit, ticks / 10 + 0.1)["passed"]


def test_interrupted_intervals_are_not_added(api):
    audit = monitor(api)
    hold(audit, ticks=6)
    audit.update(0.7, ego(7.02, 0.2), 8.02)
    hold(audit, start=0.8, front=8.02, ticks=6)
    event = passage(audit, 1.5)
    assert not event["passed"]
    assert event["dwell_seconds"] == pytest.approx(0.6)


def test_motion_cannot_be_hidden_by_zero_reported_speed(api):
    audit = monitor(api)
    for tick in range(15):
        audit.update(tick / 10, ego(6 + tick * 0.1), 7 + tick * 0.1)
    assert not passage(audit, 1.5)["passed"]


def test_retreat_discards_earned_stop_credit(api):
    audit = monitor(api)
    hold(audit)
    audit.update(1.1, ego(4, -2), 5)
    assert not passage(audit, 1.2)["passed"]


def test_second_passage_needs_a_new_stop(api):
    audit = monitor(api)
    hold(audit)
    assert passage(audit)["passed"]
    audit.update(1.2, ego(7, -2), 8)
    assert not passage(audit, 1.3)["passed"]


def test_signs_do_not_share_dwell(api):
    rules = [api.schema.StopRequirement(id=i) for i in ("one", "two")]
    audit = api.stops.StopDwellAudit(rules, {"one": 10, "two": 20})
    hold(audit)
    assert passage(audit)["passed"]
    event = audit.update(1.2, ego(19.1, 3), 20.1)[0]
    assert event["object_id"] == "two" and not event["passed"]


def test_initial_frame_and_late_stop_never_retroactively_serve_a_sign(api):
    audit = monitor(api)
    hold(audit, ticks=0)
    assert not passage(audit, 0.1)["passed"]
    hold(audit, start=0.2, front=10.1, ticks=20)
    assert audit.dwell["stop"] == 0


def test_requirements_and_map_must_match_before_world_creation(api):
    spec, _ = api.schema.load_scenario(ROOT / "data/scenarios/stops-light-and-crossing.yaml")
    with pytest.raises(ValueError, match="STOP-sign IDs"):
        api.runner.create_backend(spec.model_copy(update={"stop_signs": []}))
    with pytest.raises(ValueError, match="STOP requirements"):
        api.stops.StopDwellAudit(spec.stop_signs, {})
    data = spec.model_dump()
    data["stop_signs"].append(data["stop_signs"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        api.schema.ScenarioSpec.model_validate(data)


def test_opposite_direction_stop_is_refused_before_running(api, tmp_path):
    spec, _ = api.schema.load_scenario(ROOT / "data/scenarios/stops-light-and-crossing.yaml")
    path = tmp_path / "wrong-direction.xodr"
    text = (
        Path(spec.map)
        .read_text()
        .replace('dynamic="no" orientation="+"', 'dynamic="no" orientation="-"')
    )
    path.write_text(text)
    with pytest.raises(ValueError, match="driving lane"):
        api.runner.create_backend(spec.model_copy(update={"map": str(path)}))


def test_audit_fails_stop_and_comfort_criteria_despite_success_label(api):
    spec, _ = api.schema.load_scenario(ROOT / "data/scenarios/stops-light-and-crossing.yaml")
    data = spec.model_dump()
    data.update(
        stop_signs=[dict(id="stop")],
        criteria=dict(
            require_completion=False,
            max_acceleration_mps2=1,
            max_deceleration_mps2=1,
            max_abs_jerk_mps3=5,
        ),
    )
    spec = api.schema.ScenarioSpec.model_validate(data)
    audit = api.evaluation.ScenarioAudit(
        spec, LineString([(0, 0), (100, 0)]), {}, {}, box(-10, -10, 110, 10), {"stop": 10}
    )
    for time, x, speed in [(0, 8.8, 1), (0.05, 9.1, 2), (0.1, 9.2, 1)]:
        audit.update(dict(time=time, ego=ego(x, speed), actors=[], behavior="STOP_COMPLETED"))
    result = audit.result()
    assert not result["passed"]
    assert result["metrics"]["stop_sign_violations"] == 1
    assert len(result["failures"]) == 4
    assert api.campaign.failure_signature(dict(status="failed", **result)) == {
        "stop_sign_violations",
        "max_acceleration_mps2",
        "max_deceleration_mps2",
        "max_abs_jerk_mps3",
    }


def test_urban_profile_is_scoped_to_basicsim(api):
    sim = api.basicsim
    spec, _ = api.schema.load_scenario(ROOT / "data/scenarios/stops-light-and-crossing.yaml")
    with pytest.raises(ValueError, match="basicsim_profile"):
        api.schema.ScenarioSpec.model_validate(dict(spec.model_dump(), backend="carla", carla={}))
    default = spec.model_copy(update={"basicsim_profile": None})
    assert type(sim.BasicSimScenario(default).create_controller()) is sim.BehaviorStanleyController
    previous = sim.PluginSettings.max_deceleration
    with sim.isolated_settings(spec):
        assert sim.PluginSettings.max_deceleration == 1.0
    assert sim.PluginSettings.max_deceleration == previous


def test_acceleration_ramp_passes_braking_immediately_and_resets(api, monkeypatch):
    sim = api.basicsim
    ctrl = sim.UrbanSimController()
    car = SimpleNamespace(velocity=2.0)
    commands = iter([1.4, -18.0, 1.4, 1.4])
    monkeypatch.setattr(
        sim.BehaviorStanleyController,
        "control",
        lambda *_: SimpleNamespace(acceleration=next(commands)),
    )
    with pytest.raises(ValueError, match="timestep"):
        ctrl.control(car, control_dt=0.0)
    assert ctrl.control(car, control_dt=0.05).acceleration == pytest.approx(0.125)
    assert ctrl.control(car, control_dt=0.05).acceleration == -18.0
    assert ctrl.control(car, control_dt=0.05).acceleration < 0
    ctrl.reset()
    assert ctrl.control(car, control_dt=0.1).acceleration == pytest.approx(0.25)


@pytest.mark.parametrize("strategy", ["road-rules", "road-tree"])
def test_real_two_stop_route_is_audited(tmp_path, strategy):
    result = run_cli("stops-light-and-crossing", tmp_path / strategy, strategy, 0)
    assert result["passed"], result["failures"]
    assert result["metrics"]["max_deceleration_mps2"] <= 3.0
    assert result["metrics"]["max_acceleration_mps2"] <= 1.5
    passages = [e for e in result["events"] if e["kind"] == "stop_sign_passage"]
    assert {e["object_id"] for e in passages} == {"stop-east", "stop-west"}
    assert all(e["passed"] and e["dwell_seconds"] >= 1 - 1e-8 for e in passages)


def test_stricter_independent_dwell_contract_reveals_real_planner_limit(tmp_path):
    result = run_cli("stops-strict-dwell", tmp_path / "strict", "road-rules", 1)
    assert result["status"] == "failed" and result["metrics"]["completed"]
    assert result["metrics"]["stop_sign_violations"] == 2


def run_cli(name, output, strategy, exit_code):
    # Other tests load plugin aliases that replace AVLite's global registries.
    # A real run needs a single plugin identity, as in the installed CLI process.
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/run_scenarios.py"),
            "run",
            str(ROOT / f"data/scenarios/{name}.yaml"),
            "--strategy",
            strategy,
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == exit_code, run.stdout + run.stderr
    return json.loads((output / "result.json").read_text())
