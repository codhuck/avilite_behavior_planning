"""CARLA urban adapter contracts without starting a simulator."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location("town_carla_loader", ROOT / "tools/_bootstrap.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    plugin = loader.load_plugin()
    return importlib.import_module(plugin.__name__ + ".scenarios.urban_carla")


@pytest.mark.parametrize("profile", ["baseline", "urban"])
def test_town_profile_is_local_to_the_episode(api, monkeypatch, profile):
    def init_town(self, spec, layout):
        self.spec = spec
        self.route = NS(path=[(0, 0), (40, 0)])

    monkeypatch.setattr(api.UrbanTownScenario, "__init__", init_town)
    spec = NS(backend="carla", carla=NS())
    scene = api.UrbanCarlaScenario(spec, dict(case="crosswalk_crowd", control_profile=profile))
    controller = scene.create_controller()
    assert isinstance(controller, api.UrbanSimController) == (profile == "urban")
    assert controller.ego_min_acceleration == -4.0
    assert controller.ego_max_acceleration == 1.4
    previous = api.PluginSettings.max_deceleration

    def unavailable(session):
        assert api.PluginSettings.max_deceleration == (1.0 if profile == "urban" else previous)
        raise RuntimeError("CARLA unavailable")

    monkeypatch.setattr(api.TownSession, "start", unavailable)
    with pytest.raises(RuntimeError, match="CARLA unavailable"), scene.create_world(None):
        pytest.fail("An unavailable server should not yield a world")
    assert api.PluginSettings.max_deceleration == previous


def test_actual_signal_state_replaces_scripted_observation(api):
    from avlite.c10_perception.c11_perception_model import PerceptionModel

    schema = importlib.import_module(api.__package__ + ".schema")
    spec = schema.ScenarioSpec(
        name="junction", map="map", route="route", signals=[schema.Signal(id="959", initial="Red")]
    )
    scene = NS(spec=spec, crossings={})
    pm = PerceptionModel()
    pm.simulation_time = 0
    world = NS(observation=lambda t: (t, []), signal_states=lambda: {"959": "Green"})
    observed = api.TownCarlaPerception(pm, scene, world).perceive().environment_observation
    assert observed.markers[0].state == "Green"


def test_control_ticks_physics_and_records_measured_actors(api):
    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    commands, signals = [], []
    world.spec = NS(dt=0.1, actors=[])
    world.scene = NS()
    world.api = NS(
        VehicleControl=lambda **kw: kw,
        command=NS(ApplyVehicleControl=lambda actor, control: control),
    )
    world.vehicle = NS(
        id=7,
        apply_control=commands.append,
        get_control=lambda: NS(throttle=0, brake=0.05, gear=1, manual_gear_shift=True),
    )
    world.actuation = api.AccelerationTracker()
    world.get_ego_state = lambda: NS(velocity=3.0)
    world.max_steer = 0.7
    world.tick_index = 4
    world.history = [(0.4, [])]
    ticks = []

    def send(batch, tick):
        assert tick is False and not ticks
        commands.extend(batch)
        return [NS(error=None)]

    world.session = NS(tick=lambda: ticks.append(1), client=NS(apply_batch_sync=send))
    world.actor_states = lambda: [{"id": "measured", "x": 123}]
    world.set_signals = signals.append
    world.drain_images = lambda: None
    world.guard_background_traffic = lambda now: None
    world.control_ego_state(NS(acceleration=-3, steer=0.35), dt=0.1)
    assert ticks == [1] and world.tick_index == 5
    assert signals == [0.5]
    assert commands[0]["throttle"] == 0
    assert 0 < commands[0]["brake"] < 0.5
    assert commands[0]["steer"] == -0.5
    assert world.last_control["acceleration_command"] == -3
    assert world.last_control["applied_brake"] == 0.05
    assert world.last_control["applied_gear"] == 1
    assert world.history[-1] == (0.5, [{"id": "measured", "x": 123}])
    with pytest.raises(ValueError, match="timestep"):
        world.control_ego_state(NS(acceleration=0, steer=0), dt=0.05)


def test_missing_actor_invalidates_environment(api):
    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.spec = NS(actors=[NS(id="walker", kind="pedestrian")])
    world.npcs = {"walker": NS(is_alive=False)}
    world.environment_failures = []
    with pytest.raises(RuntimeError, match="Lost physical actor"):
        world.actor_states()
    assert world.environment_failures == ["lost_actor:walker"]


def test_contact_log_identifies_both_participants(api):
    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.contacts, world.traffic_contacts = [], []
    world.actor_names, world.start_frame, world.spec = {17: "walker_0"}, 100, NS(dt=0.1)
    event = NS(
        frame=112,
        other_actor=NS(id=17, type_id="walker.pedestrian.0001"),
        normal_impulse=NS(length=lambda: 42),
    )
    world.record_contact("traffic_3", event)
    assert world.contacts == []
    assert world.traffic_contacts[0]["participant"] == "traffic_3"
    assert world.traffic_contacts[0]["other"] == "walker_0"
    assert world.traffic_contacts[0]["time"] == pytest.approx(1.2)


def test_collision_sensor_can_fail_an_otherwise_clear_geometry_audit(api, monkeypatch):
    monkeypatch.setattr(
        api.UrbanTownScenario,
        "run",
        lambda self, emit: dict(
            passed=True, failures=[], collision_sensor_events=[dict(other="static.wall")]
        ),
    )
    scene = api.UrbanCarlaScenario.__new__(api.UrbanCarlaScenario)
    scene._failure_info = {}
    result = scene.run(lambda frame: None)
    assert result["passed"] is False
    assert "sensor" in result["failures"][0]


def test_same_town_cleanup_restores_settings_without_regenerating_map(api):
    session = api.TownSession(NS())
    calls = []
    session.actors = [NS(id=1, is_alive=True, destroy=lambda: calls.append("destroy") or True)]
    session.generated = True
    session.map_changed = False
    session.original_settings, session.original_weather = "settings", "weather"
    session.world = NS(apply_settings=calls.append, set_weather=calls.append)
    session.close()
    assert calls == ["destroy", "settings", "weather"]


def test_camera_lag_is_recorded_without_fabricating_physics_frames(api):
    import io
    import queue

    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.images = queue.Queue()
    world.images.put(NS(frame=10, raw_data=b"first"))
    world.images.put(NS(frame=11, raw_data=b"second"))
    world.encoder = NS(stdin=io.BytesIO())
    world.camera_frames, world.frames_written = [], 0
    world.drain_images(timeout=0)
    assert world.camera_frames == [10, 11]
    assert world.encoder.stdin.getvalue() == b"firstsecond"
    world.images.put(NS(frame=10, raw_data=b"bad"))
    with pytest.raises(RuntimeError, match="order"):
        world.drain_images(timeout=0)


def test_encoder_failure_still_restores_traffic_manager_and_signals(api):
    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    calls = []
    world.drain_images = lambda timeout: None
    world.camera = NS(stop=lambda: calls.append("camera"))
    world.encoder = NS(stdin=NS(close=lambda: None), wait=lambda timeout: 1)
    world.npcs = {}
    world.tm = NS(set_synchronous_mode=lambda v: calls.append(("tm", v)))
    light = NS(
        is_alive=True,
        set_state=lambda v: calls.append(("light", v)),
        freeze=lambda v: calls.append(("frozen", v)),
    )
    world.light_originals = [(light, "Red", False)]
    with pytest.raises(RuntimeError, match="encoding"):
        world.close()
    assert calls == ["camera", ("tm", False), ("light", "Red"), ("frozen", False)]


@pytest.mark.parametrize("free", [False, True])
def test_traffic_route_on_start_and_after_hold(api, free):
    from unittest.mock import Mock

    from shapely.geometry import LineString

    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.tm = Mock()
    world.api = NS(Location=NS)
    world.scene = NS(free_traffic=free, paths={"traffic_0": (LineString([(0, 0), (32, 0)]), 1, 32)})
    spec = NS(id="traffic_0", speed=5)
    actor = object()
    for progress in (1, 13):
        world.traffic_progress = {spec.id: progress}
        world.tm.reset_mock()
        world.configure_traffic(actor, spec)
        world.tm.auto_lane_change.assert_called_once_with(actor, free)
        world.tm.ignore_vehicles_percentage.assert_called_once_with(actor, 0)
        world.tm.ignore_walkers_percentage.assert_called_once_with(actor, 0)
        if free:
            world.tm.set_path.assert_not_called()
        else:
            assert world.tm.set_path.call_args.args[1][0].x == progress + 3


def test_long_queue_retains_physical_actor_and_restores_policy(api):
    from unittest.mock import Mock, call

    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    key = "traffic_0"
    actor = Mock()
    state = dict(id=key, kind="vehicle", speed=0.0)
    world.history = [(0, [state])]
    world.npcs = {key: actor}
    world.api = NS(VehicleControl=NS, command=NS(ApplyVehicleControl=lambda i, c: (i, c)))
    world.session = NS(client=Mock())
    world.session.client.apply_batch_sync.return_value = [NS(error="")]
    world.scene = NS(free_traffic=True)
    world.spec = NS(duration=180, carla=NS(port=2290), actors=[NS(id=key)])
    world.traffic_guard_events = []
    world.idle_since, world.traffic_clear_since, world.traffic_holds = {}, {}, set()
    world.configure_traffic = Mock()
    world.guard_background_traffic(0)
    state["speed"] = 1
    world.guard_background_traffic(55)
    state["speed"] = 0
    world.guard_background_traffic(60)
    actor.set_autopilot.assert_not_called()
    world.guard_background_traffic(120)
    actor.set_autopilot.assert_called_once_with(False, 8290)
    batch, tick = world.session.client.apply_batch_sync.call_args.args
    assert not tick and batch[0][0] == actor.id and batch[0][1].brake > 0
    world.guard_background_traffic(120.1)
    assert world.session.client.apply_batch_sync.call_count == 2
    world.guard_background_traffic(121)
    assert actor.set_autopilot.call_args_list == [call(False, 8290), call(True, 8290)]
    world.configure_traffic.assert_called_once_with(actor, world.spec.actors[0])
    assert [e["action"] for e in world.traffic_guard_events] == ["idle_hold", "resume"]
    actor.destroy.assert_not_called()


@pytest.mark.parametrize("mode", ["curb", "together", "staggered"])
def test_walkers_use_same_ego_relative_trigger(api, mode):
    from shapely.geometry import box

    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.crossing_trigger = None
    world.scene = NS(
        walker_trial=dict(mode=mode, trigger_distance_m=20),
        crossings={"x": box(0, 0, 10, 2)},
        target_crossing="x",
    )
    walker = NS(start_time=2 if mode == "staggered" else 0)
    world.trigger_walkers(50, dict(x=-21, y=1))
    assert not world.walker_ready(walker, 50)
    world.trigger_walkers(60, dict(x=-20, y=1))
    world.trigger_walkers(61, dict(x=-19, y=1))
    assert world.crossing_trigger == 60
    assert world.walker_ready(walker, 60) == (mode == "together")
    assert world.walker_ready(walker, 62) == (mode != "curb")
    world.scene.walker_trial = None
    assert world.walker_ready(walker, 3)


@pytest.mark.parametrize("replies", [[], [NS(error="invalid actor")]])
def test_background_brakes_need_acknowledgement(api, replies):
    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    world.session = NS(client=NS(apply_batch_sync=lambda commands, tick: replies))
    world.api = NS(command=NS(ApplyVehicleControl=lambda i, c: (i, c)), VehicleControl=NS)
    world.traffic_holds = {"traffic_1"}
    world.npcs = {"traffic_1": NS(id=7)}
    with pytest.raises(RuntimeError, match="not acknowledged"):
        world.brake_held_vehicles()


def test_queue_hold_uses_approach_direction_and_width(api):
    from shapely.geometry import box

    crossing = box(10, 0, 12, 8)
    vehicle = dict(x=0, y=-0.5, heading=0, speed=0, width=2, length=4)
    assert api.approaching_crosswalk(vehicle, crossing)
    assert not api.approaching_crosswalk(dict(vehicle, y=-2), crossing)
    assert not api.approaching_crosswalk(dict(vehicle, heading=3.14), crossing)
    assert not api.approaching_crosswalk(dict(vehicle, x=-15), crossing)
    assert api.approaching_crosswalk(dict(vehicle, x=-15, speed=10), crossing)


def test_background_car_stays_braked_until_last_walker_clears(api):
    from unittest.mock import Mock

    from shapely.geometry import box

    world = api.TownCarlaWorld.__new__(api.TownCarlaWorld)
    key = "traffic_4"
    car = dict(id=key, kind="vehicle", speed=0, heading=0, length=4, width=2, x=0, y=0)
    # The stopped car's short prediction cannot reach the far side of the crossing.
    person = dict(
        id="walker_1", kind="pedestrian", speed=0, heading=0, length=0.6, width=0.6, x=14, y=6
    )
    world.history = [(0, [car, person])]
    world.npcs = {key: Mock()}
    world.scene = NS(
        walker_trial={"mode": "staggered"},
        free_traffic=True,
        target_crossing="x",
        crossings={"x": box(13, -6, 15, 7)},
    )
    world.spec = NS(duration=180, carla=NS(port=2290), actors=[NS(id=key)])
    world.idle_since, world.traffic_clear_since, world.traffic_holds = {}, {}, set()
    world.traffic_guard_events = []
    world.configure_traffic = Mock()
    world.brake_held_vehicles = Mock()
    assert api.pedestrian_conflicts(dict(car, speed=2), [person]) == []
    for t in [0, 1, 2]:
        world.guard_background_traffic(t)
        assert key in world.traffic_holds
    person["y"] = 9
    world.guard_background_traffic(3)
    world.guard_background_traffic(3.7)
    assert key in world.traffic_holds and world.brake_held_vehicles.call_count == 5
    world.guard_background_traffic(3.9)
    assert key not in world.traffic_holds
    assert [e["action"] for e in world.traffic_guard_events] == ["yield", "resume"]
