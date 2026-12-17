"""Passenger missions with the actual AVLite planner and synthetic campus."""

import importlib
import importlib.util
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def api():
    spec = importlib.util.spec_from_file_location(
        "passenger_bootstrap", Path(__file__).resolve().parents[1] / "tools/_bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def load(name):
        return importlib.import_module(module.load_plugin().__name__ + "." + name)

    return SimpleNamespace(
        sim=load("scenarios.passenger_campus"),
        m=load("missions.passenger"),
        language=load("missions.passenger_language"),
        routes=load("planning.passenger_routes"),
    )


@pytest.fixture
def planner(api):
    with api.sim.shuttle_settings():
        ride = api.sim.Ride(api.sim.campus())
        ride.plan.scene = api.sim.Scene(0)
        ride.plan.pm.simulation_time = 0.0
        try:
            yield ride.plan
        finally:
            ride.close()


@pytest.mark.parametrize(
    "text,kind",
    [
        ("Высади у главного и у второго входа", "ask"),
        ("Припаркуйся возле белой машины", "ask"),
        ("Не паркуйся", "stop"),
        ("Не хочу ехать напротив", "ask"),
        ("Высади меня у главного входа, мне нельзя опоздать", "ask"),
        ("Припаркуйся возле красной машины", "ask"),
        ("Высади меня к 09:12", "ask"),
        ("Высади меня у второго входа к 25:11", "ask"),
        ("Стой, лучше напротив", "stop"),
        ("Почему остановились?", "why"),
    ],
)
def test_unknown_intent(api, text, kind):
    site = api.sim.campus()
    cmd = api.m.parse(text, site.entrances, site.bays, colors={"north": "white", "south": "white"})
    assert cmd.kind == kind and not cmd.trip


def test_contract_and_permissions(api):
    site = api.sim.campus()
    cmd = api.m.parse(
        "Высади у главного входа к 09:02, потом припаркуйся до 09:05, если занято найди другое место, но сначала спроси",
        site.entrances,
        site.bays,
    )
    assert cmd.trip == api.m.Trip("main", True, False, 120, 300)
    for args in [dict(park_by=float("nan")), dict(version=0), dict(on_silence="pick_any")]:
        with pytest.raises(ValueError):
            api.m.Trip("main", True, **args)


def test_clarify(planner):
    assert not planner.submit("Высади меня у главного входа, мне нельзя опоздать", message_id=1)
    assert not planner.trip
    assert planner.submit("09:02", message_id=2)
    assert planner.trip.drop_by == 120
    assert not planner.submit("Стой", message_id=2)
    assert planner.state == "APPROACH"
    assert planner.submit("Стой", message_id=3)
    assert max(planner.replan().velocity) == 0
    assert planner.state == "CANCELLED"


def test_late_reply_and_worker(api, planner):
    assert planner.start(api.m.Trip("main", True))
    planner.worker.job.result(timeout=4)
    assert planner.worker.poll(2) is None
    planner.scene = api.sim.Scene(0, (api.sim.box(41, 4, 45, 6),))
    planner.pm.simulation_time = 0
    planner.replan()
    assert planner.offer
    assert not planner.submit("да", version=1, message_id=1, offer_id=1)
    assert not planner.submit("второй вход", version=1, message_id=2, offer_id=0)
    assert not planner.submit("второй вход", version=0, message_id=3, offer_id=1)
    planner.now = 10.01
    assert not planner.submit("второй вход", version=1, message_id=4, offer_id=1)
    assert planner.reply is None


def test_receipt_uses_advanced_clock_between_replans(api, planner):
    assert planner.start(api.m.Trip("main", False, drop_by=100))
    planner.worker.job.result(timeout=4)
    planner.scene = api.sim.Scene(0, (api.sim.box(41, 4, 45, 6),))
    planner.replan()
    planner.pm.simulation_time = planner.offer["expires"] + 0.05
    assert not planner.submit("второй вход", version=1, message_id=1, offer_id=1)
    assert planner.reply is None
    assert planner.log.events[-1]["reason"] == "obsolete_offer"


def test_why_and_replay(api, planner):
    planner.start(api.m.Trip("main", False))
    planner.scene = api.sim.Scene(0, pedestrian_m=12, passing_forbidden=True)
    planner.pm.simulation_time = 0
    planner.replan()
    idx = planner.log.events[-1]["index"]
    assert "12.0" in planner.submit("Почему остановились?", message_id=0)["facts"]["answer"]
    assert "запрещён" in planner.submit("Почему нельзя объехать?", message_id=1)["facts"]["answer"]
    planner.pm.simulation_time = 2
    assert max(planner.replan().velocity) == 0
    assert planner.submit("Почему нельзя объехать?", message_id=2)["reason"] == "unknown"
    assert (
        "12.0" in planner.submit("Почему остановились?", message_id=3, index=idx)["facts"]["answer"]
    )
    assert api.m.Journal.replay(planner.log.events) == planner.trip
    rows = deepcopy(planner.log.events)
    rows[idx]["facts"]["distance"] = 17
    with pytest.raises(ValueError):
        api.m.Journal.replay(rows)


def test_sensor_limits(api, planner):
    planner.start(api.m.Trip("main", False))
    planner.worker.job.result(timeout=3)
    planner.pm.simulation_time = 0
    for visible, cap in [(1, 0), (4, 0.4)]:
        planner.scene = api.sim.Scene(0, visible_m=visible)
        assert max(planner.replan().velocity) == cap
    with pytest.raises(ValueError):
        api.sim.Scene(0, pedestrian_m=-1)


def test_repeated_change(api):
    updates = []

    def edit(p, scene):
        if p.state == "PARKING" and p.progress() > 0.3 and not updates:
            updates.append(
                p.submit("Стой, лучше напротив", message_id="one", version=p.trip.version)
            )
        if p.state == "RETURNING" and len(updates) == 1:
            updates.append(p.submit("Лучше напротив", message_id="two", version=p.trip.version))

    r = api.sim.run(parking="parallel", live=edit)
    assert updates == [True, True]
    assert r["state"] == "COMPLETE" and r["bay"] == "north"
    assert not (r["contacts"] or r["outside"])


def test_mixed_types(api):
    site = api.sim.campus()
    replacement = api.sim.campus("perpendicular_reverse").bays["south"]
    site = replace(site, bays={**site.bays, "south": replacement})
    result = api.sim.run(
        site=site,
        parking="mixed",
        command=api.m.Trip(None, True, parking_type="perpendicular_reverse"),
    )
    assert result["state"] == "COMPLETE" and result["bay"] == "south"


def test_no_model_authority(api):
    model = api.language.IntentModel()
    site = api.sim.campus()
    assert model.suggest("поставь машину на стоянку", site.entrances, site.bays).kind == "ask"
    assert model.suggest("Стой", site.entrances, site.bays).kind == "stop"


def test_painted_bays_require_ground_coverage(api):
    import math

    import numpy as np

    painted = importlib.import_module(
        api.routes.__package__.rsplit(".", 1)[0] + ".parking.painted_bays"
    )
    v, u = np.indices((720, 1280))
    y = 2.4 * 640 / np.maximum(1, v - 360)
    x = (u - 640) * y / 640
    bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    bgr[(y >= 8) & (y <= 14) & (abs(abs(x) - 1.7) < 0.065)] = 245
    cloud = np.array(
        [(x, y, 0.0) for x in np.linspace(-1.45, 1.45, 15) for y in np.linspace(8, 14, 22)]
    )

    def inspect(pts):
        return painted.marked_spaces(
            pts, bgr, origin=(0, 0, 2.4), aisle_y=0, side=1, yaw=math.pi / 2, fov=90
        )[0]

    spaces = inspect(cloud)
    assert len(spaces) == 1
    assert next(iter(spaces.values())).goal[:2] == pytest.approx((0, 11), abs=0.20)
    world = painted.marked_spaces(
        cloud + [80.0, 0.0, 0.0],
        bgr,
        origin=(80, 0, 2.4),
        aisle_y=0,
        side=1,
        yaw=math.pi / 2,
        fov=90,
    )[0]
    result = api.sim.run(
        site=replace(api.sim.campus(), bays=world), parking="paint", command=api.m.Trip(None, True)
    )
    assert result["state"] == "COMPLETE" and result["bay"] in world
    assert not result["contacts"] and not result["outside"]
    assert not inspect(cloud[cloud[:, 1] < 11])
    assert not inspect(np.vstack((cloud, [0.2, 10.5, 0.45])))
    bgr[:] = 255
    assert not inspect(cloud)


def test_stop_after_motion_and_sensor_loss(api, planner):
    planner.start(api.m.Trip("main", False))
    planner.worker.job.result(timeout=3)
    planner.ego.velocity = 0.09
    planner.state = "TO_DROP"
    planner.ego.x, planner.ego.y = planner.site.stops["main"]
    planner.ego.y += 0.08
    assert max(planner.drive(api.routes.branches(planner.site)["main"][0]).velocity) == 0
    assert not planner.dropped
    assert planner.submit("Стой", message_id="stop")
    planner.scene = None
    planner.replan()
    assert planner.state == "STOPPING"
    planner.ego.velocity = 0
    planner.replan()
    assert planner.state == "CANCELLED"


def test_approved_offer_rechecked_before_commit(api, planner):
    planner.start(api.m.Trip("main", False))
    planner.worker.job.result(timeout=3)
    main = api.sim.box(41, 4, 45, 6)
    east = api.sim.box(43, -6, 47, -4)
    planner.scene = api.sim.Scene(0, (main,))
    planner.replan()
    assert planner.submit("второй вход", message_id="a", version=1, offer_id=1)
    planner.scene = api.sim.Scene(0, (main, east))
    planner.replan()
    assert planner.target == "main" and planner.offer["id"] == 2
    assert list(planner.offer["options"]) == ["central"]
    assert planner.submit("да", message_id="b", version=1, offer_id=2)
    planner.replan()
    assert planner.target == "central" and planner.trip.version == 2


def test_legacy_adapter_never_widens_the_contract(api):
    legacy = importlib.import_module(api.m.__package__ + ".legacy_ride")
    contract = legacy.MissionContract(("B", "C"), ("N",), 120.0)
    translations = dict(drops={"B": "main", "C": "east"}, parks={"N": "north"})
    site, trip = legacy.adapt_contract(contract, api.sim.campus(), **translations)
    assert set(site.stops) == {"main", "east"} and set(site.bays) == {"north"}
    assert trip.park_by == 120 and trip.alternative_allowed
    with pytest.raises(ValueError):
        legacy.adapt_contract(contract, api.sim.campus(), drops={"B": "main"}, parks={"N": "north"})
    result = api.sim.run(site=site, command=trip)
    assert (
        result["state"] == "COMPLETE" and result["entrance"] == "east" and result["bay"] == "north"
    )


@pytest.mark.parametrize("pause", ["crossing", "stale"])
@pytest.mark.parametrize("closed", [False, True])
def test_on_time_reply_survives_yield_but_route_is_rechecked(api, planner, pause, closed):
    assert planner.start(api.m.Trip("main", False, drop_by=100))
    planner.worker.job.result(timeout=4)
    main = api.sim.box(41, 4, 45, 6)
    east = api.sim.box(43, -6, 47, -4)
    planner.scene = api.sim.Scene(0, (main,))
    planner.replan()
    planner.now = planner.pm.simulation_time = 10
    planner.scene = (
        api.sim.Scene(10, (main,), pedestrian_m=8)
        if pause == "crossing"
        else api.sim.Scene(9, (main,))
    )
    assert planner.submit("второй вход", message_id="1", version=1, offer_id=1)
    assert max(planner.replan().velocity) == 0
    assert planner.target == "main"
    planner.pm.simulation_time = 12
    planner.scene = api.sim.Scene(12, (main, east) if closed else (main,))
    planner.replan()
    assert planner.reply is None
    assert planner.target == ("main" if closed else "east")
    reasons = [e["reason"] for e in planner.log.events]
    assert "no_reply" not in reasons and "late_processing" not in reasons
    assert ("unavailable_after_reply" in reasons) == closed
    assert api.sim.Journal.replay(planner.log.events) == planner.trip


@pytest.fixture
def waiting_exit(api, planner):
    planner.start(api.m.Trip("main", False, drop_by=100))
    planner.worker.job.result(timeout=4)
    planner.replan()
    planner.commit("main")
    planner.scene = api.sim.Scene(0, occupied_exits=("main",), blocked_exits=("main",))
    assert max(planner.replan().velocity) == 0
    assert planner.offer["diversion"]
    assert "main" not in planner.offer["options"]
    return planner


def test_exit_confirm_after_yield(api, waiting_exit):
    p = waiting_exit
    assert "занят" in p.submit("Почему остановились?", message_id=8)["facts"]["answer"]
    assert p.submit("второй вход", offer_id=p.serial, version=1, message_id=9)
    p.scene = replace(p.scene, pedestrian_m=3)
    assert max(p.replan().velocity) == 0
    assert p.target == "main"
    p.pm.simulation_time = 11
    p.scene = replace(p.scene, stamp=11, pedestrian_m=None)
    p.replan()
    assert p.target == "east" and p.trip.version == 2 and not p.offer
    assert api.m.Journal.replay(p.log.events) == p.trip


def test_exit_alternative_no_longer_free(waiting_exit):
    p = waiting_exit
    assert p.submit("второй вход", offer_id=p.serial, version=1, message_id=9)
    p.scene = replace(p.scene, occupied_exits=("main", "east", "central"))
    assert max(p.replan().velocity) == 0
    assert p.target == "main" and not p.offer and not p.reply
    assert p.log.events[-1]["reason"] == "unavailable_after_reply"
    p.scene = replace(p.scene, occupied_exits=(), blocked_exits=())
    assert max(p.replan().velocity) > 0
    assert p.target == "main"


def test_exit_no_consent_no_change(waiting_exit):
    p = waiting_exit
    assert p.submit("нет", offer_id=p.serial, version=1, message_id=9)
    for _ in range(3):
        assert max(p.replan().velocity) == 0
        assert not p.offer and p.target == "main"
    assert p.serial == 1


def test_exit_withdraw_and_old_id(waiting_exit):
    p = waiting_exit
    old = p.serial
    p.scene = replace(p.scene, occupied_exits=("main", "east"))
    p.replan()
    assert p.serial > old
    assert set(p.offer["options"]) == {"central"}
    assert not p.submit("третий вход", offer_id=old, version=1, message_id=9)
    p.scene = replace(p.scene, occupied_exits=(), blocked_exits=())
    p.replan()
    assert p.offer is None and p.target == "main"


def test_exit_stop_and_late_answer(waiting_exit):
    p = waiting_exit
    p.pm.simulation_time = 10.1
    p.scene = replace(p.scene, stamp=10.1)
    assert not p.submit("второй вход", offer_id=p.serial, version=1, message_id=12)
    assert max(p.replan().velocity) == 0 and not p.offer
    p.submit("Стой", message_id=13)
    assert max(p.replan().velocity) == 0 and p.state == "CANCELLED"


def test_exit_after_fork_does_not_switch(waiting_exit):
    p = waiting_exit
    assert p.submit("второй вход", offer_id=p.serial, version=1, message_id=9)
    p.ego.x = p.site.fork + 0.2
    p.replan()
    assert p.target == "main" and not p.offer and not p.reply


def test_exit_missing_snapshot_and_clock_jump(waiting_exit):
    p = waiting_exit
    p.scene = replace(p.scene, occupied_exits=None, blocked_exits=())
    assert max(p.replan().velocity) == 0
    assert p.target == "main"
    p.pm.simulation_time = 12
    p.scene = replace(p.scene, stamp=12, occupied_exits=("main",))
    assert max(p.replan().velocity) == 0
    assert not p.offer
    p.scene = replace(p.scene, occupied_exits=())
    assert max(p.replan().velocity) > 0 and p.target == "main"


def test_exit_recheck_at_shared_stop_line(waiting_exit):
    p = waiting_exit
    p.last_switch_station = p.site.fork + 2
    p.ego.x = p.site.fork + 1.3
    assert p.submit("второй вход", offer_id=p.serial, version=1, message_id=3)
    p.choices = lambda: {"east": 12.0}
    assert not p.review_exit()
    assert p.target == "east" and not p.offer


def test_exit_only_verified_entrance_and_timeout(api, planner):
    p = planner
    p.start(api.m.Trip("main", False, on_silence="hold"))
    p.worker.job.result(timeout=4)
    p.replan()
    p.commit("main")
    p.scene = api.sim.Scene(0, occupied_exits=("main", "east", "central"), blocked_exits=("main",))
    assert max(p.replan().velocity) == 0 and not p.offer
    p.scene = replace(p.scene, occupied_exits=("main", "east"))
    assert max(p.replan().velocity) == 0 and set(p.offer["options"]) == {"central"}
    p.pm.simulation_time = 10.5
    p.scene = replace(p.scene, stamp=10.5)
    assert max(p.replan().velocity) == 0 and p.state == "ASSISTANCE"


def test_scene_rejects_unobserved_blockage(api):
    with pytest.raises(ValueError, match="occupied"):
        api.sim.Scene(0, occupied_exits=("east",), blocked_exits=("main",))


@pytest.fixture
def near_request(api, planner):
    p = planner
    p.start(api.m.Trip("main", False, drop_by=35, alternative_allowed=True))
    p.worker.job.result(timeout=4)
    p.replan()
    p.commit("main")
    p.routes["bay"] = p.routes["east"]
    p.scene = api.sim.Scene(0, near_stop=api.routes.NearStop("bay", 7, 28, "signal_delay"))
    assert max(p.replan().velocity) == 0
    assert p.offer["near_stop"] and p.offer["expires"] == 7 and p.target == "main"
    return p


def test_near_stop_consent_after_yield(api, near_request):
    p = near_request
    assert p.submit("да", offer_id=p.serial, version=1, message_id=51)
    p.scene = replace(p.scene, pedestrian_m=4)
    assert max(p.replan().velocity) == 0 and p.target == "main"
    p.scene = replace(p.scene, pedestrian_m=None)
    p.replan()
    assert p.target == "bay" and p.trip.version == 2
    assert api.m.Journal.replay(p.log.events).drop_by == 35


@pytest.mark.parametrize("change", ["passed", "occupied", "expired", "withdrawn"])
def test_recheck_early_drop_off(near_request, change):
    p = near_request
    assert p.submit("да", offer_id=p.serial, version=1, message_id=52)
    if change == "passed":
        p.ego.x = 8
    elif change == "occupied":
        p.scene = replace(p.scene, unknown=("bay",))
    elif change == "expired":
        p.pm.simulation_time = 8
        p.scene = replace(p.scene, stamp=8)
    else:
        p.scene = replace(p.scene, near_stop=None)
    p.replan()
    assert p.trip.entrance == "main" and p.reply is None and not p.near_committed
    assert any(e["reason"] == "near_stop_unavailable" for e in p.log.events)


@pytest.mark.parametrize("response", ["нет", None])
def test_near_stop_requires_consent(near_request, response):
    p = near_request
    if response:
        assert p.submit(response, offer_id=p.serial, version=1, message_id=54)
    else:
        p.pm.simulation_time = 7.05
        p.scene = replace(p.scene, stamp=7.05)
    p.replan()
    p.replan()
    assert not p.offer and p.trip.entrance == "main" and p.near_declined


def test_near_stop_obstructed_after_commit(near_request):
    p = near_request
    assert p.submit("да", offer_id=p.serial, version=1, message_id=56)
    p.replan()
    p.scene = replace(p.scene, near_stop=None, occupied_exits=("bay",))
    assert max(p.replan().velocity) == 0
    assert p.log.events[-1]["reason"] == "bay_occupied"
    p.scene = replace(p.scene, occupied_exits=())
    assert max(p.replan().velocity) > 0


def test_early_stop_never_substitutes_parking_trip(api, planner):
    p = planner
    p.start(api.m.Trip("main", True, alternative_allowed=True))
    p.worker.job.result(timeout=4)
    p.replan()
    p.commit("main")
    p.routes["bay"] = p.routes["east"]
    p.scene = api.sim.Scene(0, near_stop=api.routes.NearStop("bay", 7, 28, "signal_delay"))
    p.replan()
    assert p.offer is None and not p.near_committed and p.trip.entrance == "main"


def accept_pull_in(p):
    assert p.submit("да", offer_id=p.serial, version=1, message_id="accept")
    p.replan()
    assert p.near_committed and p.previous_entrance == "main"


def test_return_requires_current_contract_and_stationary_vehicle(api, near_request):
    p = near_request
    text = "Вернись в полосу, едем к прежнему входу"
    assert not p.submit(text, version=1, message_id=200)
    accept_pull_in(p)
    assert not p.submit(text, version=1, message_id=201)
    assert p.submit(text, version=2, message_id=202)
    p.ego.velocity = 1.0
    assert max(p.replan().velocity) == 0 and p.state == "REJOIN_WAIT"
    p.ego.velocity = 0
    p.pm.simulation_time = 1.0
    assert max(p.replan().velocity) == 0 and p.state == "REJOIN_WAIT"
    p.scene = replace(p.scene, stamp=1.0, pedestrian_m=2.3)
    assert max(p.replan().velocity) == 0 and p.state == "REJOIN_WAIT"
    p.scene = replace(p.scene, pedestrian_m=None)
    assert max(p.replan().velocity) == 0 and p.state == "ASSISTANCE"
    assert api.m.Journal.replay(p.log.events).entrance == "bay"


def test_stop_supersedes_lane_return(near_request):
    p = near_request
    accept_pull_in(p)
    assert p.submit("Отмени высадку, едем к прежнему входу", version=2, message_id=301)
    assert p.submit("Стой", version=2, message_id=302)
    assert max(p.replan().velocity) == 0 and p.state == "CANCELLED"
    assert not p.dropped


def test_pull_in_obstruction_rechecks_and_escalates(near_request):
    p = near_request
    accept_pull_in(p)
    p.scene = replace(p.scene, pull_in_blocked=True)
    assert max(p.replan().velocity) == 0
    p.scene = replace(p.scene, pull_in_blocked=False)
    assert max(p.replan().velocity) > 0
    p.scene = replace(p.scene, pull_in_blocked=True)
    p.replan()
    p.pm.simulation_time = p.window + 0.1
    p.scene = replace(p.scene, stamp=p.pm.simulation_time)
    assert max(p.replan().velocity) == 0 and p.state == "ASSISTANCE"
    assert not p.dropped
