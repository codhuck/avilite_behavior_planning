"""Post-outage association must preserve the obligation to yield."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("check_lead_link").suite


def sample(i, side=-1):
    initial = i == 0
    lead = dict(
        id=1 if initial else 3,
        lane=side * 3.25,
        position=10.0 if initial else 15.0 + 0.09 * (i - 61),
        age=0.0,
        hits=40,
        sigma=0.07,
        speed=0.0 if initial else 1.8,
        length=4.0,
    )
    far = dict(lead, id=2, lane=-side * 3.25, speed=1.5)
    return dict(
        frame=i,
        sensor_stamp=i * 0.05,
        branch_active=True,
        returned=False,
        state="RUNNING",
        action="yield",
        speed=0.0,
        observed_speed=0.0,
        tracks=[lead, far],
        detections=[dict(lane=lead["lane"], position=lead["position"])],
        unresolved=[],
        veto=[1],
        entry={"status": "occupied"},
    )


def step(link, pending, row, clear=True, missing=False):
    return link.update(row, pending, lambda old, new: clear, missing=missing)


def prepare(suite, side=-1, *, missing=True):
    link = suite.LeadLink(side)
    pending = {1}
    assert step(link, pending, sample(0, side)) is None
    for i in range(1, 61):
        lost = dict(sample(i, side), tracks=[], detections=[])
        assert step(link, pending, lost, missing=missing) is None
    pending.add(3)
    return link, pending


@pytest.mark.parametrize("side", [-1, 1])
def test_expired_lead_needs_six_positive_frames(suite, side):
    link, pending = prepare(suite, side)
    for i in range(61, 67):
        event = step(link, pending, sample(i, side))
        assert event == dict(previous=1, current=3, clear=True, frames=i - 60, linked=i == 66)
        assert pending == ({3} if i == 66 else {1, 3})
    assert step(link, pending, sample(67, side)) is None


def test_count_while_coasting_but_never_transfer_live_track(suite):
    link, pending = prepare(suite)
    for i in range(61, 69):
        row = sample(i)
        row["tracks"].append(dict(sample(0)["tracks"][0], age=i * 0.05))
        assert not step(link, pending, row)["linked"]
        assert pending == {1, 3}
    assert step(link, pending, sample(69))["linked"]
    assert pending == {3}


def test_missing_support_breaks_sequence(suite):
    link, pending = prepare(suite)
    for i in range(61, 73):
        event = step(link, pending, sample(i), clear=i != 66)
        assert event["linked"] == (i == 72)
        if i == 66:
            assert event["frames"] == 0
        if i < 72:
            assert pending == {1, 3}


def test_no_link_after_empty_scans_without_sensor_loss(suite):
    link, pending = prepare(suite, missing=False)
    for i in range(61, 75):
        assert step(link, pending, sample(i)) is None
    assert pending == {1, 3}


@pytest.mark.parametrize(
    "change",
    [
        dict(frame=64),
        dict(frame=66),
        dict(sensor_stamp=3.2),
        dict(sensor_stamp=float("nan")),
        dict(speed=0.1),
        dict(observed_speed=0.1),
        dict(action="follow"),
        dict(branch_active=False),
        dict(returned=True),
        dict(state="COMPLETE"),
        dict(unresolved=[2]),
        dict(veto=[1, 3]),
        dict(entry={"status": "clear"}),
        dict(detections=[]),
    ],
)
def test_invalid_fifth_frame_cannot_release(suite, change):
    link, pending = prepare(suite)
    for i in range(61, 71):
        step(link, pending, {**sample(i), **(change if i == 65 else {})})
        assert pending == {1, 3}


@pytest.mark.parametrize(
    "change",
    [
        dict(lane=3.25),
        dict(id=4),
        dict(position=35.0),
        dict(position=14.0),
        dict(length=4.4),
        dict(age=0.05),
        dict(speed=0.1),
        dict(sigma=0.3),
        dict(hits=2),
    ],
)
def test_unstable_or_discontinuous_track(suite, change):
    link, pending = prepare(suite)
    for i in range(61, 70):
        row = sample(i)
        if i == 65:
            row["tracks"][0].update(change)
        step(link, pending, row)
        assert pending == {1, 3}


@pytest.mark.parametrize("ambiguity", ["tracks", "detections", "pending", "missing"])
def test_ambiguity_preserves_all_obligations(suite, ambiguity):
    link, pending = prepare(suite)
    for i in range(61, 75):
        row = sample(i)
        if i == 66:
            if ambiguity == "pending":
                pending.add(5)
            elif ambiguity == "missing":
                row.update(tracks=[], detections=[])
            else:
                row[ambiguity].append(dict(row[ambiguity][0], id=5))
        before = pending.copy()
        step(link, pending, row, missing=not row["tracks"])
        assert pending == before


def test_old_observation_expires(suite):
    link, pending = prepare(suite)
    for i in range(61, 120):
        step(link, pending, sample(i), clear=i > 106)
    assert pending == {1, 3}


def test_lidar_passage(suite):
    gate = SimpleNamespace(center=np.zeros(2), axes=np.eye(2))
    old = dict(position=10.0, lane=0.0, length=4.0)
    new = dict(position=16.0, lane=0.0, length=4.0)
    cloud = np.array([[14.0, y, 0.9] for y in (-0.7, -0.5, -0.25, 0.25, 0.5, 0.7)])

    def visible(points, mount=np.eye(4), target=new):
        return suite.passage(points, mount, gate, old, target)

    assert visible(cloud)
    assert not visible(None)
    assert not visible(cloud[:5])
    assert not visible(abs(cloud))
    assert not visible(cloud * [1, 1, 0])
    assert not visible(cloud * [1, 1, 3])
    assert not visible(cloud * [1, 1, np.nan])
    assert not visible(np.vstack((cloud, [10, 0, 0.5])))
    assert not visible(cloud, np.zeros((4, 4)))
    assert not visible(cloud, target=dict(new, position=13.0))


@pytest.mark.parametrize("problem", ["new_actor", "ambiguous", "absent", "shifted", "gap"])
def test_score_against_withheld_actor_labels(suite, problem):
    score_link = importlib.import_module("audit_lead_link").score_link
    link, pending = prepare(suite)
    rows = [sample(i) for i in range(67)]
    for i, row in enumerate(rows):
        row["outage"] = "cloud" if 1 <= i <= 60 else ""
        row["labels"] = [dict(row["detections"][0], actor=18)]
        if i >= 61:
            row["lead_link"] = step(link, pending, row)
    assert score_link(rows, rows[-1]) == 18
    during = rows[-3]
    if problem == "new_actor":
        during["labels"][0]["actor"] = 33
    elif problem == "ambiguous":
        during["labels"].append(dict(during["labels"][0], actor=33))
    elif problem == "absent":
        rows[0]["labels"] = []
    elif problem == "shifted":
        during["labels"][0]["position"] += 1
    elif problem == "gap":
        during["lead_link"] = None
    with pytest.raises(ValueError):
        score_link(rows, rows[-1])
