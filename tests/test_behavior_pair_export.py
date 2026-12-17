"""Keep execution variants distinct and refuse unreliable paired data."""

import importlib.util
import json
from pathlib import Path

import pytest


def exporter():
    path = Path(__file__).parents[1] / "tools/summarize_behavior_counterfactuals.py"
    spec = importlib.util.spec_from_file_location("pair_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case(continuous, delay, moving=False):
    return dict(
        valid=True,
        winner="request_bypass",
        case=dict(
            name=f"{continuous}-{delay}-{moving}",
            traffic_start=160,
            speed=3,
            bus_departure=16,
            preparation_delay=delay,
            continuous_bypass=continuous,
            moving_checkpoint=moving,
        ),
        outcomes=[
            dict(
                intent=intent,
                features=dict(ego=[0, 0, 0, 1 if moving else 0], bypass_ready=delay == 0),
                completed=True,
                safe_completion=True,
                collision=False,
                outside=False,
                elapsed=30 if intent == "wait_for_bus" else 20 + delay,
                timeout=False,
                post_completion_collision=False,
                observation_elapsed=35 if intent == "wait_for_bus" else 25 + delay,
            )
            for intent in ("wait_for_bus", "request_bypass")
        ],
    )


def write(root, cases, total=None):
    (root / "summary.json").write_text(
        json.dumps(dict(cases=cases, finished=len(cases), total=total or len(cases)))
    )


def test_pairing_does_not_merge_traffic_or_execution_contracts(tmp_path):
    cases = [case(continuous, delay) for continuous in (False, True) for delay in (0, 4)]
    cases.append(case(True, 0, moving=True))
    write(tmp_path, cases)
    report, rows = exporter().summarize(tmp_path)
    assert len(report["matched_readiness"]) == 2
    assert all(p["same_observed_scene"] for p in report["matched_readiness"])
    assert len(report["strata"]) == 3
    assert report["unique_interventions"] == 10
    assert all(r["split"] == "pilot_only" for r in rows)
    assert all("post_completion_collision" in r["targets"] for r in rows)
    assert all("bus_departure" not in r["features"] for r in rows)


def test_speed_variants_share_layout_group_but_not_readiness_pair(tmp_path):
    cases = [case(True, delay) for delay in (0, 4)]
    slower = case(True, 0)
    slower["case"].update(name="slower", speed=2)
    cases.append(slower)
    write(tmp_path, cases)
    report, rows = exporter().summarize(tmp_path)
    assert len({r["split_group"] for r in rows}) == 1
    assert len(report["matched_readiness"]) == 1


@pytest.mark.parametrize(
    "option", ["cancellation_clearance", "smooth_cancellation", "admission_guard", "sustained_gap"]
)
def test_cancellation_guard_versions_remain_separate(tmp_path, option):
    cases = []
    for enabled in (False, True):
        for delay in (0, 4):
            item = case(True, delay)
            item["case"][option] = enabled
            cases.append(item)
    write(tmp_path, cases)
    report, _ = exporter().summarize(tmp_path)
    assert len(report["matched_readiness"]) == 2
    assert {s[option] for s in report["strata"]} == {False, True}


def test_hidden_dynamic_events_do_not_form_false_readiness_pairs(tmp_path):
    cases = [case(True, 0), case(True, 4)]
    for item, start in zip(cases, (7, 13)):
        item["case"]["traffic_change_time"] = start
    write(tmp_path, cases)
    report, rows = exporter().summarize(tmp_path)
    assert not report["matched_readiness"]
    assert all("traffic_change_time" not in row["features"] for row in rows)


@pytest.mark.parametrize("problem", ["unfinished", "invalid", "duplicate"])
def test_refuse_unreliable_grid(tmp_path, problem):
    cases = [case(True, 0)]
    if problem == "invalid":
        cases[0]["valid"] = False
    if problem == "duplicate":
        cases.append(case(True, 0))
    write(tmp_path, cases, total=2 if problem == "unfinished" else None)
    with pytest.raises(ValueError):
        exporter().summarize(tmp_path)


def test_deadline_and_staging_have_distinct_export_strata(tmp_path):
    cases = []
    for deadline, compact, stage in [
        (None, False, False),
        (None, True, False),
        (None, True, True),
        (40, True, True),
        (80, True, True),
    ]:
        item = case(True, 0)
        item["case"].update(mission_deadline=deadline, compact_bypass=compact, stage_approach=stage)
        for outcome in item["outcomes"]:
            outcome["on_time"] = False
        cases.append(item)
    write(tmp_path, cases)
    report, rows = exporter().summarize(tmp_path)
    assert len(report["strata"]) == 5
    assert all(s["on_time"] == 0 for s in report["strata"])
    assert all(row["targets"]["on_time"] is False for row in rows)
