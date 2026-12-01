"""The runner shares the proposed core identity without hiding broken installs."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

PATH = Path(__file__).resolve().parents[1] / "scenarios/backend.py"
CORE = "avlite.c40_execution.c48_scenario"


def load_boundary():
    spec = importlib.util.spec_from_file_location("scenario_contract_check", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ScenarioBackend


def test_core_identity_or_stock_compatibility():
    boundary = load_boundary()
    if importlib.util.find_spec(CORE) is None:
        assert boundary.__module__ == "scenario_contract_check"
    else:
        from avlite.c40_execution.c48_scenario import ScenarioBackend

        assert boundary is ScenarioBackend


def test_partial_core_installation_does_not_silently_fall_back(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, CORE, ModuleType(CORE))
    with pytest.raises(ImportError, match="ScenarioBackend"):
        load_boundary()
