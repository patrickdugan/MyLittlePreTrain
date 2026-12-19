"""Optional end-to-end test invoking real Goose CLI if installed (skipped cleanly on CI without Goose)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _goose_available() -> str | None:
    found = shutil.which("goose")
    if found:
        return found
    default_win = Path.home() / ".local" / "bin" / "goose.exe"
    return str(default_win) if default_win.is_file() else None


def test_genuine_goose_plan_to_receipt_smoke() -> None:
    goose_bin = _goose_available()
    if goose_bin is None:
        pytest.skip("goose CLI not installed in this environment")
    spec = importlib.util.spec_from_file_location("mlpt_goose_smoke", REPO_ROOT / "goose" / "ci_smoke.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    receipt = mod.run_smoke(goose_bin=goose_bin)
    assert receipt["passed"] is True
    assert receipt["phase1_plan_only"]["forbidden_tools_absent"] is True
    assert receipt["phase2_run_control"]["status"] == "completed"
