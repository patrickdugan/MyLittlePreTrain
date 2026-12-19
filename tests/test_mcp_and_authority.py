"""Tests for MCP stdio protocol, authority boundary, and secret-scrubbed allowlisted runner."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

from mlpt.constants import MCP_PROTOCOL_VERSION, SCRUBBED_ENV_KEYS
from mlpt.manifest import build_default_manifest, write_human_approval
from mlpt.mcp_server import MLPTService, handle_message, serve_stdio
from mlpt.runner import _scrubbed_env

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mcp_plan_only_surface_blocks_authority_escalation(tmp_path: Path) -> None:
    svc = MLPTService(
        repo_root=REPO_ROOT,
        runs_dir=tmp_path / "runs",
        approvals_dir=tmp_path / "approvals",
        allow_run_control=False,
    )
    init_reply = handle_message(svc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_reply["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    tools_reply = handle_message(svc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_reply["result"]["tools"]}
    assert {"propose_plan", "validate_run", "show_budget", "list_runs", "inspect_status", "compare_receipts"} <= tool_names
    for forbidden in ("approve", "approve_run", "start_run", "stop_run", "resume_run", "exec", "shell", "upload"):
        assert forbidden not in tool_names

    # Draft plan via MCP.
    prop = handle_message(
        svc,
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "propose_plan", "arguments": {"run_id": "mcp-plan-1", "max_steps": 4}}},
    )
    assert prop["result"]["isError"] is False
    payload = prop["result"]["structuredContent"]
    assert payload["valid"] is True
    assert payload["approved"] is False
    assert payload["requires_human_approval"] is True

    # Calling start_run or approve_run in plan-only mode must fail closed.
    for denied in ("start_run", "approve_run", "shell"):
        res = handle_message(
            svc,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": denied, "arguments": {"plan_id": "mcp-plan-1"}}},
        )
        assert res["result"]["isError"] is True
        assert res["result"]["structuredContent"]["error"] == "forbidden"


def test_mcp_run_control_still_requires_out_of_band_human_approval(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    approvals = tmp_path / "approvals"
    svc = MLPTService(repo_root=REPO_ROOT, runs_dir=runs, approvals_dir=approvals, allow_run_control=True)

    # Draft plan first.
    svc.call("propose_plan", {"run_id": "unapproved-1", "max_steps": 2})

    # Even with allow_run_control=True, unapproved start_run must be refused.
    res = handle_message(
        svc,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "start_run", "arguments": {"plan_id": "unapproved-1"}}},
    )
    assert res["result"]["isError"] is True
    assert "missing human approval" in res["result"]["structuredContent"]["detail"]


def test_mcp_stdio_framing_handles_parse_error_and_notification(tmp_path: Path) -> None:
    svc = MLPTService(repo_root=REPO_ROOT, runs_dir=tmp_path / "runs", approvals_dir=tmp_path / "approvals")
    inp = io.BytesIO(
        b'not json\n'
        b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
    )
    out = io.BytesIO()
    serve_stdio(svc, inp, out)
    lines = [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_runner_scrubs_secrets_from_subprocess_env(monkeypatch) -> None:
    for k in SCRUBBED_ENV_KEYS[:4]:
        monkeypatch.setenv(k, "fake-secret-value")
    env = _scrubbed_env(REPO_ROOT / "src")
    for k in SCRUBBED_ENV_KEYS[:4]:
        assert k not in env
    assert env["PYTHONNOUSERSITE"] == "1"
