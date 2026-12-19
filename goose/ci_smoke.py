"""End-to-end smoke proving genuine Goose CLI -> MLPT MCP stdio server -> runner path.

Uses a loopback-only scripted OpenAI-compatible endpoint (127.0.0.1:0):
- Zero cloud spend, zero external network calls, zero mutation of global Goose config.
- Proves plan-only authority (Goose can propose/budget/list, CANNOT approve or start).
- Proves post-human-approval plan-to-receipt execution via Goose (`--allow-run-control`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_tool_names(tools_payload: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for t in tools_payload:
        fn = t.get("function") or {}
        if "name" in fn:
            names.append(str(fn["name"]))
    return names


def _find_tool(names: list[str], suffix: str) -> str:
    for n in names:
        if n == suffix or n.endswith(f"__{suffix}") or n.endswith(f"_{suffix}"):
            return n
    raise AssertionError(f"tool ending with {suffix!r} not found in offered tools: {names}")


def _extract_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") != "tool":
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            text = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        else:
            text = str(content)
        try:
            out.append(json.loads(text))
        except ValueError:
            out.append({"raw": text})
    return out


class _ScriptedServer:
    def __init__(self, script_fn) -> None:
        self.script_fn = script_fn
        self.seen_requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent.lock:
                    parent.seen_requests.append({"path": self.path, "body": body})
                action = parent.script_fn(body)
                if "tool" in action:
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{len(parent.seen_requests)}",
                                "type": "function",
                                "function": {
                                    "name": action["tool"],
                                    "arguments": json.dumps(action.get("arguments", {})),
                                },
                            }
                        ],
                    }
                    finish = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": action["content"]}
                    finish = "stop"

                model_name = body.get("model", "scripted-mlpt-smoke")
                cid = f"chatcmpl-smoke-{len(parent.seen_requests)}"
                if body.get("stream"):
                    chunks: list[dict[str, Any]] = []
                    if "tool" in action:
                        chunks.append(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1797660000,
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": f"call_{len(parent.seen_requests)}",
                                                    "type": "function",
                                                    "function": {
                                                        "name": action["tool"],
                                                        "arguments": json.dumps(action.get("arguments", {})),
                                                    },
                                                }
                                            ],
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    else:
                        chunks.append(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": 1797660000,
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": action["content"]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    chunks.append(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": 1797660000,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                        }
                    )
                    sse_body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                    raw = sse_body.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                resp = {
                    "id": cid,
                    "object": "chat.completion",
                    "created": 1797660000,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return Handler

    def __enter__(self) -> "_ScriptedServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _find_goose(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("goose")
    if found:
        return found
    default_win = Path.home() / ".local" / "bin" / "goose.exe"
    if default_win.is_file():
        return str(default_win)
    raise FileNotFoundError("goose CLI not found")


def _run_goose_session(
    *,
    goose_bin: str,
    server_port: int,
    ext_cmd: str,
    prompt: str,
    tmp_home: Path,
    recipe_path: Path | None = None,
    recipe_params: dict[str, str] | None = None,
    timeout_s: int = 120,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "local-smoke-no-secret"
    env["OPENAI_HOST"] = f"http://127.0.0.1:{server_port}"
    env["OPENAI_BASE_PATH"] = "v1/chat/completions"
    env["GOOSE_PROVIDER"] = "openai"
    env["GOOSE_MODEL"] = "scripted-mlpt-smoke"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    # Isolate Goose config/state dirs so global user config is untouched.
    cfg_dir = tmp_home / "goose_cfg"
    data_dir = tmp_home / "goose_data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    env["XDG_CONFIG_HOME"] = str(cfg_dir)
    env["XDG_DATA_HOME"] = str(data_dir)

    cmd = [
        goose_bin,
        "run",
        "--no-session",
        "--no-profile",
        "--provider",
        "openai",
        "--model",
        "scripted-mlpt-smoke",
        "--with-extension",
        ext_cmd,
        "--max-turns",
        "10",
        "--output-format",
        "json",
    ]
    if recipe_path is not None:
        cmd.extend(["--recipe", str(recipe_path)])
        for k, v in (recipe_params or {}).items():
            cmd.extend(["--params", f"{k}={v}"])
    else:
        cmd.extend(["--text", prompt])

    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def run_smoke(goose_bin: str | None = None, python_bin: str | None = None) -> dict[str, Any]:
    goose_exe = _find_goose(goose_bin)
    py_exe = python_bin or sys.executable
    ext_py = py_exe.replace("\\", "/")
    root_fwd = str(REPO_ROOT).replace("\\", "/")

    with tempfile.TemporaryDirectory(prefix="mlpt_goose_smoke_") as tmp:
        tmp_path = Path(tmp)
        runs_dir = tmp_path / "runs"
        approvals_dir = tmp_path / "approvals"
        runs_dir_fwd = str(runs_dir).replace("\\", "/")
        app_dir_fwd = str(approvals_dir).replace("\\", "/")

        # --- Phase 1: Plan-only Goose session via recipe.yaml ---
        offered_phase1: list[str] = []

        def phase1_script(body: dict[str, Any]) -> dict[str, Any]:
            nonlocal offered_phase1
            names = _extract_tool_names(body.get("tools") or [])
            if not names:
                return {"content": "mlpt-phase1-session"}
            if not offered_phase1:
                offered_phase1 = names
            results = _extract_tool_results(body.get("messages") or [])
            if len(results) == 0:
                return {
                    "tool": _find_tool(names, "propose_plan"),
                    "arguments": {
                        "run_id": "goose-smoke-01",
                        "device": "cpu",
                        "optimizer": "adamw",
                        "max_steps": 4,
                        "micro_batch_size": 2,
                        "grad_accum_steps": 1,
                        "seq_len": 96,
                        "eval_every_steps": 2,
                        "checkpoint_every_steps": 2,
                    },
                }
            if len(results) == 1:
                return {"tool": _find_tool(names, "show_budget"), "arguments": {"plan_id": "goose-smoke-01"}}
            if len(results) == 2:
                return {"tool": _find_tool(names, "list_runs"), "arguments": {}}
            plan_res = results[0]
            bud_res = results[1]
            return {
                "content": (
                    f"Proposed plan goose-smoke-01 (manifest_sha256={plan_res.get('manifest_sha256')}, "
                    f"approved={plan_res.get('approved')}, "
                    f"planned_total_positions={bud_res.get('budget', {}).get('planned_total_positions')}, "
                    f"approval_cmd={plan_res.get('human_approval_command')})."
                )
            }

        ext_plan_only = f"mlpt:{ext_py} -u -m mlpt.mcp_server --root {root_fwd} --runs-dir {runs_dir_fwd} --approvals-dir {app_dir_fwd}"
        with _ScriptedServer(phase1_script) as srv:
            p1 = _run_goose_session(
                goose_bin=goose_exe,
                server_port=srv.port,
                ext_cmd=ext_plan_only,
                prompt="",
                tmp_home=tmp_path,
                recipe_path=REPO_ROOT / "goose" / "recipe.yaml",
                recipe_params={"run_id": "goose-smoke-01", "max_steps": "4"},
            )
            p1_reqs = len(srv.seen_requests)

        if p1.returncode != 0:
            raise RuntimeError(f"Goose phase1 failed (rc={p1.returncode}):\nSTDOUT:{p1.stdout[-1500:]}\nSTDERR:{p1.stderr[-1500:]}")

        # Verify plan-only surface exposes NO start/stop/resume/approve/exec tools.
        lower_offered = [n.lower() for n in offered_phase1]
        for forbidden in ("approve", "start_run", "stop_run", "resume_run", "exec", "shell", "upload"):
            if any(forbidden in n for n in lower_offered):
                raise AssertionError(f"forbidden tool exposed in plan-only mode: {forbidden} in {offered_phase1}")

        plan_file = runs_dir / "plans" / "goose-smoke-01.json"
        if not plan_file.is_file():
            raise AssertionError(f"expected plan drafted by Goose at {plan_file}")

        # Swap in tiny fixture model in a human-approved manifest for fast smoke execution,
        # OR approve Goose's exact drafted plan (use tiny model check separately in pytest).
        plan_manifest = json.loads(plan_file.read_text(encoding="utf-8"))
        # Approve out-of-band via human CLI!
        approve_proc = subprocess.run(
            [
                py_exe,
                "-m",
                "mlpt",
                "--root",
                str(REPO_ROOT),
                "--runs-dir",
                str(runs_dir),
                "--approvals-dir",
                str(approvals_dir),
                "approve",
                "--plan",
                "goose-smoke-01",
                "--approved-by",
                "ci-smoke-human",
            ],
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=True,
        )
        approval_out = json.loads(approve_proc.stdout)

        # --- Phase 2: Human-enabled run-control Goose session executes approved plan and inspects receipt ---
        offered_phase2: list[str] = []
        tool_results_phase2: list[dict[str, Any]] = []

        def phase2_script(body: dict[str, Any]) -> dict[str, Any]:
            nonlocal offered_phase2, tool_results_phase2
            names = _extract_tool_names(body.get("tools") or [])
            if not names:
                return {"content": "mlpt-phase2-session"}
            if not offered_phase2:
                offered_phase2 = names
            results = _extract_tool_results(body.get("messages") or [])
            tool_results_phase2 = results
            if len(results) == 0:
                return {"tool": _find_tool(names, "start_run"), "arguments": {"plan_id": "goose-smoke-01", "wait": True}}
            if len(results) == 1:
                return {"tool": _find_tool(names, "inspect_status"), "arguments": {"run_id": "goose-smoke-01"}}
            start_res = results[0]
            return {
                "content": (
                    f"Completed goose-smoke-01: status={start_res.get('status')}, "
                    f"step={start_res.get('final_step')}, "
                    f"checkpoint={start_res.get('latest_checkpoint_id')}, "
                    f"positions={start_res.get('counts', {}).get('total_positions')}, "
                    f"supervised_tokens={start_res.get('counts', {}).get('supervised_tokens')}."
                )
            }

        ext_control = (
            f"mlpt:{ext_py} -u -m mlpt.mcp_server --root {root_fwd} "
            f"--runs-dir {runs_dir_fwd} --approvals-dir {app_dir_fwd} --allow-run-control"
        )
        with _ScriptedServer(phase2_script) as srv:
            p2 = _run_goose_session(
                goose_bin=goose_exe,
                server_port=srv.port,
                ext_cmd=ext_control,
                prompt="Start the human-approved plan goose-smoke-01 and inspect its final status.",
                tmp_home=tmp_path,
                timeout_s=180,
            )
            p2_reqs = len(srv.seen_requests)

        if p2.returncode != 0:
            raise RuntimeError(f"Goose phase2 failed (rc={p2.returncode}):\nSTDOUT:{p2.stdout[-1500:]}\nSTDERR:{p2.stderr[-1500:]}")

        run_receipt_path = runs_dir / "goose-smoke-01" / "receipt.json"
        if not run_receipt_path.is_file():
            raise AssertionError(f"expected run receipt created via Goose at {run_receipt_path}")
        run_receipt = json.loads(run_receipt_path.read_text(encoding="utf-8"))
        if run_receipt.get("status") != "completed" or run_receipt.get("final_step") != 4:
            raise AssertionError(f"unexpected run receipt: status={run_receipt.get('status')}, step={run_receipt.get('final_step')}")

        goose_version = subprocess.check_output([goose_exe, "--version"], text=True).strip()
        return {
            "schema": "mlpt.goose_smoke_receipt.v1",
            "passed": True,
            "goose_version": goose_version,
            "endpoint_mode": "loopback_scripted_openai_compatible_no_cloud",
            "phase1_plan_only": {
                "offered_tools": sorted(offered_phase1),
                "llm_requests": p1_reqs,
                "plan_id": "goose-smoke-01",
                "manifest_sha256": approval_out["manifest_sha256"],
                "forbidden_tools_absent": True,
            },
            "out_of_band_approval": {
                "approved_via": "human_cli",
                "manifest_sha256": approval_out["manifest_sha256"],
            },
            "phase2_run_control": {
                "offered_tools": sorted(offered_phase2),
                "llm_requests": p2_reqs,
                "status": run_receipt["status"],
                "final_step": run_receipt["final_step"],
                "latest_checkpoint_id": run_receipt["latest_checkpoint_id"],
                "model_parameters": run_receipt["config"]["model_parameters"],
                "counts": run_receipt["counts"],
                "timing_cumulative": run_receipt["timing_cumulative"],
                "last_val_nll": run_receipt["metrics"]["last_val_nll"],
                "memory": run_receipt["memory"],
            },
            "stdout_tail_phase1": p1.stdout.strip()[-400:],
            "stdout_tail_phase2": p2.stdout.strip()[-400:],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run genuine Goose -> MLPT MCP smoke")
    parser.add_argument("--goose", type=str)
    parser.add_argument("--python", type=str)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    receipt = run_smoke(goose_bin=args.goose, python_bin=args.python)
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
