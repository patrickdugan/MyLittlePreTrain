"""Pure-stdlib MCP stdio server (JSON-RPC 2.0, MCP 2025-06-18) for MyLittlePreTrain.

Authority boundary (enforced structurally):
- The model NEVER has an `approve`, `shell`/`exec`, `upload`, or arbitrary path/URL tool.
- `propose_plan` drafts a validated manifest under hard policy ceilings and returns the
  exact out-of-band human CLI command required to approve it.
- Even when launched with `--allow-run-control`, `start_run` and `resume_run` strictly
  verify an out-of-band human approval receipt matching the exact manifest SHA-256.
- Stdout carries MCP protocol JSON-RPC frames only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import IO, Any

from .constants import MCP_PROTOCOL_VERSION, POLICY_CEILINGS, VERSION
from .hashing import atomic_write_json, resolve_within_root, validate_safe_id
from .manifest import (
    ValidationError,
    build_default_manifest,
    manifest_sha256,
    validate_manifest,
)
from .receipts import compare_receipts
from .runner import LocalRunner

INSTRUCTIONS = (
    "MyLittlePreTrain deterministic runner tools. "
    "Use `propose_plan`, `validate_run`, and `show_budget` to design and check a small pretraining run. "
    "You cannot approve runs, run arbitrary commands, exceed policy limits, upload data, or acquire credentials. "
    "A human must run `mlpt approve` outside this session before `start_run` or `resume_run` can execute. "
    "Always report train positions, supervised tokens, padding, eval counts, and save/restore overhead separately."
)


class MLPTService:
    """Typed operations exposed to Goose over MCP stdio."""

    def __init__(
        self,
        *,
        repo_root: Path,
        runs_dir: Path | None = None,
        approvals_dir: Path | None = None,
        allow_run_control: bool = False,
        python_executable: str | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.runner = LocalRunner(
            repo_root=self.repo_root,
            runs_dir=runs_dir,
            approvals_dir=approvals_dir,
            python_executable=python_executable,
        )
        self.plans_dir = self.runner.runs_dir / "plans"
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        self.allow_run_control = bool(allow_run_control)

    def _load_manifest_arg(self, args: dict[str, Any]) -> dict[str, Any]:
        if "manifest" in args and isinstance(args["manifest"], dict):
            return args["manifest"]
        if "plan_id" in args and isinstance(args["plan_id"], str):
            pid = validate_safe_id(args["plan_id"], "plan_id")
            p = resolve_within_root(self.plans_dir, f"{pid}.json", label="plan_id")
            if not p.is_file():
                raise ValueError(f"unknown plan_id: {pid!r}")
            return json.loads(p.read_text(encoding="utf-8"))
        if "run_id" in args and isinstance(args["run_id"], str):
            rid = validate_safe_id(args["run_id"], "run_id")
            p = resolve_within_root(self.runner.runs_dir, f"{rid}/manifest.json", label="run_id")
            if not p.is_file():
                raise ValueError(f"unknown run_id manifest: {rid!r}")
            return json.loads(p.read_text(encoding="utf-8"))
        raise ValueError("must provide one of: `manifest` (object), `plan_id` (string), or `run_id` (string)")

    def tools(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = [
            {
                "name": "propose_plan",
                "description": (
                    "Draft a candidate MLPT run manifest using repo fixtures and validate it against hard policy caps. "
                    "Does NOT approve or launch the run."
                ),
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "run_id": {"type": "string", "description": "Safe identifier for the proposed run"},
                        "device": {"type": "string", "enum": ["cpu", "cuda"], "default": "cpu"},
                        "optimizer": {"type": "string", "enum": ["adamw", "prime_muon_v012"], "default": "adamw"},
                        "seed": {"type": "integer", "default": 20261219},
                        "max_steps": {"type": "integer", "minimum": 1, "maximum": POLICY_CEILINGS["max_steps"], "default": 12},
                        "micro_batch_size": {"type": "integer", "minimum": 1, "maximum": POLICY_CEILINGS["max_micro_batch_size"], "default": 2},
                        "grad_accum_steps": {"type": "integer", "minimum": 1, "maximum": POLICY_CEILINGS["max_grad_accum_steps"], "default": 2},
                        "seq_len": {"type": "integer", "minimum": 4, "maximum": POLICY_CEILINGS["max_seq_len"], "default": 96},
                        "eval_every_steps": {"type": "integer", "minimum": 1, "default": 4},
                        "checkpoint_every_steps": {"type": "integer", "minimum": 1, "default": 4},
                        "max_wall_seconds": {"type": "integer", "minimum": 1, "maximum": POLICY_CEILINGS["max_wall_seconds"], "default": 300},
                        "max_rss_mb": {"type": "integer", "minimum": 128, "maximum": POLICY_CEILINGS["max_rss_mb"], "default": 4096},
                        "max_vram_mb": {"type": "integer", "minimum": 0, "maximum": POLICY_CEILINGS["max_vram_mb"], "default": 0},
                    },
                    "required": ["run_id"],
                },
            },
            {
                "name": "validate_run",
                "description": "Validate a run manifest or plan_id against policy ceilings, rights, split custody, and pinned SHA-256 hashes.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "plan_id": {"type": "string"},
                        "run_id": {"type": "string"},
                        "manifest": {"type": "object"},
                    },
                },
            },
            {
                "name": "show_budget",
                "description": "Show separated budget, expected inputs, parameter count, rights, and policy ceilings for a plan_id, run_id, or manifest.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "plan_id": {"type": "string"},
                        "run_id": {"type": "string"},
                        "manifest": {"type": "object"},
                    },
                },
            },
            {
                "name": "list_runs",
                "description": "List local runs, latest valid checkpoints, and attempt counts.",
                "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
            },
            {
                "name": "inspect_status",
                "description": "Inspect a run's status, valid checkpoints, ignored partial temp dirs, discarded positions, and attempts.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"run_id": {"type": "string"}},
                    "required": ["run_id"],
                },
            },
            {
                "name": "compare_receipts",
                "description": "Compare two completed run receipts (baseline vs candidate) and report exact batch stream parity, counters, state hashes, metric deltas, and overhead breakdown.",
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "baseline_run_id": {"type": "string"},
                        "candidate_run_id": {"type": "string"},
                    },
                    "required": ["baseline_run_id", "candidate_run_id"],
                },
            },
        ]
        if self.allow_run_control:
            specs.extend(
                [
                    {
                        "name": "start_run",
                        "description": "Start a previously human-approved plan_id via the allowlisted local runner (requires out-of-band `mlpt approve` receipt).",
                        "inputSchema": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "plan_id": {"type": "string"},
                                "wait": {"type": "boolean", "default": True},
                            },
                            "required": ["plan_id"],
                        },
                    },
                    {
                        "name": "stop_run",
                        "description": "Request a graceful checkpointed stop (or hard stop) for an active run_id.",
                        "inputSchema": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "run_id": {"type": "string"},
                                "mode": {"type": "string", "enum": ["graceful", "hard"], "default": "graceful"},
                                "reason": {"type": "string", "default": "requested_via_mcp"},
                            },
                            "required": ["run_id"],
                        },
                    },
                    {
                        "name": "resume_run",
                        "description": "Resume an exact human-approved run_id from its latest valid immutable checkpoint.",
                        "inputSchema": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "run_id": {"type": "string"},
                                "wait": {"type": "boolean", "default": True},
                            },
                            "required": ["run_id"],
                        },
                    },
                ]
            )
        return specs

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "propose_plan":
            run_id = validate_safe_id(str(args.get("run_id", "")), "run_id")
            device = str(args.get("device", "cpu"))
            optimizer = str(args.get("optimizer", "adamw"))
            manifest = build_default_manifest(
                run_id=run_id,
                device=device,
                optimizer=optimizer,
                seed=int(args.get("seed", 20261219)),
                max_steps=int(args.get("max_steps", 12)),
                micro_batch_size=int(args.get("micro_batch_size", 2)),
                grad_accum_steps=int(args.get("grad_accum_steps", 2)),
                seq_len=int(args.get("seq_len", 96)),
                eval_every_steps=int(args.get("eval_every_steps", 4)),
                checkpoint_every_steps=int(args.get("checkpoint_every_steps", 4)),
                max_wall_seconds=int(args.get("max_wall_seconds", 300)),
                max_rss_mb=int(args.get("max_rss_mb", 4096)),
                max_vram_mb=int(args.get("max_vram_mb", 0)),
                repo_root=self.repo_root,
            )
            report = validate_manifest(manifest, allowed_root=self.repo_root)
            plan_path = self.plans_dir / f"{run_id}.json"
            atomic_write_json(plan_path, manifest)
            return {
                "plan_id": run_id,
                "valid": report.valid,
                "issues": report.issues,
                "manifest_sha256": report.manifest_sha256,
                "approved": False,
                "requires_human_approval": True,
                "human_approval_command": f"mlpt approve --plan {run_id} --approved-by <your-name>",
                "budget": report.budget,
                "input_hashes": report.input_hashes,
            }

        if name == "validate_run":
            manifest = self._load_manifest_arg(args)
            report = validate_manifest(manifest, allowed_root=self.repo_root)
            return report.to_dict()

        if name == "show_budget":
            manifest = self._load_manifest_arg(args)
            report = validate_manifest(manifest, allowed_root=self.repo_root)
            return {
                "valid": report.valid,
                "issues": report.issues,
                "manifest_sha256": report.manifest_sha256,
                "budget": report.budget,
                "input_hashes": report.input_hashes,
                "data_rights": {
                    "redistributable": manifest.get("data", {}).get("redistributable"),
                    "rights_basis": manifest.get("data", {}).get("rights_basis"),
                    "split_policy": manifest.get("data", {}).get("split_policy"),
                },
            }

        if name == "list_runs":
            return {"runs": self.runner.list_runs(), "run_control_enabled": self.allow_run_control}

        if name == "inspect_status":
            rid = validate_safe_id(str(args.get("run_id", "")), "run_id")
            return self.runner.inspect_status(rid)

        if name == "compare_receipts":
            b_id = validate_safe_id(str(args.get("baseline_run_id", "")), "baseline_run_id")
            c_id = validate_safe_id(str(args.get("candidate_run_id", "")), "candidate_run_id")
            b_rec = self.runner.get_receipt(b_id)
            c_rec = self.runner.get_receipt(c_id)
            return compare_receipts(
                b_rec,
                c_rec,
                baseline_run_dir=self.runner.runs_dir / b_id,
                candidate_run_dir=self.runner.runs_dir / c_id,
            )

        if name in ("start_run", "stop_run", "resume_run"):
            if not self.allow_run_control:
                raise PermissionError(
                    f"tool {name!r} is disabled in plan-only mode; human must launch with --allow-run-control and approve manifest out-of-band"
                )
            if name == "start_run":
                pid = validate_safe_id(str(args.get("plan_id", "")), "plan_id")
                plan_path = resolve_within_root(self.plans_dir, f"{pid}.json", label="plan_id")
                if not plan_path.is_file():
                    raise ValueError(f"unknown plan_id: {pid!r}")
                manifest = json.loads(plan_path.read_text(encoding="utf-8"))
                return self.runner.start_run(manifest, wait=bool(args.get("wait", True)))
            if name == "stop_run":
                rid = validate_safe_id(str(args.get("run_id", "")), "run_id")
                return self.runner.stop_run(
                    rid,
                    mode=str(args.get("mode", "graceful")),
                    reason=str(args.get("reason", "requested_via_mcp")),
                )
            if name == "resume_run":
                rid = validate_safe_id(str(args.get("run_id", "")), "run_id")
                return self.runner.resume_run(rid, wait=bool(args.get("wait", True)))

        # Explicitly reject forbidden or unknown tools.
        raise PermissionError(f"unknown or disallowed tool: {name!r}")


def _mcp_result(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": payload,
        "isError": is_error,
    }


def handle_message(service: MLPTService, message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    if "id" not in message:
        return None
    reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
    params = message.get("params") or {}
    if method == "initialize":
        reply["result"] = {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "my-little-pretrain", "version": VERSION},
            "instructions": INSTRUCTIONS,
        }
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": service.tools()}
    elif method == "tools/call":
        name = str(params.get("name", ""))
        try:
            res = service.call(name, params.get("arguments"))
            reply["result"] = _mcp_result(res, is_error=False)
        except PermissionError as exc:
            reply["result"] = _mcp_result({"error": "forbidden", "detail": str(exc)}, is_error=True)
        except ValidationError as exc:
            reply["result"] = _mcp_result({"error": "validation_error", "issues": exc.issues, "detail": str(exc)}, is_error=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reply["result"] = _mcp_result({"error": "request_error", "detail": f"{type(exc).__name__}: {exc}"}, is_error=True)
    else:
        reply["error"] = {"code": -32601, "message": f"method not found: {method}"}
    return reply


def serve_stdio(service: MLPTService, reader: IO[bytes], writer: IO[bytes]) -> None:
    for raw in reader:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("JSON-RPC frame must be an object")
        except ValueError:
            response: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }
        else:
            response = handle_message(service, msg)
        if response is not None:
            writer.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))
            writer.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MyLittlePreTrain MCP stdio server")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--approvals-dir", type=Path)
    parser.add_argument("--allow-run-control", action="store_true")
    parser.add_argument("--python", type=str)
    args = parser.parse_args(argv)

    service = MLPTService(
        repo_root=args.root,
        runs_dir=args.runs_dir,
        approvals_dir=args.approvals_dir,
        allow_run_control=args.allow_run_control,
        python_executable=args.python,
    )
    serve_stdio(service, sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
