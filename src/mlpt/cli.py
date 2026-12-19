"""Human CLI for MyLittlePreTrain (owns approvals, run control, migration, and MCP serving)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .checkpoint import verify_cross_backend_migration
from .constants import FIXTURE_TINY_MODEL_CONFIG
from .fixtures import generate_fixtures
from .hashing import atomic_write_json, resolve_within_root, validate_safe_id
from .manifest import (
    ValidationError,
    build_default_manifest,
    validate_manifest,
    write_human_approval,
)
from .mcp_server import MLPTService, serve_stdio
from .receipts import compare_receipts, write_comparison_receipt
from .runner import LocalRunner


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False))


def _load_manifest_from_args(args: argparse.Namespace, repo_root: Path, runs_dir: Path) -> dict[str, Any]:
    if getattr(args, "manifest", None):
        return json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if getattr(args, "plan", None):
        pid = validate_safe_id(args.plan, "plan")
        p = resolve_within_root(runs_dir / "plans", f"{pid}.json", label="plan")
        return json.loads(p.read_text(encoding="utf-8"))
    raise ValueError("must pass --manifest FILE or --plan PLAN_ID")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlpt", description="MyLittlePreTrain deterministic runner CLI")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--approvals-dir", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("make-fixtures", help="Generate deterministic MIT synthetic fixtures and byte tokenizer")
    p_fix.add_argument("--train-per-family", type=int, default=48)
    p_fix.add_argument("--val-count", type=int, default=24)

    p_init = sub.add_parser("init-manifest", help="Write a pinned default run manifest JSON")
    p_init.add_argument("--out", type=Path, required=True)
    p_init.add_argument("--run-id", default="mlpt-01-cpu-default")
    p_init.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_init.add_argument("--optimizer", choices=("adamw", "prime_muon_v012"), default="adamw")
    p_init.add_argument("--precision")
    p_init.add_argument("--seed", type=int, default=20261219)
    p_init.add_argument("--max-steps", type=int, default=12)
    p_init.add_argument("--micro-batch-size", type=int, default=2)
    p_init.add_argument("--grad-accum-steps", type=int, default=2)
    p_init.add_argument("--seq-len", type=int, default=96)
    p_init.add_argument("--eval-every-steps", type=int, default=4)
    p_init.add_argument("--checkpoint-every-steps", type=int, default=4)
    p_init.add_argument("--max-wall-seconds", type=int, default=300)
    p_init.add_argument("--max-rss-mb", type=int, default=4096)
    p_init.add_argument("--max-vram-mb", type=int, default=0)
    p_init.add_argument("--cpu-threads", type=int, default=4)
    p_init.add_argument("--tiny-fixture-model", action="store_true")

    p_val = sub.add_parser("validate", help="Validate a run manifest or plan")
    p_val.add_argument("--manifest", type=Path)
    p_val.add_argument("--plan")

    p_bud = sub.add_parser("budget", help="Show budget and expected inputs for a manifest or plan")
    p_bud.add_argument("--manifest", type=Path)
    p_bud.add_argument("--plan")

    p_app = sub.add_parser("approve", help="Human-only: record approval bound to exact manifest SHA-256")
    p_app.add_argument("--manifest", type=Path)
    p_app.add_argument("--plan")
    p_app.add_argument("--approved-by", required=True)
    p_app.add_argument("--note", default="")

    p_start = sub.add_parser("start", help="Start a human-approved run via the allowlisted local runner")
    p_start.add_argument("--manifest", type=Path)
    p_start.add_argument("--plan")
    p_start.add_argument("--stop-after-step", type=int)
    p_start.add_argument("--sleep-ms-per-step", type=int, default=0)
    p_start.add_argument("--inject-partial-tmp", action="store_true")
    p_start.add_argument("--no-wait", action="store_true")
    p_start.add_argument("--python")

    p_res = sub.add_parser("resume", help="Resume an exact human-approved run from its latest valid checkpoint")
    p_res.add_argument("--run-id", required=True)
    p_res.add_argument("--checkpoint-id")
    p_res.add_argument("--stop-after-step", type=int)
    p_res.add_argument("--no-wait", action="store_true")
    p_res.add_argument("--python")

    p_stop = sub.add_parser("stop", help="Stop an active run (graceful checkpointed stop or hard kill)")
    p_stop.add_argument("--run-id", required=True)
    p_stop.add_argument("--mode", choices=("graceful", "hard"), default="graceful")
    p_stop.add_argument("--reason", default="human_cli_stop")

    p_st = sub.add_parser("status", help="Inspect status of a run")
    p_st.add_argument("--run-id", required=True)

    sub.add_parser("list", help="List runs")

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate receipts")
    p_cmp.add_argument("--baseline", required=True, help="Baseline run_id or receipt JSON path")
    p_cmp.add_argument("--candidate", required=True, help="Candidate run_id or receipt JSON path")
    p_cmp.add_argument("--out", type=Path)

    p_mig = sub.add_parser("migrate-checkpoint", help="Explicit cross-backend handoff with forward/loss parity check")
    p_mig.add_argument("--source-checkpoint", type=Path, required=True)
    p_mig.add_argument("--target-manifest", type=Path, required=True)
    p_mig.add_argument("--output-dir", type=Path, required=True)
    p_mig.add_argument("--explicit-handoff", action="store_true", required=True)

    p_mcp = sub.add_parser("serve-mcp", help="Run the Goose MCP stdio server")
    p_mcp.add_argument("--allow-run-control", action="store_true")
    p_mcp.add_argument("--python")

    args = parser.parse_args(argv)
    repo_root = args.root.resolve()
    runs_dir = (args.runs_dir or (repo_root / "runs")).resolve()
    approvals_dir = (args.approvals_dir or (runs_dir / "approvals")).resolve()

    if args.cmd == "make-fixtures":
        manifest = generate_fixtures(repo_root, train_per_family=args.train_per_family, val_count=args.val_count)
        _print_json(manifest)
        return 0

    if args.cmd == "init-manifest":
        m = build_default_manifest(
            run_id=args.run_id,
            device=args.device,
            optimizer=args.optimizer,
            precision=args.precision,
            seed=args.seed,
            max_steps=args.max_steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seq_len=args.seq_len,
            eval_every_steps=args.eval_every_steps,
            checkpoint_every_steps=args.checkpoint_every_steps,
            max_wall_seconds=args.max_wall_seconds,
            max_rss_mb=args.max_rss_mb,
            max_vram_mb=args.max_vram_mb,
            cpu_threads=args.cpu_threads,
            model_config=FIXTURE_TINY_MODEL_CONFIG if args.tiny_fixture_model else None,
            repo_root=repo_root,
        )
        atomic_write_json(args.out, m)
        _print_json({"written": str(args.out), "run_id": m["run_id"]})
        return 0

    if args.cmd in ("validate", "budget"):
        m = _load_manifest_from_args(args, repo_root, runs_dir)
        rep = validate_manifest(m, allowed_root=repo_root)
        payload = rep.to_dict() if args.cmd == "validate" else {"valid": rep.valid, "issues": rep.issues, "manifest_sha256": rep.manifest_sha256, "budget": rep.budget, "input_hashes": rep.input_hashes}
        _print_json(payload)
        return 0 if rep.valid else 2

    if args.cmd == "approve":
        m = _load_manifest_from_args(args, repo_root, runs_dir)
        rep = validate_manifest(m, allowed_root=repo_root, raise_on_error=True)
        path = write_human_approval(approvals_dir, m, approved_by=args.approved_by, note=args.note)
        _print_json({"approved": True, "manifest_sha256": rep.manifest_sha256, "approval_file": str(path)})
        return 0

    if args.cmd == "start":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir, python_executable=args.python)
        m = _load_manifest_from_args(args, repo_root, runs_dir)
        res = runner.start_run(
            m,
            stop_after_step=args.stop_after_step,
            sleep_ms_per_step=args.sleep_ms_per_step,
            inject_partial_tmp=args.inject_partial_tmp,
            wait=not args.no_wait,
        )
        _print_json(res)
        return 0 if res.get("status") in ("completed", "stopped_gracefully", "launched") else 1

    if args.cmd == "resume":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir, python_executable=args.python)
        res = runner.resume_run(
            args.run_id,
            checkpoint_id=args.checkpoint_id,
            stop_after_step=args.stop_after_step,
            wait=not args.no_wait,
        )
        _print_json(res)
        return 0 if res.get("status") in ("completed", "stopped_gracefully", "launched") else 1

    if args.cmd == "stop":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir)
        _print_json(runner.stop_run(args.run_id, mode=args.mode, reason=args.reason))
        return 0

    if args.cmd == "status":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir)
        _print_json(runner.inspect_status(args.run_id))
        return 0

    if args.cmd == "list":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir)
        _print_json({"runs": runner.list_runs()})
        return 0

    if args.cmd == "compare":
        runner = LocalRunner(repo_root=repo_root, runs_dir=runs_dir, approvals_dir=approvals_dir)
        bp = Path(args.baseline)
        cp = Path(args.candidate)
        if bp.is_file():
            b_rec = json.loads(bp.read_text(encoding="utf-8"))
            b_dir = None
        else:
            b_rec = runner.get_receipt(args.baseline)
            b_dir = runs_dir / args.baseline
        if cp.is_file():
            c_rec = json.loads(cp.read_text(encoding="utf-8"))
            c_dir = None
        else:
            c_rec = runner.get_receipt(args.candidate)
            c_dir = runs_dir / args.candidate
        comp = compare_receipts(b_rec, c_rec, baseline_run_dir=b_dir, candidate_run_dir=c_dir)
        if args.out:
            write_comparison_receipt(args.out, comp)
        _print_json(comp)
        return 0 if comp["passed"] else 1

    if args.cmd == "migrate-checkpoint":
        if not args.explicit_handoff:
            raise ValidationError("--explicit-handoff is required for cross-backend migration")
        tgt_manifest = json.loads(args.target_manifest.read_text(encoding="utf-8"))
        receipt = verify_cross_backend_migration(
            source_ckpt_dir=args.source_checkpoint,
            target_manifest=tgt_manifest,
            allowed_root=repo_root,
            output_dir=args.output_dir,
        )
        _print_json(receipt)
        return 0

    if args.cmd == "serve-mcp":
        service = MLPTService(
            repo_root=repo_root,
            runs_dir=runs_dir,
            approvals_dir=approvals_dir,
            allow_run_control=args.allow_run_control,
            python_executable=args.python,
        )
        serve_stdio(service, sys.stdin.buffer, sys.stdout.buffer)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
