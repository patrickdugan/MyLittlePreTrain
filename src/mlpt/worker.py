"""Allowlisted local subprocess worker invoked exclusively by mlpt.runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MLPT allowlisted training worker")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--action", choices=("start", "resume"), required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--sleep-ms-per-step", type=int, default=0)
    parser.add_argument("--inject-partial-tmp", action="store_true")
    parser.add_argument("--discarded-prior", type=int, default=0)
    parser.add_argument("--approval-file", type=Path)
    args = parser.parse_args(argv)

    # Set CUDA determinism env var before importing torch.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from .trainer import execute_training_attempt

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    approval = json.loads(args.approval_file.read_text(encoding="utf-8")) if args.approval_file and args.approval_file.is_file() else None
    cmd_summary = ["python", "-m", "mlpt.worker", "--action", args.action, "--run-id", str(manifest.get("run_id", ""))]
    receipt = execute_training_attempt(
        run_dir=args.run_dir,
        attempt_dir=args.attempt_dir,
        manifest=manifest,
        allowed_root=args.root.resolve(),
        action=args.action,
        resume_checkpoint=args.resume_checkpoint,
        stop_after_step=args.stop_after_step,
        sleep_ms_per_step=args.sleep_ms_per_step,
        inject_partial_tmp_before_exit=args.inject_partial_tmp,
        invoked_command=cmd_summary,
        approval_record=approval,
        discarded_positions_prior_attempts=args.discarded_prior,
    )
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "run_id": receipt["run_id"],
                "attempt_id": receipt["attempt_id"],
                "final_step": receipt["final_step"],
                "latest_checkpoint_id": receipt["latest_checkpoint_id"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
