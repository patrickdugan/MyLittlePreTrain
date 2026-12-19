"""Deterministic allowlisted local subprocess supervisor for MLPT runs.

Owns:
- out-of-band human approval enforcement
- secret-scrubbed subprocess environment (shell=False, fixed argv)
- hard wall-time watchdog and graceful/hard stop handling
- separate preservation of failed/killed attempts and discarded positions
- VRAMorama lease wrapping when device=='cuda'
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpoint import find_latest_valid_checkpoint, verify_checkpoint
from .constants import (
    RECEIPT_FILENAME,
    RUN_META_FILENAME,
    SCRUBBED_ENV_KEYS,
    STOP_SENTINEL_FILENAME,
)
from .hashing import atomic_write_json, resolve_within_root, validate_safe_id
from .manifest import manifest_sha256, validate_manifest, verify_human_approval


def _scrubbed_env(src_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    for key in SCRUBBED_ENV_KEYS:
        env.pop(key, None)
    # Keep deterministic workspace config for CUDA and make sure `mlpt` is importable.
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(src_root)
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    return env


def _find_vramorama() -> str | None:
    env_bin = os.environ.get("VRAMORAMA_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("vramorama")
    if found:
        return found
    default_local = Path.home() / "AppData" / "Local" / "Programs" / "vramorama" / "vramorama.exe"
    if default_local.is_file():
        return str(default_local)
    fallback = Path.home() / "OneDrive" / "Documents" / "GitHub" / "vramorama" / "target" / "release" / "vramorama.exe"
    if fallback.is_file():
        return str(fallback)
    return None


def _next_attempt_dir(run_dir: Path) -> Path:
    attempts_dir = run_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in attempts_dir.iterdir() if p.is_dir() and p.name.startswith("attempt_"))
    idx = len(existing) + 1
    while (attempts_dir / f"attempt_{idx:04d}").exists():
        idx += 1
    target = attempts_dir / f"attempt_{idx:04d}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def _compute_discarded_positions(run_dir: Path) -> int:
    """Sum positions from killed/failed attempts past the last committed checkpoint."""
    attempts_dir = run_dir / "attempts"
    if not attempts_dir.is_dir():
        return 0
    total_discarded = 0
    for adir in sorted(attempts_dir.iterdir()):
        if not adir.is_dir():
            continue
        receipt_path = adir / RECEIPT_FILENAME
        if receipt_path.is_file():
            try:
                rec = json.loads(receipt_path.read_text(encoding="utf-8"))
                if rec.get("status") in ("completed", "stopped_gracefully", "stopped_wall_limit", "stopped_rss_limit"):
                    continue
            except Exception:
                pass
        hb_path = adir / "heartbeat.json"
        if hb_path.is_file():
            try:
                hb = json.loads(hb_path.read_text(encoding="utf-8"))
                if hb.get("status") == "in_step":
                    total_discarded += int(hb.get("inflight_positions", 0))
            except Exception:
                pass
    return total_discarded


def _is_pid_running(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


class LocalRunner:
    """Deterministic supervisor managing runs under `runs_dir` with `approvals_dir`."""

    def __init__(
        self,
        *,
        repo_root: Path,
        runs_dir: Path | None = None,
        approvals_dir: Path | None = None,
        python_executable: str | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.runs_dir = (runs_dir or (self.repo_root / "runs")).resolve()
        self.approvals_dir = (approvals_dir or (self.runs_dir / "approvals")).resolve()
        self.python_executable = python_executable or sys.executable
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.approvals_dir.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, run_id: str) -> Path:
        safe = validate_safe_id(run_id, "run_id")
        return resolve_within_root(self.runs_dir, safe, label="run_id")

    def _build_worker_cmd(
        self,
        *,
        run_dir: Path,
        attempt_dir: Path,
        manifest_path: Path,
        approval_path: Path,
        action: str,
        resume_checkpoint: Path | None,
        stop_after_step: int | None,
        sleep_ms_per_step: int,
        inject_partial_tmp: bool,
        discarded_prior: int,
        device: str,
        max_vram_mb: int,
        run_id: str,
        vramorama_wait_s: int = 30,
    ) -> list[str]:
        base = [
            self.python_executable,
            "-u",
            "-m",
            "mlpt.worker",
            "--root",
            str(self.repo_root),
            "--run-dir",
            str(run_dir),
            "--attempt-dir",
            str(attempt_dir),
            "--manifest",
            str(manifest_path),
            "--approval-file",
            str(approval_path),
            "--action",
            action,
            "--discarded-prior",
            str(discarded_prior),
        ]
        if resume_checkpoint is not None:
            base.extend(["--resume-checkpoint", str(resume_checkpoint)])
        if stop_after_step is not None:
            base.extend(["--stop-after-step", str(stop_after_step)])
        if sleep_ms_per_step > 0:
            base.extend(["--sleep-ms-per-step", str(sleep_ms_per_step)])
        if inject_partial_tmp:
            base.append("--inject-partial-tmp")

        if device == "cuda":
            vr = _find_vramorama()
            if vr is None:
                raise RuntimeError("CUDA run refused: vramorama binary not found (required by GPU scheduling policy)")
            return [
                vr,
                "run",
                "--vram",
                f"{max_vram_mb}M",
                "--owner",
                f"mlpt-{run_id}",
                "--wait",
                str(vramorama_wait_s),
                "--max-commit",
                "92",
                "--",
                *base,
            ]
        return base

    def start_run(
        self,
        manifest: dict[str, Any],
        *,
        stop_after_step: int | None = None,
        sleep_ms_per_step: int = 0,
        inject_partial_tmp: bool = False,
        wait: bool = True,
        hard_timeout_s: float | None = None,
        vramorama_wait_s: int = 30,
    ) -> dict[str, Any]:
        report = validate_manifest(manifest, allowed_root=self.repo_root, raise_on_error=True)
        approval = verify_human_approval(self.approvals_dir, manifest)
        run_id = manifest["run_id"]
        run_dir = self._run_dir(run_id)
        if run_dir.exists():
            raise ValueError(f"run directory already exists for run_id={run_id!r}; use resume_run or a new run_id")
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = run_dir / "manifest.json"
        atomic_write_json(manifest_path, manifest)
        approval_path = self.approvals_dir / f"{report.manifest_sha256}.json"

        meta = {
            "run_id": run_id,
            "manifest_sha256": report.manifest_sha256,
            "input_hashes": report.input_hashes,
            "approval": approval,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "active_pid": None,
            "active_attempt": None,
        }
        atomic_write_json(run_dir / RUN_META_FILENAME, meta)

        return self._launch_attempt(
            run_dir=run_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            approval_path=approval_path,
            action="start",
            resume_checkpoint=None,
            stop_after_step=stop_after_step,
            sleep_ms_per_step=sleep_ms_per_step,
            inject_partial_tmp=inject_partial_tmp,
            wait=wait,
            hard_timeout_s=hard_timeout_s,
            vramorama_wait_s=vramorama_wait_s,
        )

    def resume_run(
        self,
        run_id: str,
        *,
        manifest_override: dict[str, Any] | None = None,
        checkpoint_id: str | None = None,
        stop_after_step: int | None = None,
        sleep_ms_per_step: int = 0,
        inject_partial_tmp: bool = False,
        wait: bool = True,
        hard_timeout_s: float | None = None,
        vramorama_wait_s: int = 30,
    ) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise ValueError(f"unknown run_id: {run_id!r}")
        manifest_path = run_dir / "manifest.json"
        manifest = manifest_override if manifest_override is not None else json.loads(manifest_path.read_text(encoding="utf-8"))
        report = validate_manifest(manifest, allowed_root=self.repo_root, raise_on_error=True)
        verify_human_approval(self.approvals_dir, manifest)

        # Verify against existing run metadata so a changed manifest cannot hijack resume.
        meta = json.loads((run_dir / RUN_META_FILENAME).read_text(encoding="utf-8"))
        if report.manifest_sha256 != meta["manifest_sha256"]:
            raise ValueError(
                f"changed manifest rejected on resume (fork, not resume): "
                f"original={meta['manifest_sha256']}, requested={report.manifest_sha256}"
            )
        if _is_pid_running(meta.get("active_pid")):
            raise ValueError(f"run {run_id!r} still has active worker PID {meta['active_pid']}")

        checkpoints_dir = run_dir / "checkpoints"
        if checkpoint_id is not None:
            safe_ckpt = validate_safe_id(checkpoint_id, "checkpoint_id")
            ckpt_dir = resolve_within_root(checkpoints_dir, safe_ckpt, label="checkpoint_id")
        else:
            ckpt_dir = find_latest_valid_checkpoint(checkpoints_dir)
            if ckpt_dir is None:
                raise ValueError(f"no valid checkpoint available to resume run {run_id!r}")

        verify_checkpoint(
            ckpt_dir,
            expected_manifest_sha256=report.manifest_sha256,
            expected_device=manifest["device"],
            expected_optimizer=manifest["optimizer"]["name"],
            expected_precision=manifest["precision"],
            expected_input_hashes=report.input_hashes,
        )

        approval_path = self.approvals_dir / f"{report.manifest_sha256}.json"
        return self._launch_attempt(
            run_dir=run_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            approval_path=approval_path,
            action="resume",
            resume_checkpoint=ckpt_dir,
            stop_after_step=stop_after_step,
            sleep_ms_per_step=sleep_ms_per_step,
            inject_partial_tmp=inject_partial_tmp,
            wait=wait,
            hard_timeout_s=hard_timeout_s,
            vramorama_wait_s=vramorama_wait_s,
        )

    def _launch_attempt(
        self,
        *,
        run_dir: Path,
        manifest: dict[str, Any],
        manifest_path: Path,
        approval_path: Path,
        action: str,
        resume_checkpoint: Path | None,
        stop_after_step: int | None,
        sleep_ms_per_step: int,
        inject_partial_tmp: bool,
        wait: bool,
        hard_timeout_s: float | None,
        vramorama_wait_s: int,
    ) -> dict[str, Any]:
        attempt_dir = _next_attempt_dir(run_dir)
        discarded = _compute_discarded_positions(run_dir)
        cmd = self._build_worker_cmd(
            run_dir=run_dir,
            attempt_dir=attempt_dir,
            manifest_path=manifest_path,
            approval_path=approval_path,
            action=action,
            resume_checkpoint=resume_checkpoint,
            stop_after_step=stop_after_step,
            sleep_ms_per_step=sleep_ms_per_step,
            inject_partial_tmp=inject_partial_tmp,
            discarded_prior=discarded,
            device=manifest["device"],
            max_vram_mb=int(manifest["budget"]["max_vram_mb"]),
            run_id=manifest["run_id"],
            vramorama_wait_s=vramorama_wait_s,
        )
        stdout_path = attempt_dir / "stdout.log"
        stderr_path = attempt_dir / "stderr.log"
        env = _scrubbed_env(self.repo_root / "src")
        stdout_fh = stdout_path.open("wb")
        stderr_fh = stderr_path.open("wb")
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.repo_root),
            env=env,
            stdout=stdout_fh,
            stderr=stderr_fh,
            shell=False,
        )

        meta_path = run_dir / RUN_META_FILENAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["active_pid"] = proc.pid
        meta["active_attempt"] = attempt_dir.name
        meta["last_action"] = action
        meta["last_started_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(meta_path, meta)

        if not wait:
            stdout_fh.close()
            stderr_fh.close()
            return {
                "run_id": manifest["run_id"],
                "attempt_id": attempt_dir.name,
                "action": action,
                "pid": proc.pid,
                "status": "launched",
            }

        timeout = hard_timeout_s if hard_timeout_s is not None else float(manifest["budget"]["max_wall_seconds"]) + 60.0
        killed_by_watchdog = False
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            killed_by_watchdog = True
            proc.kill()
            rc = proc.wait(timeout=15)
        finally:
            stdout_fh.close()
            stderr_fh.close()

        meta["active_pid"] = None
        meta["last_exit_code"] = rc
        atomic_write_json(meta_path, meta)

        receipt_path = attempt_dir / RECEIPT_FILENAME
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if rc != 0:
                receipt["worker_exit_code"] = rc
            return receipt

        err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        failed_record = {
            "run_id": manifest["run_id"],
            "attempt_id": attempt_dir.name,
            "action": action,
            "status": "killed_hard_watchdog" if killed_by_watchdog else "failed_no_receipt",
            "worker_exit_code": rc,
            "stderr_tail": err_tail,
            "discarded_positions_this_attempt": _compute_discarded_positions(run_dir),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(attempt_dir / "failure.json", failed_record)
        return failed_record

    def stop_run(self, run_id: str, *, mode: str = "graceful", reason: str = "requested") -> dict[str, Any]:
        if mode not in ("graceful", "hard"):
            raise ValueError(f"stop mode must be 'graceful' or 'hard', got {mode!r}")
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise ValueError(f"unknown run_id: {run_id!r}")
        sentinel_path = run_dir / STOP_SENTINEL_FILENAME
        payload = {
            "mode": mode,
            "reason": reason,
            "requested_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_write_json(sentinel_path, payload)
        meta = json.loads((run_dir / RUN_META_FILENAME).read_text(encoding="utf-8"))
        pid = meta.get("active_pid")
        killed = False
        if mode == "hard" and _is_pid_running(pid):
            import psutil

            proc = psutil.Process(pid)
            for child in proc.children(recursive=True):
                try:
                    child.kill()
                except Exception:
                    pass
            proc.kill()
            proc.wait(timeout=10)
            killed = True
            meta["active_pid"] = None
            atomic_write_json(run_dir / RUN_META_FILENAME, meta)
        return {
            "run_id": run_id,
            "mode": mode,
            "reason": reason,
            "active_pid": pid,
            "hard_killed": killed,
        }

    def inspect_status(self, run_id: str) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise ValueError(f"unknown run_id: {run_id!r}")
        meta = json.loads((run_dir / RUN_META_FILENAME).read_text(encoding="utf-8"))
        pid = meta.get("active_pid")
        running = _is_pid_running(pid)
        ckpts_dir = run_dir / "checkpoints"
        latest = find_latest_valid_checkpoint(ckpts_dir)
        valid_ckpts = []
        partial_tmps = []
        if ckpts_dir.is_dir():
            for p in sorted(ckpts_dir.iterdir()):
                if not p.is_dir():
                    continue
                if p.name.startswith(".") or ".tmp-" in p.name:
                    partial_tmps.append(p.name)
                else:
                    valid_ckpts.append(p.name)
        attempts = []
        attempts_dir = run_dir / "attempts"
        if attempts_dir.is_dir():
            for a in sorted(attempts_dir.iterdir()):
                if not a.is_dir():
                    continue
                rec_path = a / RECEIPT_FILENAME
                fail_path = a / "failure.json"
                if rec_path.is_file():
                    rec = json.loads(rec_path.read_text(encoding="utf-8"))
                    attempts.append({"attempt_id": a.name, "status": rec.get("status"), "final_step": rec.get("final_step")})
                elif fail_path.is_file():
                    fail = json.loads(fail_path.read_text(encoding="utf-8"))
                    attempts.append({"attempt_id": a.name, "status": fail.get("status"), "exit_code": fail.get("worker_exit_code")})
                else:
                    attempts.append({"attempt_id": a.name, "status": "running_or_interrupted"})
        latest_receipt = None
        if (run_dir / RECEIPT_FILENAME).is_file():
            r = json.loads((run_dir / RECEIPT_FILENAME).read_text(encoding="utf-8"))
            latest_receipt = {
                "status": r.get("status"),
                "final_step": r.get("final_step"),
                "counts": r.get("counts"),
                "last_val_nll": r.get("metrics", {}).get("last_val_nll"),
            }
        return {
            "run_id": run_id,
            "manifest_sha256": meta.get("manifest_sha256"),
            "running": running,
            "active_pid": pid if running else None,
            "latest_valid_checkpoint": latest.name if latest else None,
            "valid_checkpoints": valid_ckpts,
            "ignored_partial_tmp_dirs": partial_tmps,
            "discarded_positions_failed_attempts": _compute_discarded_positions(run_dir),
            "attempts": attempts,
            "latest_receipt_summary": latest_receipt,
        }

    def get_receipt(self, run_id: str) -> dict[str, Any]:
        run_dir = self._run_dir(run_id)
        rpath = run_dir / RECEIPT_FILENAME
        if not rpath.is_file():
            raise ValueError(f"no receipt yet for run_id={run_id!r}")
        return json.loads(rpath.read_text(encoding="utf-8"))

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in sorted(self.runs_dir.iterdir()):
            if not entry.is_dir() or entry.name == "approvals":
                continue
            if (entry / RUN_META_FILENAME).is_file():
                try:
                    st = self.inspect_status(entry.name)
                    out.append(
                        {
                            "run_id": st["run_id"],
                            "running": st["running"],
                            "latest_valid_checkpoint": st["latest_valid_checkpoint"],
                            "attempt_count": len(st["attempts"]),
                            "status": st["latest_receipt_summary"]["status"] if st["latest_receipt_summary"] else "in_progress_or_failed",
                            "final_step": st["latest_receipt_summary"]["final_step"] if st["latest_receipt_summary"] else None,
                        }
                    )
                except Exception:
                    continue
        return out
