"""Tests proving exact stop/resume parity, hard-kill recovery, tamper/fork rejection, and explicit migration."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest

from mlpt.checkpoint import verify_checkpoint, verify_cross_backend_migration
from mlpt.constants import FIXTURE_TINY_MODEL_CONFIG
from mlpt.manifest import build_default_manifest, write_human_approval
from mlpt.receipts import compare_receipts
from mlpt.runner import LocalRunner

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_manifest(run_id: str, *, optimizer: str = "adamw", max_steps: int = 8) -> dict:
    return build_default_manifest(
        run_id=run_id,
        device="cpu",
        optimizer=optimizer,
        precision="fp32",
        seed=12345,
        max_steps=max_steps,
        micro_batch_size=2,
        grad_accum_steps=2,
        seq_len=64,
        warmup_steps=2,
        eval_every_steps=2,
        checkpoint_every_steps=2,
        max_wall_seconds=120,
        max_rss_mb=4096,
        cpu_threads=2,
        model_config=FIXTURE_TINY_MODEL_CONFIG,
        repo_root=REPO_ROOT,
    )


@pytest.mark.parametrize("optimizer", ["adamw", "prime_muon_v012"])
def test_uninterrupted_vs_stop_and_resume_exact_parity(tmp_path: Path, optimizer: str) -> None:
    runs = tmp_path / "runs"
    approvals = tmp_path / "approvals"
    runner = LocalRunner(repo_root=REPO_ROOT, runs_dir=runs, approvals_dir=approvals)

    m_base = _make_manifest(f"base-{optimizer}", optimizer=optimizer, max_steps=6)
    write_human_approval(approvals, m_base, approved_by="pytest")
    r_base = runner.start_run(m_base, wait=True)
    assert r_base["status"] == "completed"

    m_res = _make_manifest(f"resume-{optimizer}", optimizer=optimizer, max_steps=6)
    write_human_approval(approvals, m_res, approved_by="pytest")
    r_part1 = runner.start_run(m_res, stop_after_step=3, inject_partial_tmp=True, wait=True)
    assert r_part1["status"] == "stopped_gracefully"
    assert r_part1["final_step"] == 3

    st = runner.inspect_status(m_res["run_id"])
    assert st["ignored_partial_tmp_dirs"], "expected injected partial tmp dir to be visible as ignored"
    assert st["latest_valid_checkpoint"].startswith("step_000003_")

    r_part2 = runner.resume_run(m_res["run_id"], wait=True)
    assert r_part2["status"] == "completed"
    assert r_part2["resumed_from_checkpoint"].startswith("step_000003_")

    comp = compare_receipts(
        r_base,
        r_part2,
        baseline_run_dir=runs / m_base["run_id"],
        candidate_run_dir=runs / m_res["run_id"],
    )
    assert comp["passed"], comp["failures"]
    assert comp["deltas"]["step_loss_max_abs_diff"] == 0.0
    assert comp["deltas"]["step_grad_norm_max_abs_diff"] == 0.0
    assert comp["deltas"]["val_nll_max_abs_diff"] == 0.0
    assert comp["deltas"]["model_tensor_max_abs_diff"] == 0.0
    assert comp["deltas"]["optimizer_state_max_abs_diff"] == 0.0


def test_hard_kill_preserves_last_valid_checkpoint_and_failed_attempt(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    approvals = tmp_path / "approvals"
    runner = LocalRunner(repo_root=REPO_ROOT, runs_dir=runs, approvals_dir=approvals)

    m_base = _make_manifest("hk-base", max_steps=6)
    write_human_approval(approvals, m_base, approved_by="pytest")
    r_base = runner.start_run(m_base, wait=True)
    assert r_base["status"] == "completed"

    m_hk = _make_manifest("hk-run", max_steps=6)
    write_human_approval(approvals, m_hk, approved_by="pytest")
    runner.start_run(m_hk, sleep_ms_per_step=600, wait=False)

    # Wait until at least step 2 checkpoint is durably committed, then hard-kill mid-run.
    deadline = time.time() + 30.0
    while time.time() < deadline:
        st = runner.inspect_status("hk-run")
        if st["latest_valid_checkpoint"] is not None:
            break
        time.sleep(0.1)
    assert runner.inspect_status("hk-run")["latest_valid_checkpoint"] is not None

    stop_info = runner.stop_run("hk-run", mode="hard", reason="pytest_hard_kill")
    assert stop_info["hard_killed"] is True

    st_after_kill = runner.inspect_status("hk-run")
    assert not st_after_kill["running"]
    assert st_after_kill["latest_valid_checkpoint"] is not None
    assert len(st_after_kill["attempts"]) == 1

    # Resume must pick up cleanly from the last committed valid checkpoint and finish exact parity!
    r_resumed = runner.resume_run("hk-run", wait=True)
    assert r_resumed["status"] == "completed"
    st_final = runner.inspect_status("hk-run")
    assert len(st_final["attempts"]) == 2  # failed/killed attempt preserved separately!

    comp = compare_receipts(
        r_base,
        r_resumed,
        baseline_run_dir=runs / "hk-base",
        candidate_run_dir=runs / "hk-run",
    )
    assert comp["passed"], comp["failures"]
    assert comp["deltas"]["model_tensor_max_abs_diff"] == 0.0
    assert comp["deltas"]["optimizer_state_max_abs_diff"] == 0.0


def test_rejects_incomplete_corrupt_forked_and_cross_backend_resume(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    approvals = tmp_path / "approvals"
    runner = LocalRunner(repo_root=REPO_ROOT, runs_dir=runs, approvals_dir=approvals)

    m = _make_manifest("reject-test", max_steps=4)
    write_human_approval(approvals, m, approved_by="pytest")
    r1 = runner.start_run(m, stop_after_step=2, wait=True)
    ckpt_dir = runs / "reject-test" / "checkpoints" / r1["latest_checkpoint_id"]

    # 1. Changed manifest / seed on resume must be rejected as fork.
    m_fork = copy.deepcopy(m)
    m_fork["seed"] = 99999
    write_human_approval(approvals, m_fork, approved_by="pytest")
    with pytest.raises(ValueError, match="changed manifest rejected"):
        runner.resume_run("reject-test", manifest_override=m_fork)

    # 2. Cross-backend / cross-optimizer check rejects silent resume.
    with pytest.raises(ValueError, match="cross-backend resume rejected"):
        verify_checkpoint(ckpt_dir, expected_device="cuda")
    with pytest.raises(ValueError, match="optimizer change on resume rejected"):
        verify_checkpoint(ckpt_dir, expected_optimizer="prime_muon_v012")

    # 3. Incomplete tmp dir rejected.
    bad_tmp = runs / "reject-test" / "checkpoints" / ".step_000003.tmp-abc"
    bad_tmp.mkdir(parents=True)
    with pytest.raises(ValueError, match="incomplete temporary checkpoint"):
        verify_checkpoint(bad_tmp)

    # 4. Corrupt checkpoint file rejected.
    (ckpt_dir / "scheduler.json").write_text('{"corrupt": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt checkpoint"):
        verify_checkpoint(ckpt_dir)


def test_explicit_cross_backend_migration_handoff_parity(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    approvals = tmp_path / "approvals"
    runner = LocalRunner(repo_root=REPO_ROOT, runs_dir=runs, approvals_dir=approvals)

    m_src = _make_manifest("mig-src", max_steps=2)
    write_human_approval(approvals, m_src, approved_by="pytest")
    r_src = runner.start_run(m_src, wait=True)
    src_ckpt = runs / "mig-src" / "checkpoints" / r_src["latest_checkpoint_id"]

    m_tgt = copy.deepcopy(m_src)
    m_tgt["run_id"] = "mig-tgt"
    m_tgt["notes"] = "explicit cpu->cpu handoff verification"
    out_dir = tmp_path / "migrated"
    mig_receipt = verify_cross_backend_migration(
        source_ckpt_dir=src_ckpt,
        target_manifest=m_tgt,
        allowed_root=REPO_ROOT,
        output_dir=out_dir,
    )
    assert mig_receipt["passed"] is True
    assert mig_receipt["not_a_same_run_resume"] is True
    assert mig_receipt["loss_abs_diff"] == 0.0
    assert mig_receipt["max_logit_abs_diff"] == 0.0
