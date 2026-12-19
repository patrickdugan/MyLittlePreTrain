"""Receipt comparison and verification utilities (uninterrupted vs stop/resume)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .checkpoint import tensor_state_sha256
from .constants import RECEIPT_SCHEMA_VERSION
from .hashing import atomic_write_json

from safetensors.torch import load_file as safetensors_load_file
import torch


def _max_abs_diff_seq(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    if not a:
        return 0.0
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _compare_safetensors(path_a: Path, path_b: Path) -> tuple[float, bool]:
    ta = safetensors_load_file(str(path_a), device="cpu")
    tb = safetensors_load_file(str(path_b), device="cpu")
    if set(ta.keys()) != set(tb.keys()):
        return float("inf"), False
    max_diff = 0.0
    for key in sorted(ta.keys()):
        if ta[key].shape != tb[key].shape or ta[key].dtype != tb[key].dtype:
            return float("inf"), False
        diff = float((ta[key].float() - tb[key].float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    exact = tensor_state_sha256(ta) == tensor_state_sha256(tb)
    return max_diff, exact


def _compare_optimizer_pt(path_a: Path, path_b: Path) -> tuple[float, bool]:
    sa = torch.load(path_a, map_location="cpu", weights_only=False)
    sb = torch.load(path_b, map_location="cpu", weights_only=False)
    max_diff = 0.0
    all_ok = True

    def _walk(xa: Any, xb: Any) -> None:
        nonlocal max_diff, all_ok
        if isinstance(xa, torch.Tensor) and isinstance(xb, torch.Tensor):
            if xa.shape != xb.shape or xa.dtype != xb.dtype:
                all_ok = False
                max_diff = float("inf")
                return
            d = float((xa.float() - xb.float()).abs().max().item()) if xa.numel() > 0 else 0.0
            max_diff = max(max_diff, d)
            if d > 0.0:
                all_ok = False
        elif isinstance(xa, dict) and isinstance(xb, dict):
            if set(xa.keys()) != set(xb.keys()):
                all_ok = False
                max_diff = float("inf")
                return
            for k in xa:
                _walk(xa[k], xb[k])
        elif isinstance(xa, (list, tuple)) and isinstance(xb, (list, tuple)):
            if len(xa) != len(xb):
                all_ok = False
                max_diff = float("inf")
                return
            for va, vb in zip(xa, xb):
                _walk(va, vb)
        else:
            if xa != xb:
                all_ok = False

    _walk(sa, sb)
    return max_diff, all_ok


def compare_receipts(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_run_dir: Path | None = None,
    candidate_run_dir: Path | None = None,
    loss_abs_tol: float | None = None,
    grad_norm_abs_tol: float | None = None,
    val_nll_abs_tol: float | None = None,
    state_tensor_abs_tol: float | None = None,
) -> dict[str, Any]:
    """Compare two run receipts (e.g., uninterrupted vs stop/resume) against declared tolerances."""
    tol_cfg = baseline.get("config", {}).get("tolerances", {})
    l_tol = float(tol_cfg.get("loss_abs_tol", 1e-6) if loss_abs_tol is None else loss_abs_tol)
    g_tol = float(tol_cfg.get("grad_norm_abs_tol", 1e-6) if grad_norm_abs_tol is None else grad_norm_abs_tol)
    v_tol = float(tol_cfg.get("val_nll_abs_tol", 1e-6) if val_nll_abs_tol is None else val_nll_abs_tol)
    s_tol = float(tol_cfg.get("state_tensor_abs_tol", 0.0) if state_tensor_abs_tol is None else state_tensor_abs_tol)

    checks: dict[str, bool] = {}
    failures: list[str] = []

    def _check(name: str, ok: bool, detail: str) -> None:
        checks[name] = bool(ok)
        if not ok:
            failures.append(f"{name}: {detail}")

    # Input & config identity (must match identically).
    for key in ("model_config_sha256", "tokenizer_sha256", "shard_order_sha256"):
        va = baseline.get("input_hashes", {}).get(key)
        vb = candidate.get("input_hashes", {}).get(key)
        _check(f"input_{key}_match", va == vb, f"{va} != {vb}")

    for cfg_key in ("device", "precision", "optimizer", "seed", "model_parameters"):
        va = baseline.get("config", {}).get(cfg_key)
        vb = candidate.get("config", {}).get(cfg_key)
        _check(f"config_{cfg_key}_match", va == vb, f"{va!r} != {vb!r}")

    _check("both_completed", baseline.get("status") == "completed" and candidate.get("status") == "completed", f"statuses=({baseline.get('status')!r}, {candidate.get('status')!r})")

    # Exact batch stream & zero skipped/repeated batches.
    ia = baseline.get("integrity", {})
    ib = candidate.get("integrity", {})
    _check("stream_sha256_match", ia.get("stream_sha256") == ib.get("stream_sha256"), f"{ia.get('stream_sha256')} != {ib.get('stream_sha256')}")
    _check("batch_digests_sha256_match", ia.get("batch_digests_sha256") == ib.get("batch_digests_sha256"), f"{ia.get('batch_digests_sha256')} != {ib.get('batch_digests_sha256')}")
    _check(
        "no_repeated_or_skipped_batches",
        ib.get("batch_digest_count") == ib.get("unique_batch_digest_count") == ia.get("batch_digest_count"),
        f"base={ia.get('batch_digest_count')}, cand_total={ib.get('batch_digest_count')}, cand_unique={ib.get('unique_batch_digest_count')}",
    )

    # Exact counters (excluding discarded_positions_failed_attempts which is reported separately).
    exact_count_keys = (
        "corpus_unique_train_examples",
        "corpus_unique_val_examples",
        "optimizer_steps",
        "micro_batches",
        "total_positions",
        "non_pad_positions",
        "supervised_tokens",
        "prompt_unsupervised_tokens",
        "padding_tokens",
        "epoch_repeated_examples",
        "eval_events",
        "eval_prompts_total",
        "eval_positions_total",
        "eval_supervised_tokens_total",
    )
    ca = baseline.get("counts", {})
    cb = candidate.get("counts", {})
    for ck in exact_count_keys:
        _check(f"count_{ck}_exact", ca.get(ck) == cb.get(ck), f"{ca.get(ck)} != {cb.get(ck)}")
    _check("zero_replayed_committed_tokens", cb.get("replayed_tokens", -1) == 0, f"replayed_tokens={cb.get('replayed_tokens')}")

    # State hash equality.
    sa_h = ia.get("state_hashes", {})
    sb_h = ib.get("state_hashes", {})
    for sk in ("model_tensor_sha256", "optimizer_state_sha256", "scheduler_state_sha256", "stream_sha256", "cursor_sha256"):
        _check(f"state_{sk}_match", sa_h.get(sk) == sb_h.get(sk), f"{sa_h.get(sk)} != {sb_h.get(sk)}")

    # Optional tensor-level diff inspection when run directories are present.
    model_max_diff: float | None = None
    opt_max_diff: float | None = None
    if baseline_run_dir and candidate_run_dir:
        ckpt_a = baseline_run_dir / "checkpoints" / str(baseline.get("latest_checkpoint_id", ""))
        ckpt_b = candidate_run_dir / "checkpoints" / str(candidate.get("latest_checkpoint_id", ""))
        if (ckpt_a / "model.safetensors").is_file() and (ckpt_b / "model.safetensors").is_file():
            model_max_diff, _ = _compare_safetensors(ckpt_a / "model.safetensors", ckpt_b / "model.safetensors")
            _check("model_tensor_max_diff_within_tol", model_max_diff <= s_tol, f"max_diff={model_max_diff} > {s_tol}")
        if (ckpt_a / "optimizer.pt").is_file() and (ckpt_b / "optimizer.pt").is_file():
            opt_max_diff, _ = _compare_optimizer_pt(ckpt_a / "optimizer.pt", ckpt_b / "optimizer.pt")
            _check("optimizer_state_max_diff_within_tol", opt_max_diff <= s_tol, f"max_diff={opt_max_diff} > {s_tol}")

    # Loss, grad norm, and eval NLL comparisons.
    ma = baseline.get("metrics", {})
    mb = candidate.get("metrics", {})
    loss_max_diff = _max_abs_diff_seq(ma.get("step_losses", []), mb.get("step_losses", []))
    grad_max_diff = _max_abs_diff_seq(ma.get("step_grad_norms", []), mb.get("step_grad_norms", []))
    eval_steps_a = [e["step"] for e in ma.get("eval_history", [])]
    eval_steps_b = [e["step"] for e in mb.get("eval_history", [])]
    eval_nlls_a = [e["val_nll"] for e in ma.get("eval_history", [])]
    eval_nlls_b = [e["val_nll"] for e in mb.get("eval_history", [])]
    val_nll_max_diff = _max_abs_diff_seq(eval_nlls_a, eval_nlls_b)

    _check("eval_schedule_exact", eval_steps_a == eval_steps_b, f"{eval_steps_a} != {eval_steps_b}")
    _check("loss_within_tol", math.isfinite(loss_max_diff) and loss_max_diff <= l_tol, f"max_diff={loss_max_diff} > {l_tol}")
    _check("grad_norm_within_tol", math.isfinite(grad_max_diff) and grad_max_diff <= g_tol, f"max_diff={grad_max_diff} > {g_tol}")
    _check("val_nll_within_tol", math.isfinite(val_nll_max_diff) and val_nll_max_diff <= v_tol, f"max_diff={val_nll_max_diff} > {v_tol}")

    passed = all(checks.values())
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "kind": "resume_parity_comparison",
        "passed": passed,
        "baseline_run_id": baseline.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "candidate_resumed_from_checkpoint": candidate.get("resumed_from_checkpoint"),
        "candidate_discarded_positions_failed_attempts": cb.get("discarded_positions_failed_attempts", 0),
        "tolerances": {
            "loss_abs_tol": l_tol,
            "grad_norm_abs_tol": g_tol,
            "val_nll_abs_tol": v_tol,
            "state_tensor_abs_tol": s_tol,
        },
        "deltas": {
            "step_loss_max_abs_diff": loss_max_diff,
            "step_grad_norm_max_abs_diff": grad_max_diff,
            "val_nll_max_abs_diff": val_nll_max_diff,
            "model_tensor_max_abs_diff": model_max_diff,
            "optimizer_state_max_abs_diff": opt_max_diff,
        },
        "checks": checks,
        "failures": failures,
        "overhead_comparison": {
            "baseline_timing_cumulative": baseline.get("timing_cumulative"),
            "candidate_timing_cumulative": candidate.get("timing_cumulative"),
        },
    }


def write_comparison_receipt(path: Path, comparison: dict[str, Any]) -> None:
    atomic_write_json(path, comparison)
