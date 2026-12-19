"""Deterministic causal LM training engine with exact accounting and atomic checkpoints."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import safetensors
import torch
import torch.nn.functional as F

from .checkpoint import (
    find_latest_valid_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from .constants import (
    RECEIPT_FILENAME,
    RECEIPT_SCHEMA_VERSION,
    STOP_SENTINEL_FILENAME,
    VERSION,
)
from .data import DeterministicBatchStream, EncodedExample, load_encoded_split
from .hashing import atomic_write_json, scrub_local_paths, sha256_bytes, sha256_json
from .manifest import manifest_sha256, validate_manifest
from .model import ModelConfig, TinyCausalLM
from .optimizers import OptimizerConfig, build_optimizer
from .tokenizer import ByteTokenizer


def _compute_lr(step_1based: int, sched: dict[str, Any], base_lr: float) -> float:
    name = str(sched["name"])
    if name == "constant":
        return base_lr
    warmup = int(sched["warmup_steps"])
    total = int(sched["total_steps"])
    min_ratio = float(sched.get("min_lr_ratio", 0.1))
    if warmup > 0 and step_1based <= warmup:
        return base_lr * (step_1based / warmup)
    if total <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, (step_1based - warmup) / (total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _git_info(repo_root: Path) -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": "unknown", "git_dirty": None}


def _rss_mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024.0 * 1024.0)


@torch.no_grad()
def evaluate_model(
    model: TinyCausalLM,
    examples: list[EncodedExample],
    *,
    device: torch.device,
    micro_batch_size: int,
    precision: str,
    ignore_index: int = -100,
) -> tuple[dict[str, Any], float]:
    """Run deterministic held-out evaluation and return counts, NLL, and wall time."""
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_sup = 0
    total_non_pad = 0
    total_pad = 0
    total_prompt_unsup = 0
    total_positions = 0
    use_bf16 = device.type == "cuda" and precision == "bf16-autocast-fp32-master"

    for start in range(0, len(examples), micro_batch_size):
        chunk = examples[start : start + micro_batch_size]
        inp = torch.tensor([ex.input_ids for ex in chunk], dtype=torch.long, device=device)
        lbl = torch.tensor([ex.labels for ex in chunk], dtype=torch.long, device=device)
        if use_bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inp)
            loss_sum = F.cross_entropy(logits.float().view(-1, logits.size(-1)), lbl.view(-1), ignore_index=ignore_index, reduction="sum")
        else:
            logits = model(inp)
            loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), lbl.view(-1), ignore_index=ignore_index, reduction="sum")

        total_loss_sum += float(loss_sum.item())
        for ex in chunk:
            total_sup += ex.supervised_len
            total_non_pad += ex.non_pad_len
            total_pad += ex.padding_len
            total_prompt_unsup += ex.prompt_unsupervised_len
            total_positions += len(ex.input_ids)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if was_training:
        model.train()
    elapsed = time.perf_counter() - t0
    val_nll = (total_loss_sum / total_sup) if total_sup > 0 else float("nan")
    return (
        {
            "val_nll": val_nll,
            "val_loss_sum": total_loss_sum,
            "eval_prompts": len(examples),
            "eval_total_positions": total_positions,
            "eval_non_pad_positions": total_non_pad,
            "eval_supervised_tokens": total_sup,
            "eval_prompt_unsupervised_tokens": total_prompt_unsup,
            "eval_padding_tokens": total_pad,
            "eval_wall_s": elapsed,
        },
        elapsed,
    )


def _seed_everything(seed: int, device_str: str, cpu_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_str == "cpu":
        torch.set_num_threads(cpu_threads)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
    except Exception:
        # On CUDA without CUBLAS_WORKSPACE_CONFIG, fail loudly rather than silently drift.
        raise


def _check_stop_sentinel(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / STOP_SENTINEL_FILENAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"mode": "graceful", "reason": "unreadable_stop_sentinel"}


def execute_training_attempt(
    *,
    run_dir: Path,
    attempt_dir: Path,
    manifest: dict[str, Any],
    allowed_root: Path,
    action: str = "start",
    resume_checkpoint: Path | None = None,
    stop_after_step: int | None = None,
    sleep_ms_per_step: int = 0,
    inject_partial_tmp_before_exit: bool = False,
    invoked_command: list[str] | None = None,
    approval_record: dict[str, Any] | None = None,
    discarded_positions_prior_attempts: int = 0,
) -> dict[str, Any]:
    """Execute one training attempt (start or exact resume) and write a receipt."""
    t_attempt_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = _rss_mb(proc)

    attempt_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = attempt_dir / "heartbeat.json"
    progress_log_path = attempt_dir / "progress.jsonl"

    report = validate_manifest(manifest, allowed_root=allowed_root, raise_on_error=True)
    m_sha = report.manifest_sha256
    device_str = manifest["device"]
    precision = manifest["precision"]
    opt_name = manifest["optimizer"]["name"]
    seed = int(manifest["seed"])
    cpu_threads = int(manifest.get("cpu_threads", 1))
    seq_len = int(manifest["packing"]["seq_len"])
    mbs = int(manifest["packing"]["micro_batch_size"])
    gas = int(manifest["packing"]["grad_accum_steps"])
    ignore_index = int(manifest["packing"]["ignore_index"])
    max_steps = int(manifest["budget"]["max_steps"])
    max_wall_s = float(manifest["budget"]["max_wall_seconds"])
    max_rss_mb = float(manifest["budget"]["max_rss_mb"])
    eval_every = int(manifest["budget"]["eval_every_steps"])
    ckpt_every = int(manifest["budget"]["checkpoint_every_steps"])

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested device 'cuda' is unavailable in this Python environment")

    _seed_everything(seed, device_str, cpu_threads)
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_init_data = time.perf_counter()
    tok = ByteTokenizer.from_file(allowed_root / manifest["tokenizer"]["path"])
    train_examples = load_encoded_split(allowed_root, manifest["data"]["train_shards"], tok, seq_len, ignore_index)
    val_examples = load_encoded_split(allowed_root, manifest["data"]["val_shards"], tok, seq_len, ignore_index)
    stream = DeterministicBatchStream(
        train_examples, seed=seed, micro_batch_size=mbs, seq_len=seq_len, ignore_index=ignore_index
    )

    mcfg = ModelConfig.from_dict(manifest["model"])
    model = TinyCausalLM(mcfg).to(device)
    opt_cfg = OptimizerConfig(
        name=opt_name,
        lr=float(manifest["optimizer"]["lr"]),
        weight_decay=float(manifest["optimizer"]["weight_decay"]),
        beta1=float(manifest["optimizer"].get("beta1", 0.9)),
        beta2=float(manifest["optimizer"].get("beta2", 0.95)),
        eps=float(manifest["optimizer"].get("eps", 1e-8)),
        muon_momentum=float(manifest["optimizer"].get("muon_momentum", 0.95)),
    )
    optimizer = build_optimizer(model, opt_cfg)
    data_and_model_init_s = time.perf_counter() - t_init_data

    # Initialize cumulative counters & overhead buckets.
    counters: dict[str, Any] = {
        "corpus_unique_train_examples": len(train_examples),
        "corpus_unique_val_examples": len(val_examples),
        "optimizer_steps": 0,
        "micro_batches": 0,
        "total_positions": 0,
        "non_pad_positions": 0,
        "supervised_tokens": 0,
        "prompt_unsupervised_tokens": 0,
        "padding_tokens": 0,
        "epoch_repeated_examples": 0,
        "replayed_tokens": 0,
        "discarded_positions_failed_attempts": int(discarded_positions_prior_attempts),
        "eval_events": 0,
        "eval_prompts_total": 0,
        "eval_positions_total": 0,
        "eval_supervised_tokens_total": 0,
        "eval_history": [],
        "cumulative_train_wall_s": 0.0,
        "cumulative_eval_wall_s": 0.0,
        "cumulative_checkpoint_save_s": 0.0,
        "cumulative_checkpoint_restore_s": 0.0,
        "cumulative_host_overhead_s": 0.0,
        "checkpoint_saves": 0,
    }
    scheduler_state: dict[str, Any] = {
        "name": manifest["scheduler"]["name"],
        "warmup_steps": int(manifest["scheduler"]["warmup_steps"]),
        "total_steps": int(manifest["scheduler"]["total_steps"]),
        "min_lr_ratio": float(manifest["scheduler"].get("min_lr_ratio", 0.1)),
        "base_lr": float(manifest["optimizer"]["lr"]),
        "step": 0,
        "last_lr": 0.0,
    }
    batch_history: list[dict[str, Any]] = []
    resumed_from_checkpoint: str | None = None
    attempt_restore_s = 0.0
    attempt_save_s = 0.0
    attempt_save_count = 0
    attempt_train_s = 0.0
    attempt_eval_s = 0.0
    attempt_host_s = data_and_model_init_s
    attempt_start_step = 0
    attempt_positions_added = 0
    attempt_supervised_added = 0
    attempt_checkpoint_sizes_bytes: list[int] = []

    if action == "resume":
        ckpt_dir = resume_checkpoint or find_latest_valid_checkpoint(checkpoints_dir)
        if ckpt_dir is None:
            raise ValueError(f"no valid checkpoint found in {checkpoints_dir} for resume")
        meta, loaded_sched, loaded_cursor, loaded_counters, loaded_history, restore_s = load_checkpoint(
            ckpt_dir,
            model=model,
            optimizer=optimizer,
            expected_manifest_sha256=m_sha,
            expected_device=device_str,
            expected_optimizer=opt_name,
            expected_precision=precision,
            expected_input_hashes=report.input_hashes,
        )
        stream.load_cursor_state(loaded_cursor)
        scheduler_state = loaded_sched
        counters = loaded_counters
        counters["discarded_positions_failed_attempts"] = max(
            int(counters.get("discarded_positions_failed_attempts", 0)),
            int(discarded_positions_prior_attempts),
        )
        batch_history = loaded_history
        resumed_from_checkpoint = meta["checkpoint_id"]
        attempt_restore_s = restore_s
        counters["cumulative_checkpoint_restore_s"] = float(counters.get("cumulative_checkpoint_restore_s", 0.0)) + restore_s
        attempt_start_step = int(counters["optimizer_steps"])
        peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))
    elif action != "start":
        raise ValueError(f"unsupported worker action: {action!r}")

    status = "running"
    stop_reason: str | None = None
    last_ckpt_id: str | None = resumed_from_checkpoint
    last_ckpt_meta: dict[str, Any] | None = None
    use_bf16 = device.type == "cuda" and precision == "bf16-autocast-fp32-master"
    grad_clip = 1.0

    # Clear any stale stop sentinel when explicitly resuming.
    if action == "resume":
        sentinel = run_dir / STOP_SENTINEL_FILENAME
        if sentinel.exists():
            sentinel.unlink()

    try:
        # Step 0 held-out eval only on a fresh start (never repeated on resume).
        if action == "start" and counters["optimizer_steps"] == 0:
            ev, ev_s = evaluate_model(
                model, val_examples, device=device, micro_batch_size=mbs, precision=precision, ignore_index=ignore_index
            )
            ev["step"] = 0
            counters["eval_history"].append(ev)
            counters["eval_events"] += 1
            counters["eval_prompts_total"] += ev["eval_prompts"]
            counters["eval_positions_total"] += ev["eval_total_positions"]
            counters["eval_supervised_tokens_total"] += ev["eval_supervised_tokens"]
            counters["cumulative_eval_wall_s"] += ev_s
            attempt_eval_s += ev_s
            peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))

        model.train()
        current_step = int(counters["optimizer_steps"])
        last_saved_step = current_step if action == "resume" else -1

        while current_step < max_steps:
            # Check stop sentinel or wall budget before starting the next step.
            elapsed_attempt = time.perf_counter() - t_attempt_start
            if elapsed_attempt >= max_wall_s:
                status = "stopped_wall_limit"
                stop_reason = f"max_wall_seconds={max_wall_s} reached before step {current_step + 1}"
                break
            sentinel = _check_stop_sentinel(run_dir)
            if sentinel is not None:
                status = "stopped_gracefully"
                stop_reason = str(sentinel.get("reason", "stop_requested"))
                break

            next_step = current_step + 1
            t_host_step = time.perf_counter()
            lr = _compute_lr(next_step, scheduler_state, float(manifest["optimizer"]["lr"]))
            optimizer.set_lr(lr)
            optimizer.zero_grad(set_to_none=True)

            # Pre-draw step micro-batches so loss denominator is exact supervised tokens per step.
            step_batches = [stream.next_micro_batch(step_idx=next_step, micro_idx=m, device=device) for m in range(gas)]
            step_sup_total = sum(mb.supervised_tokens for mb in step_batches)
            step_non_pad_total = sum(mb.non_pad_positions for mb in step_batches)
            step_total_pos = sum(mb.total_positions for mb in step_batches)
            step_prompt_unsup_total = sum(mb.prompt_unsupervised_tokens for mb in step_batches)
            step_pad_total = sum(mb.padding_tokens for mb in step_batches)
            step_epoch_repeats = sum(mb.epoch_repeated_examples for mb in step_batches)
            if step_sup_total <= 0:
                raise RuntimeError(f"step {next_step} has zero supervised tokens")
            host_s = time.perf_counter() - t_host_step

            # Record live uncommitted step start (used only to quantify discarded work after hard kill).
            atomic_write_json(
                heartbeat_path,
                {
                    "pid": os.getpid(),
                    "status": "in_step",
                    "committed_step": current_step,
                    "inflight_step": next_step,
                    "inflight_positions": step_total_pos,
                    "inflight_non_pad_positions": step_non_pad_total,
                    "inflight_supervised_tokens": step_sup_total,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

            t_train_step = time.perf_counter()
            step_loss_sum = 0.0
            for mb in step_batches:
                if use_bf16:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(mb.input_ids)
                    loss_sum = F.cross_entropy(
                        logits.float().view(-1, mcfg.vocab_size),
                        mb.labels.view(-1),
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                else:
                    logits = model(mb.input_ids)
                    loss_sum = F.cross_entropy(
                        logits.view(-1, mcfg.vocab_size),
                        mb.labels.view(-1),
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                step_loss_sum += float(loss_sum.item())
                (loss_sum / float(step_sup_total)).backward()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_s = time.perf_counter() - t_train_step

            if sleep_ms_per_step > 0:
                time.sleep(sleep_ms_per_step / 1000.0)

            step_loss = step_loss_sum / float(step_sup_total)
            current_step = next_step
            scheduler_state["step"] = current_step
            scheduler_state["last_lr"] = lr

            counters["optimizer_steps"] = current_step
            counters["micro_batches"] += gas
            counters["total_positions"] += step_total_pos
            counters["non_pad_positions"] += step_non_pad_total
            counters["supervised_tokens"] += step_sup_total
            counters["prompt_unsupervised_tokens"] += step_prompt_unsup_total
            counters["padding_tokens"] += step_pad_total
            counters["epoch_repeated_examples"] += step_epoch_repeats
            counters["cumulative_train_wall_s"] += train_s
            counters["cumulative_host_overhead_s"] += host_s
            attempt_train_s += train_s
            attempt_host_s += host_s
            attempt_positions_added += step_total_pos
            attempt_supervised_added += step_sup_total

            step_record = {
                "step": current_step,
                "lr": lr,
                "loss": step_loss,
                "grad_norm": grad_norm,
                "total_positions": step_total_pos,
                "non_pad_positions": step_non_pad_total,
                "supervised_tokens": step_sup_total,
                "prompt_unsupervised_tokens": step_prompt_unsup_total,
                "padding_tokens": step_pad_total,
                "epoch_repeated_examples": step_epoch_repeats,
                "batch_digests": [mb.batch_digest for mb in step_batches],
                "record_ids": [mb.record_ids for mb in step_batches],
                "epoch_offsets": [mb.epoch_offsets for mb in step_batches],
                "stream_sha256": stream.stream_sha256,
                "train_step_s": train_s,
            }
            batch_history.append(step_record)
            with progress_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(step_record, sort_keys=True) + "\n")
                fh.flush()

            peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))
            if peak_rss_mb > max_rss_mb:
                status = "stopped_rss_limit"
                stop_reason = f"peak_rss_mb={peak_rss_mb:.1f} exceeded limit {max_rss_mb:.1f}"
                ckpt_dir, ckpt_meta, save_s = save_checkpoint(
                    checkpoints_dir,
                    step=current_step,
                    model=model,
                    optimizer=optimizer,
                    scheduler_state=scheduler_state,
                    data_cursor=stream.cursor_state(),
                    counters=counters,
                    manifest=manifest,
                    input_hashes=report.input_hashes,
                    batch_history=batch_history,
                )
                last_ckpt_id = ckpt_meta["checkpoint_id"]
                last_ckpt_meta = ckpt_meta
                last_saved_step = current_step
                attempt_save_s += save_s
                attempt_save_count += 1
                counters["cumulative_checkpoint_save_s"] += save_s
                counters["checkpoint_saves"] += 1
                attempt_checkpoint_sizes_bytes.append(sum(p.stat().st_size for p in ckpt_dir.iterdir() if p.is_file()))
                break

            # Periodic eval.
            if current_step % eval_every == 0 or current_step == max_steps:
                ev, ev_s = evaluate_model(
                    model, val_examples, device=device, micro_batch_size=mbs, precision=precision, ignore_index=ignore_index
                )
                ev["step"] = current_step
                counters["eval_history"].append(ev)
                counters["eval_events"] += 1
                counters["eval_prompts_total"] += ev["eval_prompts"]
                counters["eval_positions_total"] += ev["eval_total_positions"]
                counters["eval_supervised_tokens_total"] += ev["eval_supervised_tokens"]
                counters["cumulative_eval_wall_s"] += ev_s
                attempt_eval_s += ev_s
                peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))

            # Periodic checkpoint, graceful stop, or test hook stop_after_step.
            sentinel_after = _check_stop_sentinel(run_dir)
            hit_hook_stop = stop_after_step is not None and current_step >= stop_after_step
            need_save = (
                (current_step % ckpt_every == 0)
                or (current_step == max_steps)
                or (sentinel_after is not None)
                or hit_hook_stop
            )
            if need_save and current_step != last_saved_step:
                ckpt_dir, ckpt_meta, save_s = save_checkpoint(
                    checkpoints_dir,
                    step=current_step,
                    model=model,
                    optimizer=optimizer,
                    scheduler_state=scheduler_state,
                    data_cursor=stream.cursor_state(),
                    counters=counters,
                    manifest=manifest,
                    input_hashes=report.input_hashes,
                    batch_history=batch_history,
                )
                last_ckpt_id = ckpt_meta["checkpoint_id"]
                last_ckpt_meta = ckpt_meta
                last_saved_step = current_step
                attempt_save_s += save_s
                attempt_save_count += 1
                counters["cumulative_checkpoint_save_s"] += save_s
                counters["checkpoint_saves"] += 1
                attempt_checkpoint_sizes_bytes.append(sum(p.stat().st_size for p in ckpt_dir.iterdir() if p.is_file()))
                peak_rss_mb = max(peak_rss_mb, _rss_mb(proc))

            atomic_write_json(
                heartbeat_path,
                {
                    "pid": os.getpid(),
                    "status": "committed",
                    "committed_step": current_step,
                    "last_checkpoint_id": last_ckpt_id,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

            if sentinel_after is not None:
                status = "stopped_gracefully"
                stop_reason = str(sentinel_after.get("reason", "stop_requested"))
                break
            if hit_hook_stop:
                if inject_partial_tmp_before_exit:
                    partial = checkpoints_dir / f".step_{current_step + 1:06d}.tmp-partial"
                    partial.mkdir(parents=True, exist_ok=True)
                    (partial / "model.safetensors").write_bytes(b"PARTIAL_CORRUPT")
                status = "stopped_gracefully"
                stop_reason = f"stop_after_step={stop_after_step}"
                break

        if status == "running":
            if current_step >= max_steps:
                status = "completed"
                stop_reason = "reached_max_steps"
            else:
                status = "stopped_gracefully"
                stop_reason = stop_reason or "loop_exited"

        # Ensure a checkpoint exists on graceful stop even if exited before step loop.
        if last_saved_step != current_step and status.startswith("stopped"):
            ckpt_dir, ckpt_meta, save_s = save_checkpoint(
                checkpoints_dir,
                step=current_step,
                model=model,
                optimizer=optimizer,
                scheduler_state=scheduler_state,
                data_cursor=stream.cursor_state(),
                counters=counters,
                manifest=manifest,
                input_hashes=report.input_hashes,
                batch_history=batch_history,
            )
            last_ckpt_id = ckpt_meta["checkpoint_id"]
            last_ckpt_meta = ckpt_meta
            last_saved_step = current_step
            attempt_save_s += save_s
            attempt_save_count += 1
            counters["cumulative_checkpoint_save_s"] += save_s
            counters["checkpoint_saves"] += 1
            attempt_checkpoint_sizes_bytes.append(sum(p.stat().st_size for p in ckpt_dir.iterdir() if p.is_file()))

    except Exception as exc:
        status = "failed"
        stop_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        total_attempt_wall_s = time.perf_counter() - t_attempt_start
        accounted_s = attempt_train_s + attempt_eval_s + attempt_save_s + attempt_restore_s + attempt_host_s
        unaccounted_overhead_s = max(0.0, total_attempt_wall_s - accounted_s)
        total_host_overhead_s = attempt_host_s + unaccounted_overhead_s

        cuda_peak_alloc_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        )
        cuda_peak_reserved_mb = (
            float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        )

        # Final checkpoint state hashes (from last saved checkpoint, if any).
        final_state_hashes = last_ckpt_meta["state_hashes"] if last_ckpt_meta else {}
        if not final_state_hashes and last_ckpt_id:
            ptr = checkpoints_dir / last_ckpt_id / "CHECKPOINT_COMPLETE.json"
            if ptr.is_file():
                final_state_hashes = json.loads(ptr.read_text(encoding="utf-8")).get("state_hashes", {})

        eval_hist = counters["eval_history"]
        first_val_nll = eval_hist[0]["val_nll"] if eval_hist else None
        last_val_nll = eval_hist[-1]["val_nll"] if eval_hist else None
        cum_train_s = float(counters["cumulative_train_wall_s"])
        cum_total_s = (
            cum_train_s
            + float(counters["cumulative_eval_wall_s"])
            + float(counters["cumulative_checkpoint_save_s"])
            + float(counters["cumulative_checkpoint_restore_s"])
            + float(counters["cumulative_host_overhead_s"])
        )

        all_batch_digests = [d for row in batch_history for d in row["batch_digests"]]
        batch_digests_sha256 = sha256_json(all_batch_digests)

        receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "mlpt_version": VERSION,
            "run_id": manifest["run_id"],
            "attempt_id": attempt_dir.name,
            "action": action,
            "status": status,
            "stop_reason": stop_reason,
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "latest_checkpoint_id": last_ckpt_id,
            "attempt_start_step": attempt_start_step,
            "final_step": int(counters["optimizer_steps"]),
            "manifest_sha256": m_sha,
            "input_hashes": report.input_hashes,
            "approval": approval_record,
            "code": _git_info(allowed_root),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "cpu_threads": cpu_threads,
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "numpy": np.__version__,
                "safetensors": safetensors.__version__,
                "psutil": psutil.__version__,
                "vramorama_lease": os.environ.get("VRAMORAMA_LEASE"),
                "vramorama_owner": os.environ.get("VRAMORAMA_OWNER"),
            },
            "config": {
                "device": device_str,
                "precision": precision,
                "optimizer": opt_name,
                "optimizer_metadata": optimizer.metadata(),
                "model_parameters": model.parameter_count(),
                "model": mcfg.to_dict(),
                "seed": seed,
                "packing": manifest["packing"],
                "budget": manifest["budget"],
                "tolerances": manifest.get("tolerances", {}),
            },
            "command": invoked_command or [],
            "counts": {
                "corpus_unique_train_examples": counters["corpus_unique_train_examples"],
                "corpus_unique_val_examples": counters["corpus_unique_val_examples"],
                "optimizer_steps": counters["optimizer_steps"],
                "micro_batches": counters["micro_batches"],
                "total_positions": counters["total_positions"],
                "non_pad_positions": counters["non_pad_positions"],
                "supervised_tokens": counters["supervised_tokens"],
                "prompt_unsupervised_tokens": counters["prompt_unsupervised_tokens"],
                "padding_tokens": counters["padding_tokens"],
                "epoch_repeated_examples": counters["epoch_repeated_examples"],
                "replayed_tokens": counters["replayed_tokens"],
                "discarded_positions_failed_attempts": counters["discarded_positions_failed_attempts"],
                "eval_events": counters["eval_events"],
                "eval_prompts_total": counters["eval_prompts_total"],
                "eval_positions_total": counters["eval_positions_total"],
                "eval_supervised_tokens_total": counters["eval_supervised_tokens_total"],
                "checkpoint_saves": counters["checkpoint_saves"],
            },
            "timing_attempt": {
                "train_wall_s": attempt_train_s,
                "eval_wall_s": attempt_eval_s,
                "checkpoint_save_s": attempt_save_s,
                "checkpoint_save_count": attempt_save_count,
                "checkpoint_restore_s": attempt_restore_s,
                "host_overhead_s": total_host_overhead_s,
                "total_wall_s": total_attempt_wall_s,
                "checkpoint_sizes_bytes": attempt_checkpoint_sizes_bytes,
            },
            "timing_cumulative": {
                "train_wall_s": cum_train_s,
                "eval_wall_s": float(counters["cumulative_eval_wall_s"]),
                "checkpoint_save_s": float(counters["cumulative_checkpoint_save_s"]),
                "checkpoint_restore_s": float(counters["cumulative_checkpoint_restore_s"]),
                "host_overhead_s": float(counters["cumulative_host_overhead_s"]),
                "total_wall_s": cum_total_s,
            },
            "throughput_attempt": {
                "train_positions_per_s_compute": (attempt_positions_added / attempt_train_s) if attempt_train_s > 0 else 0.0,
                "supervised_tokens_per_s_compute": (attempt_supervised_added / attempt_train_s) if attempt_train_s > 0 else 0.0,
                "train_positions_per_s_end_to_end": (attempt_positions_added / total_attempt_wall_s) if total_attempt_wall_s > 0 else 0.0,
                "supervised_tokens_per_s_end_to_end": (attempt_supervised_added / total_attempt_wall_s) if total_attempt_wall_s > 0 else 0.0,
            },
            "throughput_cumulative": {
                "train_positions_per_s_compute": (counters["total_positions"] / cum_train_s) if cum_train_s > 0 else 0.0,
                "non_pad_positions_per_s_compute": (counters["non_pad_positions"] / cum_train_s) if cum_train_s > 0 else 0.0,
                "supervised_tokens_per_s_compute": (counters["supervised_tokens"] / cum_train_s) if cum_train_s > 0 else 0.0,
                "train_positions_per_s_end_to_end": (counters["total_positions"] / cum_total_s) if cum_total_s > 0 else 0.0,
                "supervised_tokens_per_s_end_to_end": (counters["supervised_tokens"] / cum_total_s) if cum_total_s > 0 else 0.0,
            },
            "memory": {
                "peak_rss_mb": round(peak_rss_mb, 3),
                "cuda_peak_allocated_mb": round(cuda_peak_alloc_mb, 3),
                "cuda_peak_reserved_mb": round(cuda_peak_reserved_mb, 3),
            },
            "metrics": {
                "first_val_nll": first_val_nll,
                "last_val_nll": last_val_nll,
                "eval_history": eval_hist,
                "step_losses": [row["loss"] for row in batch_history],
                "step_grad_norms": [row["grad_norm"] for row in batch_history],
                "step_lrs": [row["lr"] for row in batch_history],
            },
            "integrity": {
                "stream_sha256": stream.stream_sha256,
                "batch_digests_sha256": batch_digests_sha256,
                "batch_digest_count": len(all_batch_digests),
                "unique_batch_digest_count": len(set(all_batch_digests)),
                "state_hashes": final_state_hashes,
            },
        }
        scrubbed = scrub_local_paths(receipt, extra_roots=(allowed_root,))
        atomic_write_json(attempt_dir / RECEIPT_FILENAME, scrubbed)
        if status in ("completed", "stopped_gracefully", "stopped_wall_limit", "stopped_rss_limit"):
            atomic_write_json(run_dir / RECEIPT_FILENAME, scrubbed)
        return scrubbed
