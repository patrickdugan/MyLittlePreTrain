"""Immutable atomic checkpoint save, strict integrity verification, and exact restore."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .constants import (
    CHECKPOINT_COMPLETE_FILENAME,
    CHECKPOINT_SCHEMA_VERSION,
    LATEST_VALID_FILENAME,
)
from .hashing import atomic_write_json, sha256_bytes, sha256_file, sha256_json
from .manifest import manifest_sha256

REQUIRED_CHECKPOINT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "optimizer.pt",
    "scheduler.json",
    "rng_state.pt",
    "data_cursor.json",
    "counters.json",
    "manifest.json",
    CHECKPOINT_COMPLETE_FILENAME,
)


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as fh:
        fh.flush()
        os.fsync(fh.fileno())


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: dict[str, Any], *, device: str) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    if device == "cuda" and torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["torch_cuda"]])


def tensor_state_sha256(named_tensors: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic content digest over tensor names, shapes, dtypes, and raw bytes."""
    import hashlib

    h = hashlib.sha256()
    for key in sorted(named_tensors.keys()):
        t = named_tensors[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def optimizer_state_sha256(opt_state: dict[str, Any]) -> str:
    """Compute deterministic digest over optimizer state dict including all tensors."""
    import hashlib

    h = hashlib.sha256()

    def _walk(prefix: str, obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            h.update(f"{prefix}:T:{tuple(t.shape)}:{t.dtype}:".encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(obj, dict):
            for k in sorted(obj.keys(), key=lambda x: str(x)):
                _walk(f"{prefix}.{k}", obj[k])
        elif isinstance(obj, (list, tuple)):
            h.update(f"{prefix}:L:{len(obj)}:".encode("utf-8"))
            for i, v in enumerate(obj):
                _walk(f"{prefix}[{i}]", v)
        else:
            h.update(f"{prefix}:V:{obj!r}".encode("utf-8"))

    _walk("opt", opt_state)
    return h.hexdigest()


def save_checkpoint(
    checkpoints_dir: Path,
    *,
    step: int,
    model: torch.nn.Module,
    optimizer: Any,
    scheduler_state: dict[str, Any],
    data_cursor: dict[str, Any],
    counters: dict[str, Any],
    manifest: dict[str, Any],
    input_hashes: dict[str, Any],
    batch_history: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any], float]:
    """Atomically write an immutable checkpoint directory and advance latest_valid.json."""
    t0 = time.perf_counter()
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    m_sha = manifest_sha256(manifest)
    tmp_dir = checkpoints_dir / f".step_{step:06d}.tmp-{uuid.uuid4().hex[:12]}"
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        # 1. Model weights via safetensors (cloned contiguous CPU tensors).
        model_tensors = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        model_path = tmp_dir / "model.safetensors"
        safetensors_save_file(model_tensors, str(model_path))
        _fsync_file(model_path)
        model_sha = tensor_state_sha256(model_tensors)

        # 2. Optimizer state (exact tensors).
        opt_state = optimizer.state_dict()
        opt_path = tmp_dir / "optimizer.pt"
        torch.save(opt_state, opt_path)
        _fsync_file(opt_path)
        opt_sha = optimizer_state_sha256(opt_state)

        # 3. Scheduler state.
        sched_path = tmp_dir / "scheduler.json"
        atomic_write_json(sched_path, scheduler_state)
        sched_sha = sha256_json(scheduler_state)

        # 4. RNG state.
        rng_state = capture_rng_state()
        rng_path = tmp_dir / "rng_state.pt"
        torch.save(rng_state, rng_path)
        _fsync_file(rng_path)
        rng_sha = sha256_file(rng_path)

        # 5. Data cursor & counters & manifest copy & batch history.
        cursor_path = tmp_dir / "data_cursor.json"
        atomic_write_json(cursor_path, data_cursor)
        counters_path = tmp_dir / "counters.json"
        atomic_write_json(counters_path, counters)
        manifest_path = tmp_dir / "manifest.json"
        atomic_write_json(manifest_path, manifest)

        batch_log_path = tmp_dir / "batch_log.jsonl"
        batch_log_bytes = "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in batch_history
        ).encode("utf-8")
        batch_log_path.write_bytes(batch_log_bytes)
        _fsync_file(batch_log_path)

        file_hashes = {
            "model.safetensors": sha256_file(model_path),
            "optimizer.pt": sha256_file(opt_path),
            "scheduler.json": sha256_file(sched_path),
            "rng_state.pt": rng_sha,
            "data_cursor.json": sha256_file(cursor_path),
            "counters.json": sha256_file(counters_path),
            "manifest.json": sha256_file(manifest_path),
            "batch_log.jsonl": sha256_file(batch_log_path),
        }

        state_hashes = {
            "model_tensor_sha256": model_sha,
            "optimizer_state_sha256": opt_sha,
            "scheduler_state_sha256": sched_sha,
            "rng_file_sha256": rng_sha,
            "stream_sha256": data_cursor["stream_sha256"],
            "cursor_sha256": sha256_json(data_cursor),
        }

        short_digest = sha256_json(state_hashes)[:8]
        final_name = f"step_{step:06d}_{short_digest}"
        final_dir = checkpoints_dir / final_name

        complete_meta = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_id": final_name,
            "step": step,
            "manifest_sha256": m_sha,
            "input_hashes": input_hashes,
            "device": manifest["device"],
            "precision": manifest["precision"],
            "optimizer": manifest["optimizer"]["name"],
            "optimizer_metadata": optimizer.metadata(),
            "model_config_sha256": input_hashes["model_config_sha256"],
            "tokenizer_sha256": input_hashes["tokenizer_sha256"],
            "state_hashes": state_hashes,
            "file_hashes": file_hashes,
        }
        complete_path = tmp_dir / CHECKPOINT_COMPLETE_FILENAME
        atomic_write_json(complete_path, complete_meta)

        if final_dir.exists():
            # Immutable checkpoint invariant: identical deterministic state produces same dir name.
            existing = verify_checkpoint(final_dir, expected_manifest_sha256=m_sha, expected_device=manifest["device"], expected_optimizer=manifest["optimizer"]["name"], expected_precision=manifest["precision"], expected_input_hashes=input_hashes)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            elapsed = time.perf_counter() - t0
            _update_latest_pointer(checkpoints_dir, final_name, existing)
            return final_dir, existing, elapsed

        os.replace(tmp_dir, final_dir)
        _update_latest_pointer(checkpoints_dir, final_name, complete_meta)
        elapsed = time.perf_counter() - t0
        return final_dir, complete_meta, elapsed
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _update_latest_pointer(checkpoints_dir: Path, checkpoint_id: str, meta: dict[str, Any]) -> None:
    pointer = {
        "checkpoint_id": checkpoint_id,
        "step": meta["step"],
        "manifest_sha256": meta["manifest_sha256"],
        "state_hashes": meta["state_hashes"],
    }
    atomic_write_json(checkpoints_dir / LATEST_VALID_FILENAME, pointer)


def find_latest_valid_checkpoint(checkpoints_dir: Path) -> Path | None:
    ptr_path = checkpoints_dir / LATEST_VALID_FILENAME
    if not ptr_path.is_file():
        return None
    ptr = json.loads(ptr_path.read_text(encoding="utf-8"))
    ckpt_id = str(ptr.get("checkpoint_id", ""))
    if not ckpt_id or ckpt_id.startswith(".") or "/" in ckpt_id or "\\" in ckpt_id or ".." in ckpt_id:
        return None
    ckpt_dir = checkpoints_dir / ckpt_id
    return ckpt_dir if ckpt_dir.is_dir() else None


def verify_checkpoint(
    ckpt_dir: Path,
    *,
    expected_manifest_sha256: str | None = None,
    expected_device: str | None = None,
    expected_optimizer: str | None = None,
    expected_precision: str | None = None,
    expected_input_hashes: dict[str, Any] | None = None,
    allow_cross_backend: bool = False,
) -> dict[str, Any]:
    """Verify checkpoint completeness, file SHA-256 digests, and manifest/backend identity."""
    if not ckpt_dir.is_dir():
        raise ValueError(f"checkpoint directory missing: {ckpt_dir}")
    if ckpt_dir.name.startswith(".") or ".tmp-" in ckpt_dir.name:
        raise ValueError(f"refusing incomplete temporary checkpoint directory: {ckpt_dir.name}")

    for fname in REQUIRED_CHECKPOINT_FILES:
        if not (ckpt_dir / fname).is_file():
            raise ValueError(f"incomplete checkpoint {ckpt_dir.name}: missing {fname}")

    meta = json.loads((ckpt_dir / CHECKPOINT_COMPLETE_FILENAME).read_text(encoding="utf-8"))
    if meta.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"checkpoint schema mismatch: {meta.get('schema_version')!r}")

    file_hashes = meta.get("file_hashes") or {}
    if not file_hashes:
        raise ValueError(f"checkpoint {ckpt_dir.name} missing file_hashes")
    for fname, expected_sha in file_hashes.items():
        if not isinstance(fname, str) or "/" in fname or "\\" in fname or ".." in fname or not fname:
            raise ValueError(f"invalid checkpoint file_hashes entry: {fname!r}")
        fpath = ckpt_dir / fname
        if not fpath.is_file():
            raise ValueError(f"incomplete checkpoint {ckpt_dir.name}: missing hashed file {fname}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise ValueError(f"corrupt checkpoint {ckpt_dir.name}: {fname} sha256 {actual_sha} != {expected_sha}")

    if not allow_cross_backend:
        if expected_device is not None and meta.get("device") != expected_device:
            raise ValueError(
                f"cross-backend resume rejected: checkpoint device={meta.get('device')!r}, requested={expected_device!r}; "
                "use explicit `mlpt migrate-checkpoint --explicit-handoff`"
            )
        if expected_optimizer is not None and meta.get("optimizer") != expected_optimizer:
            raise ValueError(
                f"optimizer change on resume rejected: checkpoint optimizer={meta.get('optimizer')!r}, "
                f"requested={expected_optimizer!r}; no silent fallback/relabeling"
            )
        if expected_precision is not None and meta.get("precision") != expected_precision:
            raise ValueError(
                f"precision change on resume rejected: checkpoint precision={meta.get('precision')!r}, "
                f"requested={expected_precision!r}"
            )
        if expected_manifest_sha256 is not None and meta.get("manifest_sha256") != expected_manifest_sha256:
            raise ValueError(
                f"changed manifest on resume rejected (fork, not resume): "
                f"checkpoint={meta.get('manifest_sha256')}, requested={expected_manifest_sha256}"
            )
        if expected_input_hashes is not None:
            saved_inputs = meta.get("input_hashes") or {}
            for key in ("tokenizer_sha256", "shard_order_sha256", "model_config_sha256"):
                if saved_inputs.get(key) != expected_input_hashes.get(key):
                    raise ValueError(
                        f"changed input {key} on resume rejected (fork, not resume): "
                        f"checkpoint={saved_inputs.get(key)}, requested={expected_input_hashes.get(key)}"
                    )
    return meta


def load_checkpoint(
    ckpt_dir: Path,
    *,
    model: torch.nn.Module,
    optimizer: Any,
    expected_manifest_sha256: str,
    expected_device: str,
    expected_optimizer: str,
    expected_precision: str,
    expected_input_hashes: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], float]:
    """Verify and restore model, optimizer, scheduler, RNG, cursor, counters, and batch history."""
    t0 = time.perf_counter()
    meta = verify_checkpoint(
        ckpt_dir,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_device=expected_device,
        expected_optimizer=expected_optimizer,
        expected_precision=expected_precision,
        expected_input_hashes=expected_input_hashes,
    )

    device = torch.device(expected_device)
    model_tensors = safetensors_load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    actual_model_sha = tensor_state_sha256(model_tensors)
    if actual_model_sha != meta["state_hashes"]["model_tensor_sha256"]:
        raise ValueError("restored model tensor digest mismatch")
    model.load_state_dict({k: v.to(device) for k, v in model_tensors.items()}, strict=True)

    opt_state = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=False)
    actual_opt_sha = optimizer_state_sha256(opt_state)
    if actual_opt_sha != meta["state_hashes"]["optimizer_state_sha256"]:
        raise ValueError("restored optimizer state digest mismatch")
    optimizer.load_state_dict(opt_state)

    scheduler_state = json.loads((ckpt_dir / "scheduler.json").read_text(encoding="utf-8"))
    if sha256_json(scheduler_state) != meta["state_hashes"]["scheduler_state_sha256"]:
        raise ValueError("restored scheduler state digest mismatch")

    data_cursor = json.loads((ckpt_dir / "data_cursor.json").read_text(encoding="utf-8"))
    if sha256_json(data_cursor) != meta["state_hashes"]["cursor_sha256"]:
        raise ValueError("restored data_cursor digest mismatch")

    counters = json.loads((ckpt_dir / "counters.json").read_text(encoding="utf-8"))
    rng_state = torch.load(ckpt_dir / "rng_state.pt", map_location="cpu", weights_only=False)
    restore_rng_state(rng_state, device=expected_device)

    batch_history: list[dict[str, Any]] = []
    batch_log_path = ckpt_dir / "batch_log.jsonl"
    if batch_log_path.is_file():
        for line in batch_log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                batch_history.append(json.loads(line))

    elapsed = time.perf_counter() - t0
    return meta, scheduler_state, data_cursor, counters, batch_history, elapsed


def verify_cross_backend_migration(
    *,
    source_ckpt_dir: Path,
    target_manifest: dict[str, Any],
    allowed_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Explicit cross-backend migration handoff with forward/loss parity check (NOT a resume)."""
    from .constants import MIGRATION_SCHEMA_VERSION
    from .data import load_encoded_split
    from .manifest import validate_manifest
    from .model import ModelConfig, TinyCausalLM
    from .optimizers import OptimizerConfig, build_optimizer
    from .tokenizer import ByteTokenizer

    report = validate_manifest(target_manifest, allowed_root=allowed_root, raise_on_error=True)
    src_meta = verify_checkpoint(source_ckpt_dir, allow_cross_backend=True)
    src_manifest = json.loads((source_ckpt_dir / "manifest.json").read_text(encoding="utf-8"))

    if src_meta["input_hashes"]["model_config_sha256"] != report.input_hashes["model_config_sha256"]:
        raise ValueError("migration model config mismatch")
    if src_meta["input_hashes"]["tokenizer_sha256"] != report.input_hashes["tokenizer_sha256"]:
        raise ValueError("migration tokenizer mismatch")
    if src_meta["optimizer"] != target_manifest["optimizer"]["name"]:
        raise ValueError("migration optimizer mismatch: cross-optimizer change requires explicit fresh run, not migration")

    mcfg = ModelConfig.from_dict(target_manifest["model"])
    tok = ByteTokenizer.from_file(allowed_root / target_manifest["tokenizer"]["path"])
    val_examples = load_encoded_split(
        allowed_root, target_manifest["data"]["val_shards"], tok, int(target_manifest["packing"]["seq_len"])
    )
    sample = val_examples[0]
    inp = torch.tensor([sample.input_ids], dtype=torch.long)
    lbl = torch.tensor([sample.labels], dtype=torch.long)

    tensors = safetensors_load_file(str(source_ckpt_dir / "model.safetensors"), device="cpu")
    model_src = TinyCausalLM(mcfg).to("cpu")
    model_src.load_state_dict(tensors, strict=True)
    model_src.eval()
    with torch.no_grad():
        logits_src = model_src(inp)
        loss_src = float(torch.nn.functional.cross_entropy(logits_src.view(-1, mcfg.vocab_size), lbl.view(-1), ignore_index=-100).item())

    tgt_device_name = target_manifest["device"]
    if tgt_device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("target backend 'cuda' is unavailable in this Python environment")
    tgt_device = torch.device(tgt_device_name)
    model_tgt = TinyCausalLM(mcfg).to(tgt_device)
    model_tgt.load_state_dict({k: v.to(tgt_device) for k, v in tensors.items()}, strict=True)
    model_tgt.eval()
    with torch.no_grad():
        logits_tgt = model_tgt(inp.to(tgt_device)).float().cpu()
        loss_tgt = float(
            torch.nn.functional.cross_entropy(logits_tgt.view(-1, mcfg.vocab_size), lbl.view(-1), ignore_index=-100).item()
        )

    max_logit_diff = float((logits_src.float() - logits_tgt).abs().max().item())
    loss_diff = abs(loss_src - loss_tgt)
    tol = 1e-4 if tgt_device_name == "cuda" else 1e-6
    if loss_diff > tol:
        raise ValueError(f"migration parity check failed: loss_diff={loss_diff} > tol={tol}")

    opt_cfg = OptimizerConfig(
        name=target_manifest["optimizer"]["name"],
        lr=float(target_manifest["optimizer"]["lr"]),
        weight_decay=float(target_manifest["optimizer"]["weight_decay"]),
        beta1=float(target_manifest["optimizer"].get("beta1", 0.9)),
        beta2=float(target_manifest["optimizer"].get("beta2", 0.95)),
        eps=float(target_manifest["optimizer"].get("eps", 1e-8)),
        muon_momentum=float(target_manifest["optimizer"].get("muon_momentum", 0.95)),
    )
    opt_tgt = build_optimizer(model_tgt, opt_cfg)
    opt_state = torch.load(source_ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=False)
    opt_tgt.load_state_dict(opt_state)

    sched = json.loads((source_ckpt_dir / "scheduler.json").read_text(encoding="utf-8"))
    cursor = json.loads((source_ckpt_dir / "data_cursor.json").read_text(encoding="utf-8"))
    counters = json.loads((source_ckpt_dir / "counters.json").read_text(encoding="utf-8"))
    batch_history = [
        json.loads(line)
        for line in (source_ckpt_dir / "batch_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    new_ckpt_dir, new_meta, save_s = save_checkpoint(
        output_dir / "checkpoints",
        step=int(src_meta["step"]),
        model=model_tgt,
        optimizer=opt_tgt,
        scheduler_state=sched,
        data_cursor=cursor,
        counters=counters,
        manifest=target_manifest,
        input_hashes=report.input_hashes,
        batch_history=batch_history,
    )
    receipt = {
        "schema_version": MIGRATION_SCHEMA_VERSION,
        "kind": "explicit_cross_backend_handoff",
        "not_a_same_run_resume": True,
        "source_checkpoint_id": src_meta["checkpoint_id"],
        "source_device": src_manifest["device"],
        "source_precision": src_manifest["precision"],
        "target_checkpoint_id": new_meta["checkpoint_id"],
        "target_device": target_manifest["device"],
        "target_precision": target_manifest["precision"],
        "source_loss": loss_src,
        "target_loss": loss_tgt,
        "loss_abs_diff": loss_diff,
        "max_logit_abs_diff": max_logit_diff,
        "parity_tolerance": tol,
        "passed": True,
        "save_wall_s": save_s,
    }
    atomic_write_json(output_dir / "migration_receipt.json", receipt)
    return receipt
