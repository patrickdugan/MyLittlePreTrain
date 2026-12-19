"""Manifest schema, policy limit validation, split custody checks, and human approvals."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .constants import (
    ALLOWED_DEVICES,
    ALLOWED_LICENSES,
    ALLOWED_OPTIMIZERS,
    ALLOWED_PACKING_POLICIES,
    ALLOWED_PRECISIONS,
    ALLOWED_SCHEDULERS,
    APPROVAL_SCHEMA_VERSION,
    DEFAULT_MODEL_CONFIG,
    POLICY_CEILINGS,
    PRIME_RL_PIN,
    SCHEMA_VERSION,
)
from .hashing import (
    atomic_write_json,
    normalize_text_for_overlap,
    resolve_within_root,
    sha256_bytes,
    sha256_file,
    sha256_json,
    validate_safe_id,
)
from .model import ModelConfig, count_parameters_from_config
from .tokenizer import ByteTokenizer

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ValidationError(ValueError):
    """Raised when a manifest, approval, or corpus fails strict policy validation."""

    def __init__(self, issues: list[str] | str) -> None:
        if isinstance(issues, str):
            issues = [issues]
        self.issues = list(issues)
        super().__init__("; ".join(self.issues))


def build_default_manifest(
    *,
    run_id: str = "mlpt-01-cpu-default",
    device: str = "cpu",
    optimizer: str = "adamw",
    precision: str | None = None,
    seed: int = 20261219,
    max_steps: int = 12,
    micro_batch_size: int = 2,
    grad_accum_steps: int = 2,
    seq_len: int = 96,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 2,
    eval_every_steps: int = 4,
    checkpoint_every_steps: int = 4,
    max_wall_seconds: int = 300,
    max_rss_mb: int = 4096,
    max_vram_mb: int = 0,
    cpu_threads: int = 4,
    model_config: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Construct a complete, pinned run manifest referencing repo fixtures."""
    if precision is None:
        precision = "fp32" if device == "cpu" else "bf16-autocast-fp32-master"
    mcfg = dict(DEFAULT_MODEL_CONFIG if model_config is None else model_config)
    if seq_len > int(mcfg["max_seq_len"]):
        mcfg["max_seq_len"] = seq_len

    tok_path = "fixtures/tokenizer/byte_tokenizer_v1.json"
    train_paths = [
        ("fixtures/corpus/train_arithmetic.jsonl", "synthetic_arithmetic", "MIT"),
        ("fixtures/corpus/train_logic.jsonl", "synthetic_logic", "MIT"),
    ]
    val_paths = [
        ("fixtures/corpus/val_calendar.jsonl", "synthetic_calendar", "MIT"),
    ]

    tok_sha = ""
    train_shards: list[dict[str, Any]] = []
    val_shards: list[dict[str, Any]] = []
    if repo_root is not None:
        tok_sha = sha256_file(repo_root / tok_path)
        for p, fam, lic in train_paths:
            full = repo_root / p
            n = sum(1 for line in full.read_text(encoding="utf-8").splitlines() if line.strip())
            train_shards.append({"path": p, "source_family": fam, "license": lic, "records": n, "sha256": sha256_file(full)})
        for p, fam, lic in val_paths:
            full = repo_root / p
            n = sum(1 for line in full.read_text(encoding="utf-8").splitlines() if line.strip())
            val_shards.append({"path": p, "source_family": fam, "license": lic, "records": n, "sha256": sha256_file(full)})
    else:
        for p, fam, lic in train_paths:
            train_shards.append({"path": p, "source_family": fam, "license": lic, "records": 0, "sha256": ""})
        for p, fam, lic in val_paths:
            val_shards.append({"path": p, "source_family": fam, "license": lic, "records": 0, "sha256": ""})

    opt_block: dict[str, Any] = {
        "name": optimizer,
        "lr": lr,
        "weight_decay": weight_decay,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "muon_momentum": 0.95,
    }
    if optimizer == "prime_muon_v012":
        opt_block["backend_pin"] = dict(PRIME_RL_PIN)

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "seed": seed,
        "device": device,
        "cpu_threads": cpu_threads,
        "precision": precision,
        "deterministic": True,
        "model": mcfg,
        "optimizer": opt_block,
        "scheduler": {
            "name": "linear_warmup_cosine",
            "warmup_steps": warmup_steps,
            "total_steps": max_steps,
            "min_lr_ratio": 0.1,
        },
        "tokenizer": {
            "path": tok_path,
            "sha256": tok_sha,
            "vocab_size": 260,
        },
        "data": {
            "rights_basis": "original synthetic text generated deterministically by mlpt.fixtures",
            "redistributable": True,
            "split_policy": "disjoint_source_family_before_packing",
            "train_shards": train_shards,
            "val_shards": val_shards,
        },
        "packing": {
            "policy": "fixed_length_padded_no_cross_doc",
            "seq_len": seq_len,
            "micro_batch_size": micro_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "ignore_index": -100,
            "shuffle_policy": "deterministic_epoch_permutation_v1",
        },
        "budget": {
            "max_steps": max_steps,
            "max_wall_seconds": max_wall_seconds,
            "max_rss_mb": max_rss_mb,
            "max_vram_mb": max_vram_mb,
            "eval_every_steps": eval_every_steps,
            "checkpoint_every_steps": checkpoint_every_steps,
            "max_replayed_tokens": 0,
        },
        "tolerances": {
            "loss_abs_tol": 1e-6 if device == "cpu" else 1e-4,
            "grad_norm_abs_tol": 1e-6 if device == "cpu" else 1e-3,
            "val_nll_abs_tol": 1e-6 if device == "cpu" else 1e-4,
            "state_tensor_abs_tol": 0.0 if device == "cpu" else 1e-4,
            "require_exact_batch_stream": True,
            "require_exact_counters": True,
        },
    }


def manifest_sha256(manifest: dict[str, Any]) -> str:
    return sha256_json(manifest)


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no} is not a JSON object")
        records.append(obj)
    return records


def _check_shard_list(
    root: Path,
    shards: Any,
    split_name: str,
    issues: list[str],
) -> tuple[list[dict[str, Any]], set[str], set[Path], set[str], set[str]]:
    loaded: list[dict[str, Any]] = []
    families: set[str] = set()
    resolved_paths: set[Path] = set()
    text_hashes: set[str] = set()
    record_ids: set[str] = set()

    if not isinstance(shards, list) or not shards:
        issues.append(f"data.{split_name}_shards must be a non-empty list")
        return loaded, families, resolved_paths, text_hashes, record_ids

    for idx, entry in enumerate(shards):
        prefix = f"data.{split_name}_shards[{idx}]"
        if not isinstance(entry, dict):
            issues.append(f"{prefix} must be an object")
            continue
        lic = str(entry.get("license", ""))
        if lic not in ALLOWED_LICENSES:
            issues.append(f"{prefix}.license {lic!r} is missing or not in allowlist {ALLOWED_LICENSES}")
        fam = str(entry.get("source_family", "")).strip()
        if not fam:
            issues.append(f"{prefix}.source_family is required")
        else:
            families.add(fam)
        expected_sha = str(entry.get("sha256", ""))
        if not _HEX64_RE.fullmatch(expected_sha):
            issues.append(f"{prefix}.sha256 must be a 64-char lowercase hex SHA-256")
        raw_path = entry.get("path", "")
        try:
            path = resolve_within_root(root, raw_path, label=f"{prefix}.path")
        except ValueError as exc:
            issues.append(str(exc))
            continue
        if not path.is_file():
            issues.append(f"{prefix}.path does not exist: {raw_path!r}")
            continue
        resolved_paths.add(path)
        actual_sha = sha256_file(path)
        if _HEX64_RE.fullmatch(expected_sha) and actual_sha != expected_sha:
            issues.append(f"{prefix}.sha256 mismatch: expected {expected_sha}, got {actual_sha}")
        try:
            recs = _read_jsonl_records(path)
        except Exception as exc:
            issues.append(f"{prefix} unreadable JSONL: {exc}")
            continue
        if not recs:
            issues.append(f"{prefix} contains zero records")
            continue
        expected_count = entry.get("records")
        if expected_count is not None and int(expected_count) != len(recs):
            issues.append(f"{prefix}.records mismatch: manifest={expected_count}, actual={len(recs)}")
        for r_idx, rec in enumerate(recs):
            rid = str(rec.get("id", ""))
            if not rid:
                issues.append(f"{prefix}[{r_idx}] missing id")
            else:
                record_ids.add(rid)
            rlic = str(rec.get("license", ""))
            if rlic not in ALLOWED_LICENSES:
                issues.append(f"{prefix}[{r_idx}] license {rlic!r} not in allowlist")
                break
            rfam = str(rec.get("source_family", "")).strip()
            if rfam != fam:
                issues.append(f"{prefix}[{r_idx}] source_family {rfam!r} != shard source_family {fam!r}")
                break
            prompt = rec.get("prompt")
            completion = rec.get("completion")
            if not isinstance(prompt, str) or not isinstance(completion, str) or not completion:
                issues.append(f"{prefix}[{r_idx}] requires string prompt and non-empty string completion")
                break
            norm_text = normalize_text_for_overlap(prompt + completion)
            text_hashes.add(sha256_bytes(norm_text.encode("utf-8")))
            loaded.append(rec)
    return loaded, families, resolved_paths, text_hashes, record_ids


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    manifest_sha256: str
    issues: list[str]
    budget: dict[str, Any]
    input_hashes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "manifest_sha256": self.manifest_sha256,
            "issues": self.issues,
            "budget": self.budget,
            "input_hashes": self.input_hashes,
        }


def validate_manifest(
    manifest: dict[str, Any],
    *,
    allowed_root: Path,
    ceilings: dict[str, int] | None = None,
    raise_on_error: bool = False,
) -> ValidationReport:
    """Validate manifest schema, policy ceilings, input hashes, rights, and split custody."""
    limits = dict(POLICY_CEILINGS if ceilings is None else ceilings)
    issues: list[str] = []
    if not isinstance(manifest, dict):
        issues.append("manifest must be a JSON object")
        report = ValidationReport(False, "", issues, {}, {})
        if raise_on_error:
            raise ValidationError(issues)
        return report

    digest = manifest_sha256(manifest)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        issues.append(f"schema_version must be {SCHEMA_VERSION!r}, got {manifest.get('schema_version')!r}")

    try:
        validate_safe_id(manifest.get("run_id", ""), "run_id")
    except ValueError as exc:
        issues.append(str(exc))

    # Reject unknown top-level keys that could smuggle arbitrary commands or URLs.
    allowed_top = {
        "schema_version",
        "run_id",
        "seed",
        "device",
        "cpu_threads",
        "precision",
        "deterministic",
        "model",
        "optimizer",
        "scheduler",
        "tokenizer",
        "data",
        "packing",
        "budget",
        "tolerances",
        "notes",
    }
    extra_keys = sorted(set(manifest.keys()) - allowed_top)
    if extra_keys:
        issues.append(f"disallowed manifest top-level keys: {extra_keys}")

    seed = manifest.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 2**32 - 1:
        issues.append(f"seed must be an integer in [0, 2^32-1], got {seed!r}")

    device = str(manifest.get("device", ""))
    if device not in ALLOWED_DEVICES:
        issues.append(f"device {device!r} not in allowlist {ALLOWED_DEVICES}")

    cpu_threads = manifest.get("cpu_threads", 1)
    if not isinstance(cpu_threads, int) or cpu_threads < 1 or cpu_threads > limits["max_cpu_threads"]:
        issues.append(f"cpu_threads must be in [1, {limits['max_cpu_threads']}], got {cpu_threads!r}")

    precision = str(manifest.get("precision", ""))
    if device in ALLOWED_PRECISIONS and precision not in ALLOWED_PRECISIONS[device]:
        issues.append(f"precision {precision!r} not allowed for device {device!r}: {ALLOWED_PRECISIONS[device]}")

    if manifest.get("deterministic") is not True:
        issues.append("deterministic must be true in v0")

    # Model config & parameter ceiling.
    param_count = 0
    model_hash = ""
    try:
        mcfg = ModelConfig.from_dict(manifest["model"])
        param_count = count_parameters_from_config(mcfg)
        model_hash = sha256_json(mcfg.to_dict())
        if param_count > limits["max_params"]:
            issues.append(f"model parameter count {param_count} exceeds ceiling {limits['max_params']}")
    except Exception as exc:
        issues.append(f"invalid model config: {exc}")
        mcfg = None

    # Optimizer.
    opt = manifest.get("optimizer")
    opt_name = ""
    if not isinstance(opt, dict):
        issues.append("optimizer must be an object")
    else:
        opt_name = str(opt.get("name", ""))
        if opt_name not in ALLOWED_OPTIMIZERS:
            issues.append(f"optimizer.name {opt_name!r} not in allowlist {ALLOWED_OPTIMIZERS}")
        lr = opt.get("lr")
        if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not (0.0 < float(lr) <= 0.1):
            issues.append(f"optimizer.lr must be in (0, 0.1], got {lr!r}")
        wd = opt.get("weight_decay", 0.0)
        if not isinstance(wd, (int, float)) or isinstance(wd, bool) or not (0.0 <= float(wd) <= 1.0):
            issues.append(f"optimizer.weight_decay must be in [0, 1.0], got {wd!r}")
        if opt_name == "prime_muon_v012":
            pin = opt.get("backend_pin") or {}
            if pin.get("commit") != PRIME_RL_PIN["commit"]:
                issues.append(
                    f"prime_muon_v012 requires pinned backend_pin.commit={PRIME_RL_PIN['commit']!r}"
                )

    # Scheduler.
    sched = manifest.get("scheduler")
    if not isinstance(sched, dict):
        issues.append("scheduler must be an object")
    else:
        sname = str(sched.get("name", ""))
        if sname not in ALLOWED_SCHEDULERS:
            issues.append(f"scheduler.name {sname!r} not in allowlist {ALLOWED_SCHEDULERS}")
        ws = sched.get("warmup_steps", 0)
        ts = sched.get("total_steps", 0)
        if not isinstance(ws, int) or ws < 0 or not isinstance(ts, int) or ts < 1:
            issues.append("scheduler warmup_steps must be >= 0 and total_steps >= 1")
        elif ws > ts:
            issues.append(f"scheduler.warmup_steps ({ws}) cannot exceed total_steps ({ts})")

    # Budget ceilings.
    budget = manifest.get("budget")
    max_steps = 0
    max_wall_s = 0
    max_rss_mb = 0
    max_vram_mb = 0
    eval_every = 0
    ckpt_every = 0
    if not isinstance(budget, dict):
        issues.append("budget must be an object")
    else:
        max_steps = budget.get("max_steps", 0)
        max_wall_s = budget.get("max_wall_seconds", 0)
        max_rss_mb = budget.get("max_rss_mb", 0)
        max_vram_mb = budget.get("max_vram_mb", 0)
        eval_every = budget.get("eval_every_steps", 0)
        ckpt_every = budget.get("checkpoint_every_steps", 0)
        max_replayed = budget.get("max_replayed_tokens", 0)
        if not isinstance(max_steps, int) or max_steps < 1 or max_steps > limits["max_steps"]:
            issues.append(f"budget.max_steps must be in [1, {limits['max_steps']}], got {max_steps!r}")
        if not isinstance(max_wall_s, int) or max_wall_s < 1 or max_wall_s > limits["max_wall_seconds"]:
            issues.append(f"budget.max_wall_seconds must be in [1, {limits['max_wall_seconds']}], got {max_wall_s!r}")
        if not isinstance(max_rss_mb, int) or max_rss_mb < 128 or max_rss_mb > limits["max_rss_mb"]:
            issues.append(f"budget.max_rss_mb must be in [128, {limits['max_rss_mb']}], got {max_rss_mb!r}")
        if device == "cpu" and max_vram_mb != 0:
            issues.append("budget.max_vram_mb must be 0 on cpu")
        if device == "cuda" and (not isinstance(max_vram_mb, int) or max_vram_mb < 256 or max_vram_mb > limits["max_vram_mb"]):
            issues.append(f"budget.max_vram_mb must be in [256, {limits['max_vram_mb']}] on cuda, got {max_vram_mb!r}")
        if not isinstance(eval_every, int) or eval_every < 1:
            issues.append(f"budget.eval_every_steps must be >= 1, got {eval_every!r}")
        if not isinstance(ckpt_every, int) or ckpt_every < limits["min_checkpoint_every_steps"]:
            issues.append(f"budget.checkpoint_every_steps must be >= {limits['min_checkpoint_every_steps']}, got {ckpt_every!r}")
        if not isinstance(max_replayed, int) or max_replayed < 0 or max_replayed > limits["max_replayed_tokens"]:
            issues.append(f"budget.max_replayed_tokens must be in [0, {limits['max_replayed_tokens']}], got {max_replayed!r}")

    # Packing policy.
    packing = manifest.get("packing")
    seq_len = 0
    mbs = 0
    gas = 0
    if not isinstance(packing, dict):
        issues.append("packing must be an object")
    else:
        ppol = str(packing.get("policy", ""))
        if ppol not in ALLOWED_PACKING_POLICIES:
            issues.append(f"packing.policy {ppol!r} not in allowlist {ALLOWED_PACKING_POLICIES}")
        seq_len = packing.get("seq_len", 0)
        mbs = packing.get("micro_batch_size", 0)
        gas = packing.get("grad_accum_steps", 0)
        if not isinstance(seq_len, int) or seq_len < 4 or seq_len > limits["max_seq_len"]:
            issues.append(f"packing.seq_len must be in [4, {limits['max_seq_len']}], got {seq_len!r}")
        if mcfg is not None and isinstance(seq_len, int) and seq_len > mcfg.max_seq_len:
            issues.append(f"packing.seq_len ({seq_len}) exceeds model.max_seq_len ({mcfg.max_seq_len})")
        if not isinstance(mbs, int) or mbs < 1 or mbs > limits["max_micro_batch_size"]:
            issues.append(f"packing.micro_batch_size must be in [1, {limits['max_micro_batch_size']}], got {mbs!r}")
        if not isinstance(gas, int) or gas < 1 or gas > limits["max_grad_accum_steps"]:
            issues.append(f"packing.grad_accum_steps must be in [1, {limits['max_grad_accum_steps']}], got {gas!r}")
        if packing.get("ignore_index") != -100:
            issues.append("packing.ignore_index must be -100")

    # Tokenizer pin.
    tok_meta = manifest.get("tokenizer")
    tok_sha_actual = ""
    if not isinstance(tok_meta, dict):
        issues.append("tokenizer must be an object")
    else:
        expected_tok_sha = str(tok_meta.get("sha256", ""))
        if not _HEX64_RE.fullmatch(expected_tok_sha):
            issues.append("tokenizer.sha256 must be a 64-char lowercase hex SHA-256")
        try:
            tok_path = resolve_within_root(allowed_root, tok_meta.get("path", ""), label="tokenizer.path")
            if not tok_path.is_file():
                issues.append(f"tokenizer.path does not exist: {tok_meta.get('path')!r}")
            else:
                tok = ByteTokenizer.from_file(tok_path)
                tok_sha_actual = tok.spec_sha256
                if _HEX64_RE.fullmatch(expected_tok_sha) and tok_sha_actual != expected_tok_sha:
                    issues.append(f"tokenizer.sha256 mismatch: expected {expected_tok_sha}, got {tok_sha_actual}")
                if mcfg is not None and mcfg.vocab_size != tok.vocab_size:
                    issues.append(f"model.vocab_size ({mcfg.vocab_size}) != tokenizer vocab_size ({tok.vocab_size})")
        except Exception as exc:
            issues.append(f"invalid tokenizer: {exc}")

    # Data rights, hashes, and split custody / overlap checks.
    data = manifest.get("data")
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    train_fams: set[str] = set()
    val_fams: set[str] = set()
    shard_order_digest = ""
    if not isinstance(data, dict):
        issues.append("data must be an object")
    else:
        if data.get("redistributable") is not True:
            issues.append("data.redistributable must be true (unknown rights rejected by default)")
        if not str(data.get("rights_basis", "")).strip():
            issues.append("data.rights_basis must be non-empty")
        if data.get("split_policy") != "disjoint_source_family_before_packing":
            issues.append("data.split_policy must be 'disjoint_source_family_before_packing'")

        train_recs, train_fams, train_paths, train_text_hashes, train_ids = _check_shard_list(
            allowed_root, data.get("train_shards"), "train", issues
        )
        val_recs, val_fams, val_paths, val_text_hashes, val_ids = _check_shard_list(
            allowed_root, data.get("val_shards"), "val", issues
        )

        # Reject leaked train/eval roots, source families, IDs, or exact normalized text.
        path_overlap = train_paths & val_paths
        if path_overlap:
            issues.append(f"train/val path leakage detected: {[p.name for p in sorted(path_overlap)]}")
        fam_overlap = train_fams & val_fams
        if fam_overlap:
            issues.append(f"train/val source_family leakage detected: {sorted(fam_overlap)}")
        id_overlap = train_ids & val_ids
        if id_overlap:
            issues.append(f"train/val record id overlap detected: {len(id_overlap)} shared ids")
        text_overlap = train_text_hashes & val_text_hashes
        if text_overlap:
            issues.append(f"train/val text overlap detected: {len(text_overlap)} normalized text collisions")

        shard_order_digest = sha256_json(
            {
                "train": [{"path": s.get("path"), "sha256": s.get("sha256"), "source_family": s.get("source_family")} for s in (data.get("train_shards") or []) if isinstance(s, dict)],
                "val": [{"path": s.get("path"), "sha256": s.get("sha256"), "source_family": s.get("source_family")} for s in (data.get("val_shards") or []) if isinstance(s, dict)],
            }
        )

    eff_batch_samples = (mbs * gas) if (isinstance(mbs, int) and isinstance(gas, int)) else 0
    eff_batch_positions = eff_batch_samples * seq_len if isinstance(seq_len, int) else 0
    planned_total_positions = eff_batch_positions * max_steps if isinstance(max_steps, int) else 0

    budget_summary = {
        "model_parameters": param_count,
        "device": device,
        "optimizer": opt_name,
        "precision": precision,
        "corpus_unique_train_examples": len(train_recs),
        "corpus_unique_val_examples": len(val_recs),
        "train_source_families": sorted(train_fams),
        "val_source_families": sorted(val_fams),
        "seq_len": seq_len,
        "micro_batch_size": mbs,
        "grad_accum_steps": gas,
        "effective_batch_examples": eff_batch_samples,
        "effective_batch_positions": eff_batch_positions,
        "planned_optimizer_steps": max_steps,
        "planned_total_positions": planned_total_positions,
        "planned_eval_events": (max_steps // eval_every + 1) if eval_every > 0 else 0,
        "planned_checkpoints": (max_steps // ckpt_every + (1 if max_steps % ckpt_every != 0 else 0)) if ckpt_every > 0 else 0,
        "max_wall_seconds": max_wall_s,
        "max_rss_mb": max_rss_mb,
        "max_vram_mb": max_vram_mb,
        "max_replayed_tokens": budget.get("max_replayed_tokens", 0) if isinstance(budget, dict) else 0,
        "policy_ceilings": limits,
        "approx_fp32_param_and_adam_state_mb": round((param_count * 16) / (1024 * 1024), 2),
    }
    input_hashes = {
        "manifest_sha256": digest,
        "model_config_sha256": model_hash,
        "tokenizer_sha256": tok_sha_actual,
        "shard_order_sha256": shard_order_digest,
    }

    report = ValidationReport(
        valid=(len(issues) == 0),
        manifest_sha256=digest,
        issues=issues,
        budget=budget_summary,
        input_hashes=input_hashes,
    )
    if raise_on_error and not report.valid:
        raise ValidationError(issues)
    return report


def write_human_approval(
    approvals_dir: Path,
    manifest: dict[str, Any],
    *,
    approved_by: str,
    note: str = "",
) -> Path:
    """Create an out-of-band human approval receipt bound to the exact manifest SHA-256."""
    approver = approved_by.strip()
    if not approver:
        raise ValidationError("approved_by must be non-empty")
    digest = manifest_sha256(manifest)
    record = {
        "schema_version": APPROVAL_SCHEMA_VERSION,
        "manifest_sha256": digest,
        "run_id": manifest["run_id"],
        "approved_by": approver,
        "approved_via": "human_cli",
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": note,
        "device": manifest["device"],
        "optimizer": manifest["optimizer"]["name"],
        "max_steps": manifest["budget"]["max_steps"],
        "max_wall_seconds": manifest["budget"]["max_wall_seconds"],
    }
    path = approvals_dir / f"{digest}.json"
    atomic_write_json(path, record)
    return path


def verify_human_approval(approvals_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify an explicit human approval exists and matches the exact manifest SHA-256."""
    digest = manifest_sha256(manifest)
    path = approvals_dir / f"{digest}.json"
    if not path.is_file():
        raise ValidationError(
            f"missing human approval receipt for manifest_sha256={digest}; run `mlpt approve` outside Goose first"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != APPROVAL_SCHEMA_VERSION:
        raise ValidationError("approval receipt schema_version mismatch")
    if record.get("manifest_sha256") != digest:
        raise ValidationError("approval receipt manifest_sha256 tampered or mismatched")
    if record.get("approved_via") != "human_cli":
        raise ValidationError(f"approval must originate from 'human_cli', got {record.get('approved_via')!r}")
    if record.get("run_id") != manifest.get("run_id"):
        raise ValidationError("approval receipt run_id mismatch")
    if not str(record.get("approved_by", "")).strip():
        raise ValidationError("approval receipt missing approved_by")
    return record
