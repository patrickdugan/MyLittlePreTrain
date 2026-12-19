"""Pinned constants, allowlists, and hard resource ceilings for MLPT-01."""

from __future__ import annotations

from typing import Any

VERSION = "0.1.0"
SCHEMA_VERSION = "mlpt.v1"
CHECKPOINT_SCHEMA_VERSION = "mlpt.ckpt.v1"
RECEIPT_SCHEMA_VERSION = "mlpt.receipt.v1"
APPROVAL_SCHEMA_VERSION = "mlpt.approval.v1"
MIGRATION_SCHEMA_VERSION = "mlpt.migration.v1"
MCP_PROTOCOL_VERSION = "2025-06-18"

ALLOWED_DEVICES: tuple[str, ...] = ("cpu", "cuda")
ALLOWED_OPTIMIZERS: tuple[str, ...] = ("adamw", "prime_muon_v012")
ALLOWED_PRECISIONS: dict[str, tuple[str, ...]] = {
    "cpu": ("fp32",),
    "cuda": ("fp32", "bf16-autocast-fp32-master"),
}
ALLOWED_PACKING_POLICIES: tuple[str, ...] = ("fixed_length_padded_no_cross_doc",)
ALLOWED_LICENSES: tuple[str, ...] = (
    "MIT",
    "CC0-1.0",
    "Apache-2.0",
    "CC-BY-4.0",
    "BSD-3-Clause",
    "Unlicense",
)
ALLOWED_SCHEDULERS: tuple[str, ...] = ("linear_warmup_cosine", "constant")

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "arch": "mlpt_llama_prenorm_v1",
    "vocab_size": 260,
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 8,
    "d_ff": 768,
    "max_seq_len": 128,
    "rope_theta": 10000.0,
    "norm_eps": 1e-6,
    "tie_embeddings": True,
}

FIXTURE_TINY_MODEL_CONFIG: dict[str, Any] = {
    "arch": "mlpt_llama_prenorm_v1",
    "vocab_size": 260,
    "d_model": 64,
    "n_layers": 2,
    "n_heads": 4,
    "d_ff": 128,
    "max_seq_len": 64,
    "rope_theta": 10000.0,
    "norm_eps": 1e-6,
    "tie_embeddings": True,
}

PRIME_RL_PIN: dict[str, str] = {
    "repo": "https://github.com/PrimeIntellect-ai/prime-rl",
    "commit": "0c846e03b025a65b3c9a62a439f547a48ecc938a",
    "file": "src/prime_rl/trainer/optim/muon.py",
    "license": "Apache-2.0",
    "variant": "prime_v012",
    "scope": "single-device quintic Newton-Schulz coefficients and unnormalized momentum accumulator; excludes distributed bucketing/QuACK",
}

POLICY_CEILINGS: dict[str, int] = {
    "max_params": 20_000_000,
    "max_steps": 500,
    "max_wall_seconds": 900,
    "max_rss_mb": 8_192,
    "max_vram_mb": 8_192,
    "max_micro_batch_size": 16,
    "max_grad_accum_steps": 16,
    "max_seq_len": 512,
    "max_replayed_tokens": 0,
    "max_cpu_threads": 16,
    "min_checkpoint_every_steps": 1,
}

SCRUBBED_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AZURE_OPENAI_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "WANDB_API_KEY",
    "PRIME_API_KEY",
    "COLAB_TOKEN",
)

STOP_SENTINEL_FILENAME = "STOP_REQUESTED.json"
LATEST_VALID_FILENAME = "latest_valid.json"
CHECKPOINT_COMPLETE_FILENAME = "CHECKPOINT_COMPLETE.json"
RECEIPT_FILENAME = "receipt.json"
RUN_META_FILENAME = "run_meta.json"
