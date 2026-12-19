# Architecture: MLPT-01

MyLittlePreTrain separates **model planning/interpretation** (Goose) from **launch authority, resource limits, checkpoint custody, and receipt verification** (the deterministic Python runner).

```
Goose CLI (goose run --no-profile --with-extension ...)
   │  stdio JSON-RPC 2.0 (MCP 2025-06-18)
   ▼
mlpt.mcp_server (MLPTService)
   ├── Plan/read tools (default): propose_plan, validate_run, show_budget,
   │                              list_runs, inspect_status, compare_receipts
   ├── Optional run-control (--allow-run-control): start_run, stop_run, resume_run
   │     (still gated by out-of-band human approval receipt!)
   └── NO approve, NO exec/shell, NO upload, NO arbitrary command or URL args
   ▼
mlpt.runner (LocalRunner)
   ├── Verifies approvals/<manifest_sha256>.json (written only by human `mlpt approve`)
   ├── Fixed allowlisted argv: [python, -u, -m, mlpt.worker, ...] (shell=False)
   ├── Secret-scrubbed env (strips cloud/API/HF/GitHub tokens)
   ├── Wraps device=cuda in `vramorama run --vram <MB>M --owner mlpt-<id> --max-commit 92`
   └── Preserves failed/killed attempts separately under runs/<id>/attempts/
   ▼
mlpt.worker → mlpt.trainer
   ├── TinyCausalLM (RMSNorm + RoPE + SwiGLU, tied embeddings; ~5.18M default, ~150K fixture)
   ├── Explicit optimizers: adamw (CPU reference) | prime_muon_v012 (pinned Prime-RL v0.12.0)
   ├── Atomic immutable checkpoints: .tmp-<uuid>/ → fsync → os.replace → latest_valid.json
   └── Separated accounting & timing buckets → scrubbed receipt.json
```

## Immutable Checkpoint Contents

Every `checkpoints/step_NNNNNN_<digest8>/` contains:
- `model.safetensors` (model weights + SHA-256)
- `optimizer.pt` (full AdamW or Prime Muon v0.12.0 state + SHA-256)
- `scheduler.json` (step, warmup, total steps, cosine params, last LR)
- `rng_state.pt` (Python, NumPy, Torch CPU, and Torch CUDA when available)
- `data_cursor.json` (epoch, offset, permutation SHA-256, running `stream_sha256`, seen unique IDs)
- `counters.json` (all token/position/padding/eval/timing counters + `eval_history`)
- `manifest.json` (exact run manifest pinned by canonical SHA-256)
- `batch_log.jsonl` (per-step batch digests, record IDs, epoch/offsets, loss, grad norm, LR)
- `CHECKPOINT_COMPLETE.json` (written last before atomic rename; hashes every file and state component)

## Accounting & Aleph Lessons

Every receipt separates:
- **Corpus vs training vs eval**: `corpus_unique_train_examples`, `corpus_unique_val_examples`, `total_positions`, `non_pad_positions`, `supervised_tokens` (loss-bearing, `labels != -100`), `prompt_unsupervised_tokens`, `padding_tokens`, `epoch_repeated_examples`, `replayed_tokens` (must be `0` on resume), `discarded_positions_failed_attempts`, `eval_prompts_total`, `eval_supervised_tokens_total`.
- **Overhead buckets**: `train_wall_s`, `eval_wall_s`, `checkpoint_save_s`, `checkpoint_restore_s`, `host_overhead_s`, `total_wall_s`. Both compute-only and end-to-end throughput are reported.
- **No silent fallbacks or forks**: changed corpus, shard order, tokenizer, seed, optimizer, precision, or device on resume is rejected. Cross-backend migration requires `mlpt migrate-checkpoint --explicit-handoff` with a forward/loss parity check.
