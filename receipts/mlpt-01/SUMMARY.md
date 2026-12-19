# MLPT-01 Receipt Summary

## Overview

- **Base seed commit**: `02989bb38a8348df95787206440d10a649eebce7` (`research/mlpt-01-goose-pretrain-seed`)
- **Model**: `mlpt_llama_prenorm_v1` — **5,181,696** parameters (`vocab_size=260`, `d_model=256`, `n_layers=6`, `n_heads=8`, `d_ff=768`, `max_seq_len=128`, tied embeddings, RMSNorm, RoPE, SwiGLU)
- **Fixtures (MIT synthetic, disjoint by source family before packing)**:
  - Train: `fixtures/corpus/train_arithmetic.jsonl` (48 rows, `synthetic_arithmetic`), `fixtures/corpus/train_logic.jsonl` (48 rows, `synthetic_logic`) — `96` unique train examples
  - Val: `fixtures/corpus/val_calendar.jsonl` (24 rows, `synthetic_calendar`) — `24` unique val examples
  - Tokenizer: `fixtures/tokenizer/byte_tokenizer_v1.json` (`sha256: 85feaf369b66fdcfd650226f8333cf32cca0c425fd35d48ca9c75bbfa46c9c30`)
  - Shard order digest: `b3ababbd57271e43e55e751aa7a4fcfde55b1f00e1c8fdf3d67dc252238caff4`
  - Model config digest: `5170650245aa041221d54677e2bf859ea5533a7b7bb92375cdca0de64a701d39`
- **Environment**: Windows 11, AMD64 Family 26 Model 36 (20 logical CPUs, pinned `cpu_threads=4`), Python `3.12.10`, `torch 2.15.0+cpu`, `numpy 2.5.4`, `safetensors 0.8.0`, `psutil 7.2.2`, `pytest 9.1.1`, `goose 1.53.0`
- **Cloud spend**: `$0.00` (no cloud compute allocated)

## 1. Stop / Resume Parity Proof (CPU, 5,181,696 Parameters)

Source: [`cpu_parity_receipt.json`](cpu_parity_receipt.json)

| Run pair | Steps (split) | `stream_sha256` match | `batch_digests_sha256` match | Loss max abs diff | Grad norm max abs diff | Val NLL max abs diff | Model tensor max abs diff | Optimizer state max abs diff | `replayed_tokens` | `discarded_positions` | Passed |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `adamw` (`fp32`) | 12 (stop @ 6 + `.tmp-partial` injected) | yes | yes | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | 0 | 0 | **YES** |
| `prime_muon_v012` (`fp32`, pinned `prime-rl@0c846e03`) | 8 (stop @ 4) | yes | yes | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | 0 | 0 | **YES** |

- `adamw` uninterrupted `stream_sha256`: `967401095e71c1a1a76365926583cb832a63a4630b335549ff0dab81b0e253f4`
- `adamw` final checkpoint: `step_000012_0abe23de` (identical directory digest for uninterrupted and resumed runs; `.step_000007.tmp-partial` ignored)
- `prime_muon_v012` uninterrupted `stream_sha256`: `1f97b7800e9a61d7ee5af7fa5fa4ebc0245a8b72c52a48d8b4690e79b8914a43`
- `prime_muon_v012` final checkpoint: `step_000008_dc59e95b` (identical directory digest; no silent fallback to AdamW)

## 2. Separated Token, Eval, Memory, and Overhead Accounting

| Metric | `adamw` uninterrupted (12 steps) | `adamw` stop @ 6 + resume (12 steps) | `prime_muon_v012` uninterrupted (8 steps) | `prime_muon_v012` stop @ 4 + resume (8 steps) |
| --- | ---: | ---: | ---: | ---: |
| `corpus_unique_train_examples` / `val` | 96 / 24 | 96 / 24 | 96 / 24 | 96 / 24 |
| `total_positions` (B×T×accum×steps) | 4,608 | 4,608 | 3,072 | 3,072 |
| `non_pad_positions` | 3,555 | 3,555 | 2,413 | 2,413 |
| `supervised_tokens` (loss-bearing) | 1,259 | 1,259 | 855 | 855 |
| `prompt_unsupervised_tokens` | 2,296 | 2,296 | 1,558 | 1,558 |
| `padding_tokens` | 1,053 | 1,053 | 659 | 659 |
| `epoch_repeated_examples` | 0 | 0 | 0 | 0 |
| `replayed_tokens` (committed) | 0 | 0 | 0 | 0 |
| `eval_events` / `eval_prompts_total` | 4 / 96 | 4 / 96 | 3 / 72 | 3 / 72 |
| `eval_positions_total` / `eval_supervised_tokens_total` | 9,216 / 2,688 | 9,216 / 2,688 | 6,912 / 2,016 | 6,912 / 2,016 |
| `first_val_nll` → `last_val_nll` | 5.6838 → 4.2428 | 5.6838 → 4.2428 | 5.6838 → 5.0605 | 5.6838 → 5.0605 |
| `train_wall_s` (compute-only) | 13.761 s | 28.157 s | 27.369 s | 21.007 s |
| `eval_wall_s` | 7.767 s | 10.497 s | 11.027 s | 8.229 s |
| `checkpoint_save_s` (sum across attempts\*) | 2.002 s (3 saves) | 4.366 s (4 saves) | 2.784 s (2 saves) | 0.968 s (2 saves) |
| `checkpoint_restore_s` | 0.000 s | 0.630 s | 0.000 s | 0.312 s |
| `host_overhead_s` (in-loop cumulative) | 0.054 s | 0.039 s | 0.012 s | 0.011 s |
| `host_overhead_s` (per-attempt incl. init) | — | 5.465 s + 5.642 s | — | 6.035 s + 6.129 s |
| `total_wall_s` (cumulative in-loop) | 23.585 s | 43.253 s | 41.192 s | 30.011 s |
| Checkpoint size (bytes/save) | ~62.26 MB | 62.26 MB | ~41.79 MB | 41.79 MB |
| `peak_rss_mb` | 408.77 MiB | 409.37 MiB | 407.63 MiB | 406.43 MiB |
| `train_positions/s` (compute / end-to-end) | 334.85 / 195.38 | 163.65 / 106.54 | 112.24 / 74.58 | 146.24 / 102.36 |
| `supervised_tokens/s` (compute / end-to-end) | 91.49 / 53.38 | 44.71 / 29.11 | 31.24 / 20.76 | 40.70 / 28.49 |

\*Per-attempt `checkpoint_save_s` sums every save including the save written at the end of an attempt (a checkpoint snapshot cannot include the duration of writing itself). Notice why Aleph lesson #1 matters: on the uninterrupted AdamW run, `train_wall_s` is `13.76 s` while `eval + save + host` add `9.82 s` (**41.7%** non-compute overhead). On Prime Muon vs AdamW, single-buffer Muon checkpoints are **~33% smaller** (41.79 MB vs 62.26 MB).

## 3. Genuine Goose End-to-End Smoke

Source: [`goose_smoke_receipt.json`](goose_smoke_receipt.json)

- Command: `python goose/ci_smoke.py --out receipts/mlpt-01/goose_smoke_receipt.json`
- Genuine `goose.exe 1.53.0` (`--no-session --no-profile --provider openai`) talking to a loopback-only scripted OpenAI-compatible SSE server (`127.0.0.1:0`, zero cloud calls, isolated `XDG_CONFIG_HOME` / `XDG_DATA_HOME`).
- **Phase 1 (plan-only via `goose/recipe.yaml`)**: exposed **only** `compare_receipts`, `inspect_status`, `list_runs`, `propose_plan`, `show_budget`, `validate_run` (verified zero `approve`, `start_run`, `stop_run`, `resume_run`, `exec`, `shell`, or `upload` tools). Drafted `goose-smoke-01` (`manifest_sha256: 33e40165cbad516bcd6ce8fb400f13fc7ee2e562e9f1af7cd26d7dd6b61c3038`).
- **Out-of-band human approval**: `mlpt approve --plan goose-smoke-01 --approved-by ci-smoke-human`.
- **Phase 2 (`--allow-run-control`)**: Goose executed the approved 5,181,696-parameter CPU run (`seq_len=96`, 4 steps) and inspected final status (`step_000004_4b674ca3`, `total_positions=768`, `non_pad_positions=581`, `supervised_tokens=213`, `padding_tokens=187`, `eval_prompts_total=72`, `eval_supervised_tokens_total=2016`, `last_val_nll=4.6972`, `train_wall_s=4.095s`, `eval_wall_s=7.963s`, `checkpoint_save_s=1.933s`, `total_wall_s=14.043s`, `peak_rss_mb=389.08 MiB`).

## 4. RTX 5080 Pilot Status

Source: [`gpu_pilot_status.json`](gpu_pilot_status.json)

**Deferred (not run)** per `GOAL.md`: across three `vramorama ps` / `power` / `leases` checks (`05:59:37Z`, `06:11:20Z`, `06:17:37Z`), the RTX 5080 Laptop GPU was actively held by other sessions (`dg-gp-02-train` at 92% util / 9,216 MiB lease, then `dg-gp-02-eval` at 65–72% util / 4,096 MiB lease) with `sw_power_cap` active. No existing jobs were interrupted, precision was not downgraded, and no cloud compute was used.

## 5. Verification Commands

```powershell
python -m pytest -v --ignore=tests/test_goose_smoke.py   # 20 passed
goose recipe validate goose/recipe.yaml                   # valid
python goose/ci_smoke.py --out receipts/mlpt-01/goose_smoke_receipt.json  # passed
```

Note: `cpu_parity_receipt.json` and `goose_smoke_receipt.json` are scrubbed of local home/user paths and generated against seed commit `02989bb38a8348df95787206440d10a649eebce7` working tree prior to committing.
