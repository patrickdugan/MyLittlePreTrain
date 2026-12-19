# MLPT-01: one auditable small-model pretraining run from Goose

Implement v0 in this repo. Read README.md and docs/PRETRAINING_NOTES.md first. Preserve the existing license. Reuse a small existing trainer when practical. Build a local orchestrator, not a new training framework or cloud service.

## 1. Deterministic runner and Goose integration

Expose typed operations: validate/configure a run, show its budget and expected inputs, start it with an explicit human-approved manifest, inspect status, stop safely, resume the exact run, and compare receipts. A Rust GDK thin wrapper or existing Goose extension is acceptable; prove the genuine Goose path with an end-to-end smoke. Demonstrate one plan-to-receipt session. The model may propose a plan but cannot approve a run, choose arbitrary commands, exceed a limit, upload data, or acquire access. Use an allowlisted, local subprocess runner and machine-validated manifest. Keep UI secondary.

## 2. Small CPU proof, then an optional leased GPU proof

Provide a tiny causal LM (default roughly 5–15M parameters; use a smaller fixture for tests) and deterministic synthetic or expressly licensed, redistributable training text. Separate train/validation by source family. Pin data, tokenizer, seed, model, optimizer, precision, batch/packing policy, and effective optimizer budget. Include AdamW as the simple CPU reference. Provide Prime Muon as an explicit optional backend only through a pinned existing implementation; do not silently switch between them or relabel another optimizer. No novel architecture, private corpus, LoRA, or dyadic synthesis in v0.

Run CPU smoke and focused tests first. If and only if the RTX 5080 is idle enough and an approved VRAMorama lease is available, run one 10–15 minute single-GPU pilot under the repo's existing resource conventions. Do not interrupt other jobs, change precision to hide OOM, or allocate cloud compute. Graceful stop must checkpoint; hard resource stop must preserve the last valid checkpoint. TPU is a later qualification lane, not an untested compatibility claim.

## 3. Prove that resuming really works

Compare an uninterrupted CPU run with stop-and-resume from a saved step using the same seed. Save and check model, optimizer, scheduler, RNG, data/shuffle cursor, token counters, and hashes. Assert no repeated or skipped batches; check state and metrics within a declared tolerance. Preserve failed attempts separately. Reject incomplete checkpoints, changed inputs, leaked train/eval roots, and invalid limits. A cross-backend migration is a separate, explicit handoff with parity tests.

## 4. Measure and hand off

Report train positions/s and loss-bearing tokens/s, validation NLL and retained counts, peak RSS and memory, save/restore time, and total wall time. Include exact commands, git and file hashes, backend and optimizer versions, budget decisions, and a machine-readable receipt. No promotion from a throughput microbenchmark, and no extrapolated time presented as measured. Pin all external dependencies and avoid network calls in tests.

Commit implementation, license-compatible tiny fixtures, tests, and a reproducible receipt. Keep weights and generated runs out of Git. Push a reviewable draft PR and verify remote SHA and checks. Stop after the reproducible v0; no paid compute, large corpus, deployment, or automatic continuation.
