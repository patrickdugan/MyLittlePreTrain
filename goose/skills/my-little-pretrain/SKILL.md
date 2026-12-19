---
name: my-little-pretrain
description: Plan, validate, budget, inspect, and compare small-model pretraining runs through the deterministic MLPT runner without approval or shell authority.
---

# MyLittlePreTrain Skill (v0)

You interact with a deterministic local pretraining runner through typed MCP tools.

## Authority Rules

- You **may**: propose a candidate plan (`propose_plan`), validate a manifest (`validate_run`), inspect its budget and input hashes (`show_budget`), list runs (`list_runs`), inspect run status (`inspect_status`), and compare receipts (`compare_receipts`).
- You **may not**: approve a run, invoke shell commands, exceed policy ceilings, modify input files, upload data, or acquire network/cloud credentials.
- Launching (`start_run`) or resuming (`resume_run`) is only possible when the human explicitly enables `--allow-run-control` **and** runs `mlpt approve --plan <run_id> --approved-by <name>` out of band for the exact `manifest_sha256`.

## Plan-to-Receipt Loop

1. Call `propose_plan` with explicit `run_id`, `device`, `optimizer` (`adamw` reference or `prime_muon_v012`), `seed`, `max_steps`, `micro_batch_size`, `grad_accum_steps`, and `seq_len`.
2. Call `show_budget` on the returned `plan_id` to confirm parameter count, rights basis, disjoint source families, shard SHA-256 hashes, planned positions, eval cadence, and resource ceilings.
3. Report the `manifest_sha256` and the exact `human_approval_command` so the human approves outside this session.
4. Once approved and executed, call `inspect_status` to confirm the latest valid checkpoint and that failed attempts/partial temp dirs remain separate.
5. Call `compare_receipts` on the uninterrupted baseline and the stop/resume run.
6. In your summary, report separately:
   - `total_positions`, `non_pad_positions`, `supervised_tokens`, `prompt_unsupervised_tokens`, `padding_tokens`, `epoch_repeated_examples`, `replayed_tokens`, and `discarded_positions_failed_attempts`
   - `eval_prompts_total`, `eval_supervised_tokens_total`, and validation NLL
   - `train_wall_s`, `eval_wall_s`, `checkpoint_save_s`, `checkpoint_restore_s`, `host_overhead_s`, and `total_wall_s`
   - compute-only vs end-to-end throughput, never extrapolating campaign duration from kernel speed alone
