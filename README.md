# MyLittlePreTrain

A Goose app for planning, validating, starting, stopping, resuming, and comparing **small-model pretraining runs**. Goose helps inspect the plan and interpret results; a deterministic runner owns resource limits, out-of-band human launch approval, immutable checkpoints, exact resume, and scrubbed receipts.

Read [what Aleph taught us](docs/PRETRAINING_NOTES.md), [MLPT-01 goal](GOAL.md), and [architecture](docs/ARCHITECTURE.md).

## Quickstart (Local CPU, Zero Cloud Spend)

```powershell
# 1. Install pinned CPU dependencies (or use requirements-cuda.txt for cu128)
python -m pip install -r requirements-cpu.txt
python -m pip install --no-build-isolation --no-deps -e .

# 2. Run offline tests (no network calls)
python -m pytest -v

# 3. Draft, validate, inspect budget, approve out-of-band, run, stop/resume, compare
python -m mlpt init-manifest --out runs/plans/demo.json --run-id demo-cpu --device cpu --optimizer adamw --max-steps 12
python -m mlpt validate --manifest runs/plans/demo.json
python -m mlpt budget --manifest runs/plans/demo.json
python -m mlpt approve --manifest runs/plans/demo.json --approved-by human
python -m mlpt start --manifest runs/plans/demo.json --stop-after-step 6
python -m mlpt resume --run-id demo-cpu
python -m mlpt status --run-id demo-cpu
```

## Goose Integration

- **MCP stdio server**: `python -u -m mlpt.mcp_server --root .` (JSON-RPC 2.0, MCP `2025-06-18`). Plan-only by default (`propose_plan`, `validate_run`, `show_budget`, `list_runs`, `inspect_status`, `compare_receipts`); no `approve`, `shell`/`exec`, or `upload` tools exist.
- **Recipe & skill**: [`goose/recipe.yaml`](goose/recipe.yaml) and [`goose/skills/my-little-pretrain/SKILL.md`](goose/skills/my-little-pretrain/SKILL.md).
- **End-to-end Goose smoke**: `python goose/ci_smoke.py --out receipts/mlpt-01/goose_smoke_receipt.json` (drives genuine `goose run --no-session --no-profile` against a loopback-only scripted OpenAI-compatible server; zero cloud calls).

## Receipts

Committed reproducible MLPT-01 receipts live under [`receipts/mlpt-01/`](receipts/mlpt-01/SUMMARY.md). Weights, checkpoints, generated `runs/`, and approval files are excluded by `.gitignore`.

## License & Attribution

MIT License ([LICENSE](LICENSE)). The optional `prime_muon_v012` optimizer backend reproduces single-device quintic Newton-Schulz coefficients and momentum conventions from Prime-RL v0.12.0 (Apache-2.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
