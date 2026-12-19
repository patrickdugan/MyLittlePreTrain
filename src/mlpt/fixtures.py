"""Deterministic generator for MIT-licensed synthetic pretraining fixtures.

Generates train and validation JSONL files separated strictly by source family:
- train_arithmetic.jsonl (source_family=synthetic_arithmetic, split=train)
- train_logic.jsonl      (source_family=synthetic_logic, split=train)
- val_calendar.jsonl     (source_family=synthetic_calendar, split=val)

Each record stores separate `prompt` and `completion` text so train positions,
unsupervised prompt tokens, supervised loss-bearing tokens, and padding tokens
are genuinely distinct and audited separately.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .hashing import atomic_write_json, sha256_bytes, sha256_file
from .tokenizer import default_tokenizer_spec


def _build_arithmetic_rows(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        a = rng.randint(2, 49)
        b = rng.randint(2, 39)
        op = ("add", "sub", "mul")[idx % 3]
        if op == "add":
            ans = a + b
            prompt = f"Task arithmetic {idx:03d}: compute {a} plus {b}."
            completion = f" Answer: {a} + {b} = {ans}."
        elif op == "sub":
            hi, lo = max(a, b), min(a, b)
            ans = hi - lo
            prompt = f"Task arithmetic {idx:03d}: compute {hi} minus {lo}."
            completion = f" Answer: {hi} - {lo} = {ans}."
        else:
            sa = (a % 12) + 2
            sb = (b % 9) + 2
            ans = sa * sb
            prompt = f"Task arithmetic {idx:03d}: compute {sa} times {sb}."
            completion = f" Answer: {sa} * {sb} = {ans}."
        text = prompt + completion
        rows.append(
            {
                "id": f"arith-{idx:04d}",
                "source_family": "synthetic_arithmetic",
                "split": "train",
                "license": "MIT",
                "origin": "repo-generated synthetic fixture",
                "prompt": prompt,
                "completion": completion,
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return rows


def _build_logic_rows(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
    states = ("open", "shut", "warm", "cool", "high", "low")
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        token = items[rng.randrange(len(items))]
        s0 = states[rng.randrange(len(states))]
        s1 = states[(states.index(s0) + 1 + (idx % 2)) % len(states)]
        if idx % 2 == 0:
            prompt = f"Ledger {idx:03d}: relay {token} starts {s0} then toggles to {s1}."
            completion = f" Final relay {token} state is {s1}."
        else:
            other = items[(items.index(token) + 1) % len(items)]
            prompt = f"Ledger {idx:03d}: gate {token} is {s0}; mirror {other} copies {token}."
            completion = f" Mirror {other} matches {s0}."
        text = prompt + completion
        rows.append(
            {
                "id": f"logic-{idx:04d}",
                "source_family": "synthetic_logic",
                "split": "train",
                "license": "MIT",
                "origin": "repo-generated synthetic fixture",
                "prompt": prompt,
                "completion": completion,
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return rows


def _build_calendar_rows(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    months = ("January", "March", "May", "July", "September", "November")
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        d0_i = rng.randrange(len(days))
        offset = rng.randint(1, 13)
        d1_i = (d0_i + offset) % len(days)
        month = months[rng.randrange(len(months))]
        prompt = f"Schedule check {idx:03d} ({month}): starting {days[d0_i]}, advance {offset} days."
        completion = f" Target weekday is {days[d1_i]}."
        text = prompt + completion
        rows.append(
            {
                "id": f"cal-{idx:04d}",
                "source_family": "synthetic_calendar",
                "split": "val",
                "license": "MIT",
                "origin": "repo-generated synthetic fixture",
                "prompt": prompt,
                "completion": completion,
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows]
    path.write_text("".join(lines), encoding="utf-8")


def generate_fixtures(repo_root: Path, *, train_per_family: int = 48, val_count: int = 24) -> dict[str, Any]:
    """Write deterministic tokenizer, synthetic corpus shards, and custody manifest."""
    tok_dir = repo_root / "fixtures" / "tokenizer"
    tok_path = tok_dir / "byte_tokenizer_v1.json"
    atomic_write_json(tok_path, default_tokenizer_spec())

    corpus_dir = repo_root / "fixtures" / "corpus"
    arith_path = corpus_dir / "train_arithmetic.jsonl"
    logic_path = corpus_dir / "train_logic.jsonl"
    cal_path = corpus_dir / "val_calendar.jsonl"

    arith_rows = _build_arithmetic_rows(train_per_family, seed=20261219)
    logic_rows = _build_logic_rows(train_per_family, seed=20261220)
    cal_rows = _build_calendar_rows(val_count, seed=20261221)

    _write_jsonl(arith_path, arith_rows)
    _write_jsonl(logic_path, logic_rows)
    _write_jsonl(cal_path, cal_rows)

    manifest = {
        "schema": "mlpt.corpus_manifest.v1",
        "license": "MIT",
        "rights_basis": "original synthetic text generated deterministically by mlpt.fixtures",
        "redistributable": True,
        "tokenizer_path": "fixtures/tokenizer/byte_tokenizer_v1.json",
        "tokenizer_sha256": sha256_file(tok_path),
        "split_policy": "disjoint_source_family_before_packing",
        "train_shards": [
            {
                "path": "fixtures/corpus/train_arithmetic.jsonl",
                "source_family": "synthetic_arithmetic",
                "records": len(arith_rows),
                "sha256": sha256_file(arith_path),
                "license": "MIT",
            },
            {
                "path": "fixtures/corpus/train_logic.jsonl",
                "source_family": "synthetic_logic",
                "records": len(logic_rows),
                "sha256": sha256_file(logic_path),
                "license": "MIT",
            },
        ],
        "val_shards": [
            {
                "path": "fixtures/corpus/val_calendar.jsonl",
                "source_family": "synthetic_calendar",
                "records": len(cal_rows),
                "sha256": sha256_file(cal_path),
                "license": "MIT",
            },
        ],
    }
    manifest_path = corpus_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest
