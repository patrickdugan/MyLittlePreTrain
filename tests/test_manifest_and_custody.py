"""Tests for manifest schema validation, policy ceilings, rights, split custody, and approvals."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mlpt.constants import FIXTURE_TINY_MODEL_CONFIG, POLICY_CEILINGS
from mlpt.hashing import sha256_file
from mlpt.manifest import (
    ValidationError,
    build_default_manifest,
    validate_manifest,
    verify_human_approval,
    write_human_approval,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_manifest_is_valid_and_in_5_to_15m_range() -> None:
    m = build_default_manifest(repo_root=REPO_ROOT)
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert rep.valid, rep.issues
    params = rep.budget["model_parameters"]
    assert 5_000_000 <= params <= 15_000_000
    assert rep.budget["train_source_families"] == ["synthetic_arithmetic", "synthetic_logic"]
    assert rep.budget["val_source_families"] == ["synthetic_calendar"]


def test_rejects_unknown_keys_and_arbitrary_commands() -> None:
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG)
    m["shell_cmd"] = "curl https://example.com"
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert not rep.valid
    assert any("disallowed manifest top-level keys" in issue for issue in rep.issues)


def test_rejects_invalid_limits_and_silent_optimizer_name() -> None:
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG)
    m["budget"]["max_steps"] = POLICY_CEILINGS["max_steps"] + 1
    m["budget"]["max_wall_seconds"] = 0
    m["budget"]["max_replayed_tokens"] = 5
    m["optimizer"]["name"] = "secret_muon_alias"
    m["cpu_threads"] = 999
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert not rep.valid
    joined = " | ".join(rep.issues)
    assert "max_steps" in joined
    assert "max_wall_seconds" in joined
    assert "max_replayed_tokens" in joined
    assert "optimizer.name" in joined
    assert "cpu_threads" in joined


def test_rejects_unknown_rights_and_tampered_shard_hash(tmp_path: Path) -> None:
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG)
    m["data"]["redistributable"] = False
    m["data"]["train_shards"][0]["license"] = "PROPRIETARY"
    m["data"]["train_shards"][0]["sha256"] = "0" * 64
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert not rep.valid
    joined = " | ".join(rep.issues)
    assert "redistributable" in joined
    assert "license" in joined
    assert "sha256 mismatch" in joined


def test_rejects_train_val_leakage_by_family_path_and_text(tmp_path: Path) -> None:
    tok_src = REPO_ROOT / "fixtures" / "tokenizer" / "byte_tokenizer_v1.json"
    tok_dir = tmp_path / "fixtures" / "tokenizer"
    tok_dir.mkdir(parents=True)
    tok_dst = tok_dir / "byte_tokenizer_v1.json"
    tok_dst.write_bytes(tok_src.read_bytes())

    corpus = tmp_path / "fixtures" / "corpus"
    corpus.mkdir(parents=True)
    train_row = {
        "id": "t1",
        "source_family": "shared_family",
        "split": "train",
        "license": "MIT",
        "prompt": "Compute 2 + 2.",
        "completion": " Answer: 4.",
    }
    val_row = {
        "id": "v1",
        "source_family": "shared_family",
        "split": "val",
        "license": "MIT",
        "prompt": "compute   2 + 2.",
        "completion": " answer: 4.",
    }
    tpath = corpus / "train.jsonl"
    vpath = corpus / "val.jsonl"
    tpath.write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    vpath.write_text(json.dumps(val_row) + "\n", encoding="utf-8")

    m = build_default_manifest(repo_root=None, model_config=FIXTURE_TINY_MODEL_CONFIG, seq_len=64)
    m["tokenizer"]["sha256"] = sha256_file(tok_dst)
    m["data"]["train_shards"] = [
        {"path": "fixtures/corpus/train.jsonl", "source_family": "shared_family", "license": "MIT", "records": 1, "sha256": sha256_file(tpath)}
    ]
    m["data"]["val_shards"] = [
        {"path": "fixtures/corpus/val.jsonl", "source_family": "shared_family", "license": "MIT", "records": 1, "sha256": sha256_file(vpath)}
    ]
    rep = validate_manifest(m, allowed_root=tmp_path)
    assert not rep.valid
    joined = " | ".join(rep.issues)
    assert "source_family leakage" in joined
    assert "text overlap" in joined

    # Also check direct path overlap.
    m2 = copy.deepcopy(m)
    m2["data"]["val_shards"] = copy.deepcopy(m2["data"]["train_shards"])
    rep2 = validate_manifest(m2, allowed_root=tmp_path)
    assert not rep2.valid
    assert any("path leakage" in issue for issue in rep2.issues)


def test_rejects_url_and_path_traversal_in_shard() -> None:
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG)
    m["data"]["train_shards"][0]["path"] = "https://evil.example/data.jsonl"
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert not rep.valid
    assert any("not a URL" in issue for issue in rep.issues)

    m2 = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG)
    m2["data"]["train_shards"][0]["path"] = "../outside.jsonl"
    rep2 = validate_manifest(m2, allowed_root=REPO_ROOT)
    assert not rep2.valid
    assert any("escapes allowed root" in issue for issue in rep2.issues)


def test_human_approval_binding_and_tamper_rejection(tmp_path: Path) -> None:
    approvals = tmp_path / "approvals"
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG, max_steps=4)
    with pytest.raises(ValidationError, match="missing human approval"):
        verify_human_approval(approvals, m)

    path = write_human_approval(approvals, m, approved_by="tester", note="unit test")
    rec = verify_human_approval(approvals, m)
    assert rec["approved_by"] == "tester"

    # Mutating manifest invalidates approval.
    m_changed = copy.deepcopy(m)
    m_changed["budget"]["max_steps"] = 5
    with pytest.raises(ValidationError, match="missing human approval"):
        verify_human_approval(approvals, m_changed)

    # Forging approved_via inside file fails.
    forged = json.loads(path.read_text(encoding="utf-8"))
    forged["approved_via"] = "goose_model"
    path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ValidationError, match="human_cli"):
        verify_human_approval(approvals, m)
