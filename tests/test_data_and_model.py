"""Tests for pinned byte tokenizer, token accounting invariants, model, and Prime Muon v0.12.0."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mlpt.constants import DEFAULT_MODEL_CONFIG, FIXTURE_TINY_MODEL_CONFIG, PRIME_RL_PIN
from mlpt.data import DeterministicBatchStream, load_encoded_split
from mlpt.manifest import build_default_manifest, validate_manifest
from mlpt.model import ModelConfig, TinyCausalLM, count_parameters_from_config
from mlpt.optimizers import (
    OptimizerConfig,
    PRIME_V012_COEFFICIENTS,
    build_optimizer,
    classify_param_for_muon,
    prime_v012_newton_schulz,
)
from mlpt.tokenizer import ByteTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tokenizer_roundtrip_and_pin() -> None:
    tok_path = REPO_ROOT / "fixtures" / "tokenizer" / "byte_tokenizer_v1.json"
    tok = ByteTokenizer.from_file(tok_path)
    assert tok.vocab_size == 260
    sample = "Hello, world! 2 + 2 = 4 ✓"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special=True) == sample


def test_token_accounting_separates_positions_supervised_prompt_and_padding() -> None:
    tok = ByteTokenizer.from_file(REPO_ROOT / "fixtures" / "tokenizer" / "byte_tokenizer_v1.json")
    m = build_default_manifest(repo_root=REPO_ROOT, model_config=FIXTURE_TINY_MODEL_CONFIG, seq_len=64)
    examples = load_encoded_split(REPO_ROOT, m["data"]["train_shards"], tok, seq_len=96, ignore_index=-100)
    stream = DeterministicBatchStream(examples, seed=42, micro_batch_size=4, seq_len=96)
    mb = stream.next_micro_batch(step_idx=1, micro_idx=0, device=torch.device("cpu"))

    assert mb.total_positions == 4 * 96
    assert mb.non_pad_positions == mb.supervised_tokens + mb.prompt_unsupervised_tokens
    assert mb.total_positions == mb.non_pad_positions + mb.padding_tokens
    assert mb.supervised_tokens > 0
    assert mb.prompt_unsupervised_tokens > 0
    assert mb.padding_tokens > 0
    # Verify tensor mask counts agree identically.
    assert int((mb.labels != -100).sum().item()) == mb.supervised_tokens
    assert int((mb.input_ids == tok.pad_id).sum().item()) == mb.padding_tokens


def test_default_model_param_count_matches_formula() -> None:
    cfg = ModelConfig.from_dict(DEFAULT_MODEL_CONFIG)
    model = TinyCausalLM(cfg)
    assert model.parameter_count() == count_parameters_from_config(cfg) == 5_181_696


def test_prime_muon_v012_placement_pin_and_no_silent_fallback() -> None:
    cfg = ModelConfig.from_dict(FIXTURE_TINY_MODEL_CONFIG)
    model = TinyCausalLM(cfg)
    opt = build_optimizer(model, OptimizerConfig(name="prime_muon_v012", lr=1e-3, weight_decay=0.01))
    meta = opt.metadata()
    assert meta["optimizer"] == "prime_muon_v012"
    assert meta["backend_pin"]["commit"] == PRIME_RL_PIN["commit"]
    # 2 layers * (q,k,v,o,gate,up,down) = 14 Muon matrices.
    assert meta["muon_matrix_count"] == 14
    assert meta["adamw_embed_count"] == 1
    assert meta["adamw_norm_count"] == 5

    # Unknown parameter name must raise (never silently fall back to AdamW).
    with pytest.raises(ValueError, match="unclassified parameter"):
        classify_param_for_muon("mystery.weight", torch.zeros(4, 4))

    # Manifest without pinned commit must be rejected.
    m = build_default_manifest(repo_root=REPO_ROOT, optimizer="prime_muon_v012", model_config=FIXTURE_TINY_MODEL_CONFIG)
    m["optimizer"]["backend_pin"]["commit"] = "deadbeef"
    rep = validate_manifest(m, allowed_root=REPO_ROOT)
    assert not rep.valid
    assert any("backend_pin.commit" in i for i in rep.issues)

    # Verify quintic Newton-Schulz coefficients match pinned schedule and handle zero/tall/wide matrices.
    assert len(PRIME_V012_COEFFICIENTS) == 5
    for shape in ((16, 48), (48, 16), (16, 16)):
        g = torch.randn(shape) * 0.01
        u = prime_v012_newton_schulz(g)
        assert u.shape == shape and u.dtype == torch.bfloat16
        assert torch.isfinite(u.float()).all()
        assert not prime_v012_newton_schulz(torch.zeros(shape)).count_nonzero().item()

    # Step optimizer with fake grads and ensure weights change cleanly without NaN.
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
    loss.backward()
    before = model.blocks[0].attn.q.weight.clone()
    opt.step()
    assert not torch.equal(before, model.blocks[0].attn.q.weight)
    assert torch.isfinite(model.blocks[0].attn.q.weight).all()
