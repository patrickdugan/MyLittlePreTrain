"""Minimal deterministic pre-norm causal Transformer LM (RMSNorm + RoPE + SwiGLU)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "mlpt_llama_prenorm_v1"
    vocab_size: int = 260
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 768
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def validate(self) -> None:
        if self.arch != "mlpt_llama_prenorm_v1":
            raise ValueError(f"unsupported model arch: {self.arch!r}")
        if self.vocab_size < 16 or self.vocab_size > 100_000:
            raise ValueError(f"invalid vocab_size: {self.vocab_size}")
        if self.d_model < 8 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be >= 8 and divisible by n_heads ({self.n_heads})")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.n_layers < 1 or self.n_layers > 48:
            raise ValueError(f"invalid n_layers: {self.n_layers}")
        if self.d_ff < 8:
            raise ValueError(f"invalid d_ff: {self.d_ff}")
        if self.max_seq_len < 4 or self.max_seq_len > 2048:
            raise ValueError(f"invalid max_seq_len: {self.max_seq_len}")
        if not self.tie_embeddings:
            raise ValueError("mlpt_llama_prenorm_v1 v0 pins tie_embeddings=True")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        cfg = cls(
            arch=str(data.get("arch", "mlpt_llama_prenorm_v1")),
            vocab_size=int(data["vocab_size"]),
            d_model=int(data["d_model"]),
            n_layers=int(data["n_layers"]),
            n_heads=int(data["n_heads"]),
            d_ff=int(data["d_ff"]),
            max_seq_len=int(data["max_seq_len"]),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            norm_eps=float(data.get("norm_eps", 1e-6)),
            tie_embeddings=bool(data.get("tie_embeddings", True)),
        )
        cfg.validate()
        return cfg


def count_parameters_from_config(cfg: ModelConfig) -> int:
    cfg.validate()
    embed = cfg.vocab_size * cfg.d_model
    per_layer = (4 * cfg.d_model * cfg.d_model) + (3 * cfg.d_model * cfg.d_ff) + (2 * cfg.d_model)
    final_norm = cfg.d_model
    return embed + cfg.n_layers * per_layer + final_norm


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).type_as(x) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (1, 1, T, D//2)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Explicit deterministic causal attention (avoids backend-dependent Flash/SDPA drift).
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
        att = att.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(att.float(), dim=-1).type_as(x)
        out = torch.matmul(probs, v)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.o(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.mlp(self.n2(x))
        return x


class TinyCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, cfg.max_seq_len, -1), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, cfg.max_seq_len, -1), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        for name, param in self.named_parameters():
            if name.endswith(".weight") and name.startswith("blocks.") and param.ndim == 2:
                std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers) if name.endswith((".o.weight", ".down.weight")) else 0.02
                nn.init.normal_(param, mean=0.0, std=std)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds model max_seq_len {self.cfg.max_seq_len}")
        x = self.embed(input_ids)
        cos = self.rope_cos[:, :, :t, :].type_as(x)
        sin = self.rope_sin[:, :, :t, :].type_as(x)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        return F.linear(x, self.embed.weight)
