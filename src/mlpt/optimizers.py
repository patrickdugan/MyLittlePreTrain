"""Explicit optimizer backends: AdamW reference and pinned Prime Muon v0.12.0.

Prime Muon v0.12.0 reproduces the single-device quintic Newton-Schulz coefficients
and unnormalized Nesterov momentum convention from:
  PrimeIntellect-ai/prime-rl @ 0c846e03b025a65b3c9a62a439f547a48ecc938a
  src/prime_rl/trainer/optim/muon.py (Apache-2.0)

Distributed bucketing and QuACK kernels are out of scope. This module never
silently falls back between AdamW and Prime Muon.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .constants import PRIME_RL_PIN

# Quintic Newton-Schulz schedule from Prime-RL v0.12.0 src/prime_rl/trainer/optim/muon.py.
PRIME_V012_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)

_MUON_HIDDEN_RE = re.compile(r"^blocks\.\d+\.(attn\.(q|k|v|o)|mlp\.(gate|up|down))\.weight$")
_NORM_RE = re.compile(r"^(norm|blocks\.\d+\.n[12])\.weight$")


def classify_param_for_muon(name: str, param: torch.Tensor) -> bool:
    """Strictly classify parameters for Prime Muon vs auxiliary AdamW (no silent fallback)."""
    if _MUON_HIDDEN_RE.fullmatch(name):
        if param.ndim != 2:
            raise ValueError(f"expected 2D hidden matrix for Muon parameter {name}, got ndim={param.ndim}")
        return True
    if name == "embed.weight" and param.ndim == 2:
        return False
    if _NORM_RE.fullmatch(name) and param.ndim == 1:
        return False
    raise ValueError(f"unclassified parameter for prime_muon_v012: {name} (shape={tuple(param.shape)})")


def prime_v012_newton_schulz(x: torch.Tensor) -> torch.Tensor:
    """Apply Prime-RL v0.12.0 BF16 quintic Newton-Schulz direction kernel (smaller Gram)."""
    z = x.to(torch.bfloat16)
    z = z / (z.reshape(-1).norm() + 1e-8)
    tall = z.shape[0] > z.shape[1]
    for a, b, c in PRIME_V012_COEFFICIENTS:
        gram = z.T @ z if tall else z @ z.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        z = torch.addmm(z, z, poly, beta=a) if tall else torch.addmm(z, poly, z, beta=a)
    return z


@dataclass(frozen=True)
class OptimizerConfig:
    name: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    muon_momentum: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        base = {
            "name": self.name,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "muon_momentum": self.muon_momentum,
        }
        if self.name == "prime_muon_v012":
            base["backend_pin"] = dict(PRIME_RL_PIN)
        else:
            base["backend_pin"] = {"implementation": "torch.optim.AdamW", "torch_version": torch.__version__}
        return base


class PrimeMuonV012Optimizer:
    """Single-device Prime-RL v0.12.0 Muon for 2D hidden blocks + AdamW for embed/norms."""

    def __init__(self, model: nn.Module, cfg: OptimizerConfig) -> None:
        if cfg.name != "prime_muon_v012":
            raise ValueError(f"expected optimizer name 'prime_muon_v012', got {cfg.name!r}")
        self.cfg = cfg
        self.lr = float(cfg.lr)
        self.step_count = 0
        self.muon_params: list[tuple[str, nn.Parameter]] = []
        self.adam_decay_params: list[tuple[str, nn.Parameter]] = []
        self.adam_nodecay_params: list[tuple[str, nn.Parameter]] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if classify_param_for_muon(name, param):
                self.muon_params.append((name, param))
            elif param.ndim >= 2:
                self.adam_decay_params.append((name, param))
            else:
                self.adam_nodecay_params.append((name, param))

        self.muon_momentum_buffers: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32) for name, p in self.muon_params
        }
        self.adam_m: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in (self.adam_decay_params + self.adam_nodecay_params)
        }
        self.adam_v: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p, dtype=torch.float32)
            for name, p in (self.adam_decay_params + self.adam_nodecay_params)
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.muon_params + self.adam_decay_params + self.adam_nodecay_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        lr = self.lr
        wd = self.cfg.weight_decay
        mu = self.cfg.muon_momentum
        b1, b2, eps = self.cfg.beta1, self.cfg.beta2, self.cfg.eps
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)

        for name, p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            m = self.muon_momentum_buffers[name]
            # Prime-RL v0.12.0 unnormalized accumulator: M = mu*M + G; nesterov = mu*M + G.
            m.mul_(mu).add_(g)
            nesterov = m * mu + g
            direction = prime_v012_newton_schulz(nesterov).float()
            p.mul_(1.0 - lr * wd)
            p.add_(direction.type_as(p), alpha=-lr * 0.2 * math.sqrt(max(p.shape)))

        for is_decay, group in ((True, self.adam_decay_params), (False, self.adam_nodecay_params)):
            for name, p in group:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                m = self.adam_m[name]
                v = self.adam_v[name]
                m.lerp_(g, 1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                if is_decay:
                    p.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / math.sqrt(bc2)) + eps
                p.add_((m / denom).type_as(p), alpha=-lr / bc1)

    def metadata(self) -> dict[str, Any]:
        return {
            "optimizer": "prime_muon_v012",
            "muon_matrix_count": len(self.muon_params),
            "adamw_embed_count": len(self.adam_decay_params),
            "adamw_norm_count": len(self.adam_nodecay_params),
            "backend_pin": dict(PRIME_RL_PIN),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer_name": "prime_muon_v012",
            "backend_pin": dict(PRIME_RL_PIN),
            "lr": self.lr,
            "step_count": self.step_count,
            "muon_momentum_buffers": {k: v.clone() for k, v in sorted(self.muon_momentum_buffers.items())},
            "adam_m": {k: v.clone() for k, v in sorted(self.adam_m.items())},
            "adam_v": {k: v.clone() for k, v in sorted(self.adam_v.items())},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("optimizer_name") != "prime_muon_v012":
            raise ValueError(f"optimizer mismatch: checkpoint is {state.get('optimizer_name')!r}, expected 'prime_muon_v012'")
        if state.get("backend_pin", {}).get("commit") != PRIME_RL_PIN["commit"]:
            raise ValueError("prime_muon_v012 backend commit pin mismatch")
        self.lr = float(state["lr"])
        self.step_count = int(state["step_count"])
        if set(state["muon_momentum_buffers"].keys()) != set(self.muon_momentum_buffers.keys()):
            raise ValueError("prime_muon_v012 muon buffer keys mismatch")
        if set(state["adam_m"].keys()) != set(self.adam_m.keys()):
            raise ValueError("prime_muon_v012 adam_m keys mismatch")
        if set(state["adam_v"].keys()) != set(self.adam_v.keys()):
            raise ValueError("prime_muon_v012 adam_v keys mismatch")
        for k, v in state["muon_momentum_buffers"].items():
            self.muon_momentum_buffers[k].copy_(v.to(self.muon_momentum_buffers[k].device, dtype=torch.float32))
        for k, v in state["adam_m"].items():
            self.adam_m[k].copy_(v.to(self.adam_m[k].device, dtype=torch.float32))
        for k, v in state["adam_v"].items():
            self.adam_v[k].copy_(v.to(self.adam_v[k].device, dtype=torch.float32))


class AdamWReferenceOptimizer:
    """Explicit AdamW reference wrapper with named-parameter deterministic state serialization."""

    def __init__(self, model: nn.Module, cfg: OptimizerConfig) -> None:
        if cfg.name != "adamw":
            raise ValueError(f"expected optimizer name 'adamw', got {cfg.name!r}")
        self.cfg = cfg
        self.lr = float(cfg.lr)
        self.decay_named: list[tuple[str, nn.Parameter]] = []
        self.nodecay_named: list[tuple[str, nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2:
                self.decay_named.append((name, p))
            else:
                self.nodecay_named.append((name, p))
        self.inner = torch.optim.AdamW(
            [
                {"params": [p for _, p in self.decay_named], "weight_decay": cfg.weight_decay},
                {"params": [p for _, p in self.nodecay_named], "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=cfg.eps,
            foreach=False,
            fused=False,
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.inner.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)
        for group in self.inner.param_groups:
            group["lr"] = self.lr

    def step(self) -> None:
        self.inner.step()

    def metadata(self) -> dict[str, Any]:
        return {
            "optimizer": "adamw",
            "decay_param_count": len(self.decay_named),
            "nodecay_param_count": len(self.nodecay_named),
            "backend_pin": {"implementation": "torch.optim.AdamW", "torch_version": torch.__version__},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer_name": "adamw",
            "lr": self.lr,
            "inner_state_dict": self.inner.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("optimizer_name") != "adamw":
            raise ValueError(f"optimizer mismatch: checkpoint is {state.get('optimizer_name')!r}, expected 'adamw'")
        self.inner.load_state_dict(state["inner_state_dict"])
        self.set_lr(float(state["lr"]))


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> AdamWReferenceOptimizer | PrimeMuonV012Optimizer:
    if cfg.name == "adamw":
        return AdamWReferenceOptimizer(model, cfg)
    if cfg.name == "prime_muon_v012":
        return PrimeMuonV012Optimizer(model, cfg)
    raise ValueError(f"unsupported optimizer backend: {cfg.name!r} (no silent fallback)")
