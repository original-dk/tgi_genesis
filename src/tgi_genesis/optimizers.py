"""Muon + Adam hybrid optimizer, cosine learning-rate schedule, and non-finite gradient skipping."""

from __future__ import annotations

import math

import torch
from torch import nn


class MuonAdam:
    """Muon on 2D weight matrices (both sides >= min_dim), Adam on remaining parameters, sharing one schedule."""

    def __init__(
        self,
        module: nn.Module,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        muon_lr_mult: float = 1.0,
        min_dim: int = 128,
    ):
        params = list(module.parameters())
        self.matrices = [p for p in params if p.ndim == 2 and min(p.shape) >= min_dim]
        matrix_ids = {id(p) for p in self.matrices}
        self.others = [p for p in params if id(p) not in matrix_ids]
        self.muon_lr_mult = muon_lr_mult
        self.muon = (
            torch.optim.Muon(
                self.matrices, lr=lr * muon_lr_mult, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
            )
            if self.matrices
            else None
        )
        fused = any(p.is_cuda for p in self.others)
        self.adam = torch.optim.Adam(self.others, lr=lr, betas=betas, fused=fused) if self.others else None
        self.found_inf: torch.Tensor | None = None

    def describe(self) -> str:
        n_mat = sum(p.numel() for p in self.matrices) / 1e6
        n_rest = sum(p.numel() for p in self.others) / 1e6
        return f"{n_mat:.2f} M params on Muon ({len(self.matrices)} matrices), {n_rest:.2f} M on Adam"

    def set_lr(self, lr: float) -> None:
        if self.muon is not None:
            for group in self.muon.param_groups:
                group["lr"] = lr * self.muon_lr_mult
        if self.adam is not None:
            for group in self.adam.param_groups:
                group["lr"] = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.found_inf is not None:
            ok = self.found_inf == 0
            for p in self.matrices:
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))
            if self.adam is not None:
                if self.adam.param_groups[0].get("fused", False):
                    self.adam.found_inf = self.found_inf
                else:
                    for p in self.others:
                        if p.grad is not None:
                            p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))
        if self.muon is not None:
            self.muon.step()
        if self.adam is not None:
            self.adam.step()

    def state_dict(self) -> dict:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adam": self.adam.state_dict() if self.adam is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])


Optimizer = torch.optim.Adam | MuonAdam


def make_optimizer(
    kind: str,
    module: nn.Module,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    muon_lr_mult: float = 1.0,
    muon_min_dim: int = 128,
) -> Optimizer:
    if kind == "muon":
        return MuonAdam(module, lr, betas=betas, muon_lr_mult=muon_lr_mult, min_dim=muon_min_dim)
    params = list(module.parameters())
    fused = any(p.is_cuda for p in params)
    return torch.optim.Adam(params, lr=lr, betas=betas, fused=fused)


def set_lr(opt: Optimizer, lr: float) -> None:
    if isinstance(opt, MuonAdam):
        opt.set_lr(lr)
    else:
        for group in opt.param_groups:
            group["lr"] = lr


def cosine_lr(base: float, iteration: int, decay_iters: int) -> float:
    """Cosine decay from ``base`` to ``0.1 * base`` over ``decay_iters``, constant afterwards."""
    if iteration >= decay_iters:
        return base * 0.1
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * iteration / decay_iters)))


def skip_if_nonfinite(opt: Optimizer, grad_norm: torch.Tensor) -> None:
    if isinstance(opt, MuonAdam) or opt.param_groups[0].get("fused", False):
        opt.found_inf = (~torch.isfinite(grad_norm)).float()
