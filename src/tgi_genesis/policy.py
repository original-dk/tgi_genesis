"""Deployable perceptive Policy MLP and privileged Critic MLP with built-in RunningNorm."""

from __future__ import annotations

import torch
from torch import nn

from .common import RunningNorm, mlp, run_mlp
from .g1 import FOOTHOLD_SCAN_DIM, NUM_JOINTS, PROPRIO_DIM


class Policy(nn.Module):
    """Deployable MLP over proprioception and foothold-scan exteroception, with built-in RunningNorm."""

    def __init__(
        self,
        obs_dim: int = PROPRIO_DIM,
        history_length: int = 1,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        extra_dim: int = FOOTHOLD_SCAN_DIM,
    ):
        super().__init__()
        self.history_length = history_length
        self.obs_dim = obs_dim
        self.extra_dim = extra_dim
        self.network = mlp(obs_dim * history_length + extra_dim, list(hidden_dims), NUM_JOINTS)
        with torch.no_grad():
            self.network[-1].weight.mul_(0.01)
            self.network[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(max(extra_dim, 1))
        if extra_dim > FOOTHOLD_SCAN_DIM:
            with torch.no_grad():
                self.extra_norm.var[FOOTHOLD_SCAN_DIM:].fill_(0.05**2)

    def update_norms(self, obs: torch.Tensor, extra: torch.Tensor | None) -> None:
        self.obs_norm.update(obs)
        if self.extra_dim and extra is not None:
            self.extra_norm.update(extra[..., : self.extra_dim])

    def forward(self, obs_hist: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        features = self.obs_norm(obs_hist).flatten(-2)
        if self.extra_dim:
            assert extra is not None
            features = torch.cat((features, self.extra_norm(extra[..., : self.extra_dim])), dim=-1)
        return run_mlp(self.network, features)


class Critic(nn.Module):
    """Privileged state-value network with built-in RunningNorm."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] | list[int] = (512, 256)):
        super().__init__()
        self.network = mlp(input_dim, list(hidden_dims), 1)
        self.norm = RunningNorm(input_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.network, self.norm(features)).squeeze(-1)
