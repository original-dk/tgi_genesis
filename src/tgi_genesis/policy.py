"""Deployable perceptive Policy (with 1D Conv corridor encoder) and privileged Critic MLP."""

from __future__ import annotations

import torch
from torch import nn

from .common import RunningNorm, mlp, run_mlp
from .g1 import (
    CORRIDOR_FOOT_DIM,
    CORRIDOR_POINTS,
    CORRIDOR_START,
    CORRIDOR_STEP,
    EXTRA_OBS_DIM,
    FOOTHOLD_SCAN_DIM,
    NUM_JOINTS,
    PROPRIO_DIM,
)


class CorridorEncoder(nn.Module):
    """Shared per-foot 1D Conv + Max/Mean-Pool encoder over 2 cm full-sole + corridor profile [-0.24, +0.58]."""

    HEIGHT_SCALE = 0.15
    DIST_SCALE = 0.60

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.out_per_foot = 2 * hidden
        self.out_dim = 2 * self.out_per_foot
        self.conv = nn.Sequential(
            nn.Conv1d(3, hidden, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.ELU(),
        )
        d_pos = (CORRIDOR_START + CORRIDOR_STEP * torch.arange(CORRIDOR_POINTS, dtype=torch.float32)) / self.DIST_SCALE
        self.register_buffer("d_pos", d_pos.view(1, 1, CORRIDOR_POINTS))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # d_pos is a fixed coordinate grid matching mdp._corridor_scan; preserve the active grid
        # even when resuming from a legacy checkpoint with a different corridor length/range (e.g. 32 -> 42).
        key = prefix + "d_pos"
        expected = self.d_pos.clone()
        had_key = key in state_dict
        old_val = state_dict[key] if had_key else None
        if had_key:
            state_dict[key] = expected.to(dtype=old_val.dtype, device=old_val.device)
        try:
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
        finally:
            if had_key:
                state_dict[key] = old_val
        with torch.no_grad():
            self.d_pos.copy_(expected)

    def forward(self, corridor: torch.Tensor) -> torch.Tensor:
        """Encode (..., 2 * CORRIDOR_FOOT_DIM) per-foot [rel_h(42), foot_clear(1)] -> (..., 64)."""
        lead = corridor.shape[:-1]
        per_foot = corridor.reshape(-1, CORRIDOR_FOOT_DIM).float()
        rel_h = per_foot[:, :CORRIDOR_POINTS].unsqueeze(1) / self.HEIGHT_SCALE
        clear = (per_foot[:, CORRIDOR_POINTS:] / self.HEIGHT_SCALE).unsqueeze(-1).expand(-1, 1, CORRIDOR_POINTS)
        d_pos = self.d_pos.expand(rel_h.shape[0], -1, -1).to(dtype=rel_h.dtype)
        h = self.conv(torch.cat((rel_h, d_pos, clear), dim=1))
        pooled = torch.cat((h.amax(dim=-1), h.mean(dim=-1)), dim=-1)
        return pooled.reshape(*lead, self.out_dim)


class Policy(nn.Module):
    """Deployable perceptive policy over proprioception, foothold-scan, and 1D-Conv corridor scan."""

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
        self.fh_dim = min(extra_dim, FOOTHOLD_SCAN_DIM)
        self.corridor_encoder: CorridorEncoder | None = None
        if extra_dim > FOOTHOLD_SCAN_DIM:
            if extra_dim != EXTRA_OBS_DIM:
                raise ValueError(f"Unsupported extra_dim={extra_dim}; expected {FOOTHOLD_SCAN_DIM} or {EXTRA_OBS_DIM}.")
            self.corridor_encoder = CorridorEncoder()
            mlp_extra_dim = FOOTHOLD_SCAN_DIM + self.corridor_encoder.out_dim
        else:
            mlp_extra_dim = extra_dim

        self.network = mlp(obs_dim * history_length + mlp_extra_dim, list(hidden_dims), NUM_JOINTS)
        with torch.no_grad():
            self.network[-1].weight.mul_(0.01)
            self.network[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(max(self.fh_dim, 1))

    def update_norms(self, obs: torch.Tensor, extra: torch.Tensor | None) -> None:
        self.obs_norm.update(obs)
        if self.fh_dim and extra is not None:
            self.extra_norm.update(extra[..., : self.fh_dim])

    def forward(self, obs_hist: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        features = self.obs_norm(obs_hist).flatten(-2)
        if self.extra_dim:
            assert extra is not None
            fh = self.extra_norm(extra[..., : self.fh_dim])
            if self.corridor_encoder is not None:
                corr = self.corridor_encoder(extra[..., FOOTHOLD_SCAN_DIM : self.extra_dim])
                features = torch.cat((features, fh, corr.to(features.dtype)), dim=-1)
            else:
                features = torch.cat((features, fh), dim=-1)
        return run_mlp(self.network, features)


class Critic(nn.Module):
    """Privileged InstantAMP state-value network: LayerNorm + SiLU + zero-init output head + RunningNorm."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] | list[int] = (512, 512, 256)):
        super().__init__()
        self.network = mlp(input_dim, list(hidden_dims), 1, activation=nn.SiLU, layer_norm=True)
        with torch.no_grad():
            self.network[-1].weight.zero_()
            self.network[-1].bias.zero_()
        self.norm = RunningNorm(input_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.network, self.norm(features)).squeeze(-1)
