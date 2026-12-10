"""Deployable perceptive Policy MLP and privileged Critic MLP with built-in RunningNorm."""

from __future__ import annotations

import torch
from torch import nn

from .common import RunningNorm, mlp, run_mlp
from .g1 import CORRIDOR_BINS, CORRIDOR_SCAN_DIM, EXTRA_OBS_DIM, FOOTHOLD_SCAN_DIM, NUM_JOINTS, PROPRIO_DIM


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
        self.balance_corridor_gain = False
        self.network = mlp(obs_dim * history_length + extra_dim, list(hidden_dims), NUM_JOINTS)
        with torch.no_grad():
            self.network[-1].weight.mul_(0.01)
            self.network[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(max(extra_dim, 1))
        if extra_dim > FOOTHOLD_SCAN_DIM:
            with torch.no_grad():
                self.extra_norm.var[FOOTHOLD_SCAN_DIM : min(extra_dim, EXTRA_OBS_DIM)].fill_(0.05**2)

    def update_norms(self, obs: torch.Tensor, extra: torch.Tensor | None) -> None:
        self.obs_norm.update(obs)
        if self.extra_dim and extra is not None:
            self.extra_norm.update(extra[..., : self.extra_dim])

    def _corridor_gain_delta(self, corridor: torch.Tensor) -> torch.Tensor:
        """Boost short positive runs toward a four-bin reference in the first linear layer."""
        heights = corridor.unflatten(-1, (2, CORRIDOR_BINS)).float()
        bins = torch.arange(CORRIDOR_BINS, device=heights.device)
        raised = heights > 0.025
        starts = raised & ~torch.roll(raised, shifts=1, dims=-1)
        starts[..., 0] = raised[..., 0]
        run_start = torch.where(starts, bins, -1).cummax(dim=-1).values
        members = (run_start.unsqueeze(-2) == bins[:, None]) & raised.unsqueeze(-2)
        run_heights = torch.where(members, heights.unsqueeze(-2), 0.0)

        # Divide by the learned std so the comparison uses the checkpoint's effective weights.
        std = self.extra_norm.std()[FOOTHOLD_SCAN_DIM:EXTRA_OBS_DIM].unflatten(-1, (2, CORRIDOR_BINS)).float()
        corr_start = self.obs_dim * self.history_length + FOOTHOLD_SCAN_DIM
        weight = self.network[0].weight[:, corr_start : corr_start + CORRIDOR_SCAN_DIM].float().unflatten(
            -1, (2, CORRIDOR_BINS)
        )
        effective = weight / std
        actual = torch.einsum("...fsb,hfb->...fsh", run_heights, effective)
        offset = bins[None, :] - bins[:, None]
        reference = torch.einsum("sb,hfb->fsh", ((offset >= 0) & (offset < 4)).to(effective.dtype), effective)
        reference_norm = reference.norm(dim=-1) * run_heights.amax(dim=-1)
        actual_norm = actual.norm(dim=-1)
        gain = (reference_norm / actual_norm.clamp_min(1e-6)).clamp(1.0, 2.0)
        short = (members.sum(dim=-1) < 4) & (actual_norm > 1e-6)
        gain_delta = torch.where(short, gain - 1.0, 0.0)
        bin_delta = (run_heights * gain_delta.unsqueeze(-1)).sum(dim=-2)
        return (bin_delta / std).flatten(-2)

    def forward(self, obs_hist: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        features = self.obs_norm(obs_hist).flatten(-2)
        if self.extra_dim:
            assert extra is not None
            extra = extra[..., : self.extra_dim]
            normalized = self.extra_norm(extra)
            if self.balance_corridor_gain and self.extra_dim >= EXTRA_OBS_DIM:
                # This is an additive change to the original linear contribution of raised bins only.
                delta = self._corridor_gain_delta(extra[..., FOOTHOLD_SCAN_DIM:EXTRA_OBS_DIM])
                normalized = torch.cat((
                    normalized[..., :FOOTHOLD_SCAN_DIM],
                    normalized[..., FOOTHOLD_SCAN_DIM:EXTRA_OBS_DIM] + delta.to(normalized.dtype),
                    normalized[..., EXTRA_OBS_DIM:],
                ), dim=-1)
            features = torch.cat((features, normalized), dim=-1)
        return run_mlp(self.network, features)


class Critic(nn.Module):
    """Privileged state-value network with built-in RunningNorm."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] | list[int] = (512, 256)):
        super().__init__()
        self.network = mlp(input_dim, list(hidden_dims), 1)
        self.norm = RunningNorm(input_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.network, self.norm(features)).squeeze(-1)
