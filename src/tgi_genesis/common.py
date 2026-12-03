"""Shared MLP builder, running normalizer, and optional mixed-precision helper."""

from __future__ import annotations

import torch
from torch import nn

AMP_DTYPE: torch.dtype | None = None


def mlp(
    input_dim: int,
    hidden_dims: list[int] | tuple[int, ...],
    output_dim: int,
    activation=nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(current_dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(activation())
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


def run_mlp(network: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or inputs.device.type != "cuda":
        return network(inputs)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return network(inputs).float()


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, num_features: int, max_count: float = 2e8, epsilon: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("var", torch.ones(num_features))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = max_count
        self.epsilon = epsilon

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        values = values.reshape(-1, values.shape[-1]).float()
        if values.shape[0] == 0:
            return
        should_update = self.count < self.max_count
        batch_count = values.shape[0]
        batch_mean = values.mean(0)
        batch_var = values.var(0, unbiased=False)
        total_count = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * batch_count / total_count
        new_var = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total_count
        ) / total_count
        self.mean.copy_(torch.where(should_update, new_mean, self.mean))
        self.var.copy_(torch.where(should_update, new_var, self.var))
        self.count.copy_(torch.where(should_update, total_count, self.count))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / torch.sqrt(self.var + self.epsilon**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.epsilon**2)
