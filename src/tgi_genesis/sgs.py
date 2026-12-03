"""Success-guided sampling (SGS) terrain curriculum.

Each configuration (terrain cell x spawn patch x travel direction) keeps its last outcomes,
p_i = mean(window), and is sampled with:

    w_i = max((p_i + eps)^(kappa t) (1 - p_i + eps)^(kappa (1 - t)), eps)
    P(i) = softmax(log(w_i + eps) / T)

within each terrain type, preserving the configured terrain-type group prior.
"""

from __future__ import annotations

import torch


class SuccessGuidedSampler:
    def __init__(
        self,
        num_configs: int,
        device: str | torch.device,
        window: int = 16,
        target: float = 0.8,
        kappa: float = 5.0,
        temperature: float = 2.0,
        eps: float = 1e-8,
        group: torch.Tensor | None = None,
        group_prior: torch.Tensor | None = None,
        prev: torch.Tensor | None = None,
        neighbor: float = 0.25,
    ):
        self.num_configs = num_configs
        self.window = window
        self.group = group
        self.group_prior = group_prior
        self.target = target
        self.kappa = kappa
        self.temperature = max(temperature, 1.0)
        self.eps = eps
        self.outcomes = torch.zeros(num_configs, window, device=device)
        self.count = torch.zeros(num_configs, dtype=torch.long, device=device)
        self.prev = prev
        self.neighbor = neighbor
        self.levels = 0
        if prev is not None:
            cursor = torch.arange(num_configs, device=device)
            while bool((cursor >= 0).any()):
                cursor = torch.where(cursor >= 0, prev[cursor.clamp(min=0)], cursor)
                self.levels += 1

    def success_rate(self) -> torch.Tensor:
        filled = self.count.clamp(max=self.window)
        return self.outcomes.sum(-1) / filled.clamp(min=1)

    def effective_success(self) -> torch.Tensor:
        rate = self.success_rate()
        if self.prev is None or self.neighbor <= 0:
            return rate
        for _ in range(self.levels):
            prev_rate = torch.where(
                self.prev >= 0, rate[self.prev.clamp(min=0)], torch.zeros_like(rate)
            )
            rate = torch.maximum(rate, self.neighbor * prev_rate)
        return rate

    def probs(self) -> torch.Tensor:
        p = self.effective_success()
        w = (p + self.eps) ** (self.kappa * self.target) * (1.0 - p + self.eps) ** (
            self.kappa * (1.0 - self.target)
        )
        logit = torch.log(w.clamp(min=self.eps) + self.eps) / self.temperature
        if self.group is None:
            return torch.softmax(logit, dim=0)
        exp_logit = torch.exp(logit - logit.max())
        group_sum = torch.zeros_like(self.group_prior).index_add_(0, self.group, exp_logit)
        return self.group_prior[self.group] * exp_logit / group_sum[self.group].clamp(min=1e-12)

    def record(self, cfg_ids: torch.Tensor, success: torch.Tensor) -> None:
        if cfg_ids.numel() == 0:
            return
        ids, order = torch.sort(cfg_ids, stable=True)
        pos = torch.arange(len(ids), device=ids.device)
        first = torch.full((self.num_configs,), len(ids), device=ids.device, dtype=torch.long).scatter_reduce(
            0, ids, pos, "amin"
        )
        slot = (self.count[ids] + pos - first[ids]) % self.window
        self.outcomes[ids, slot] = success[order].float()
        self.count.index_add_(0, ids, torch.ones_like(ids))

    def sample(self, num_samples: int) -> torch.Tensor:
        return torch.multinomial(self.probs(), num_samples, replacement=True)

    def stats(self) -> dict[str, float]:
        probs = self.probs()
        rates = self.success_rate()
        visited = self.count > 0
        return {
            "sgs_eff_configs": float(torch.exp(-(probs * probs.clamp(min=1e-30).log()).sum())),
            "sgs_mean_success": float(rates[visited].mean()) if visited.any() else 0.0,
            "sgs_visited": float(visited.float().mean()),
            "sgs_target_band": float(probs[(rates > 0.3) & (rates < 0.9)].sum()),
        }
