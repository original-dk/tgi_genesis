"""Success-guided sampling (SGS) terrain curriculum.

Each configuration (terrain cell x spawn patch x travel direction) keeps its last outcomes,
p_i = mean(window), and is sampled with:

    w_i = max((p_i + eps)^(kappa t) (1 - p_i + eps)^(kappa (1 - t)), eps)
    P(i) = softmax(log(w_i + eps) / T)

within each terrain type, preserving the configured terrain-type group prior.
"""

from __future__ import annotations

import math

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
        # Many environments can finish the same configuration in a single step.
        # Keep only the last window to avoid duplicate writes to a CUDA ring slot.
        keep = (pos + self.window >= len(ids)) | (ids != ids.roll(-self.window))
        self.outcomes[ids[keep], slot[keep]] = success[order[keep]].float()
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


class TerrainSGS(SuccessGuidedSampler):
    """Sample (cell, spawn patch, travel direction) and track each active episode."""

    def __init__(self, grid, cfg, num_envs, device):
        self.rows, self.cols = grid.terrain_origins.shape[:2]
        self.spawns = int(cfg["sgs_spawns"])
        self.dirs = int(cfg["sgs_dirs"])
        self.side = math.isqrt(self.spawns)
        if self.side**2 != self.spawns or self.spawns < 1 or self.dirs < 1:
            raise ValueError("SGS requires a square spawn grid and at least one direction")
        self.per_cell = self.spawns * self.dirs
        ids = torch.arange(self.rows * self.cols * self.per_cell, device=device)
        stride = self.cols * self.per_cell
        col_type = torch.as_tensor(grid.col_type, device=device, dtype=torch.long)
        super().__init__(
            len(ids), device, window=int(cfg["sgs_window"]), target=float(cfg["sgs_target"]),
            group=col_type[(ids // self.per_cell) % self.cols],
            group_prior=torch.as_tensor(grid.proportions, device=device, dtype=torch.float32),
            prev=torch.where(ids >= stride, ids - stride, -1), neighbor=float(cfg["sgs_neighbor"]),
        )
        self.cfg_id = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.start_xy = torch.zeros(num_envs, 2, device=device)
        self.cmd_dist = torch.zeros(num_envs, device=device)
        self.max_dist = max(grid.tile_size[0] / 2.0 - 0.5, 1.0)

    def draw(self, env_ids):
        ids = self.sample(len(env_ids))
        self.cfg_id[env_ids] = ids
        cells = ids // self.per_cell
        patch = (ids % self.per_cell) // self.dirs
        ij = torch.stack((patch // self.side, patch % self.side), dim=-1)
        offset = (ij + torch.rand(ij.shape, device=ids.device)) / self.side - 0.5
        return cells // self.cols, cells % self.cols, offset

    def align_commands(self, commands, ids, plank):
        """Map desired world travel to a body heading, preserving AMP stand and turn modes."""
        if self.dirs > 1:
            travel = ((ids % self.dirs) + torch.rand_like(commands[:, 0])) * (2 * math.pi / self.dirs) - math.pi
            heading = travel - torch.atan2(commands[:, 1], commands[:, 0])
            commands[:, 3] = torch.atan2(torch.sin(heading), torch.cos(heading))
            # AMP needs constant-command windows on flat ground. Retain its direct yaw modes there.
            moving = (commands[:, 5] == 0) & (commands[:, 6] == 0)
            commands[:, 4] = (moving & (plank | (commands[:, 4] > 0.5))).float()
        return commands

    def finish(self, env_ids, xy, speed, steps, max_steps, dt, exited=None):
        distance = (xy - self.start_xy[env_ids]).norm(dim=-1)
        remaining = (max_steps - steps).clamp(min=0).float() * dt
        commanded = self.cmd_dist[env_ids] + speed * remaining
        walked = distance > (0.8 * commanded).clamp(max=self.max_dist)
        if exited is not None:
            walked = walked | exited
        survived = steps >= max_steps - 1
        self.record(self.cfg_id[env_ids], torch.where(commanded >= 1.0, walked, survived))
