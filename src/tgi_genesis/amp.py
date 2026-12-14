"""Exact InstantAMP WGAN-GP motion prior for differentiable world-model imagination (PyTorch port).

Follows RoboticsResearchHubVN/InstantAMP verbatim:
- Multi-frame window (``frames`` consecutive 50 Hz frames) of 76-dim features:
  ``[q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]``
- ELU MLP critic ``[frames * 76, 1024, 512, 1]`` with running normalizer updated only on valid robot frames
- WGAN-GP loss: ``mean D(robot) - mean D(demo) + 1e-3 * mean D(demo)^2 + 10 * mean((||∇D(x_hat)||_2 - 1)^2)``
- Style reward centered at the robot's EMA mean score ``mu_robot``:
  ``0.5 * (1 + tanh((d - mu_robot) / scale))``, differentiable through the critic for BPTT.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn

from .amp_data import AMP_FRAME_DIM, AMPMotionDataset

EMA = 0.99
SCORE_FLOOR = 0.5
NORM_CLIP = 10.0


@dataclass
class AMPConfig:
    enabled: bool = False
    dataset_path: str = "data/amp_g1_wgan_locomotion.npz"
    stairs_up_dataset_path: str | None = None
    stairs_down_dataset_path: str | None = None
    idle_dataset_path: str | None = None
    frames: int = 10
    hidden: tuple[int, ...] = (1024, 512)
    w_style: float = 2.0
    lerp: float = 0.0
    style_scale: float = 5.0
    gate: str = "track_shift"
    track_lo: float = 0.25
    terrain_min: float = 1.0
    terrain_scale: float = 0.05
    slope_threshold: float = 0.06
    slope_width: float = 0.03
    stairs_down_weight: float = 1.0
    idle_weight: float = 1.0
    lr: float = 1e-4
    gp_weight: float = 10.0
    drift: float = 1e-3
    batch_size: int = 4096
    steps: int = 2
    recent: int = 100
    delay_iters: int = 500
    ramp_iters: int = 4000


class RunningObsNorm(nn.Module):
    """Weighted Welford running normalizer matching InstantAMP's ``rn_update`` / ``normalize``."""

    def __init__(self, dim: int, clip: float = NORM_CLIP, eps: float = 1e-2):
        super().__init__()
        self.clip = float(clip)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        flat = x.detach().reshape(-1, self.mean.shape[0]).float()
        if weights is None:
            w = torch.ones(flat.shape[0], device=flat.device, dtype=torch.float32)
        else:
            w = weights.detach().reshape(-1).float()
        b_count = float(w.sum())
        if b_count < 1.0:
            return
        w_n = w / b_count
        b_mean = (flat * w_n.unsqueeze(-1)).sum(dim=0)
        b_var = (((flat - b_mean) ** 2) * w_n.unsqueeze(-1)).sum(dim=0)
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m2 = self.var * self.count + b_var * b_count + (delta**2) * self.count * b_count / tot
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp(min=1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class WGANCritic(nn.Module):
    """ELU MLP WGAN-GP critic on flattened ``(frames, frame_dim)`` windows."""

    def __init__(
        self,
        frames: int,
        frame_dim: int = AMP_FRAME_DIM,
        hidden_dims: tuple[int, ...] = (1024, 512),
    ):
        super().__init__()
        self.frames = int(frames)
        self.frame_dim = int(frame_dim)
        self.norm = RunningObsNorm(frame_dim)
        layers: list[nn.Module] = []
        in_dim = self.frames * self.frame_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ELU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        # Running EMA of [mu_demo, mu_robot]
        self.register_buffer("mu", torch.zeros(2))

    def forward_normalized(self, x_norm_flat: torch.Tensor) -> torch.Tensor:
        return self.net(x_norm_flat).squeeze(-1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """windows: (..., frames, frame_dim) -> scalar critic scores (...,)."""
        x = self.norm(windows).reshape(*windows.shape[:-2], -1)
        return self.forward_normalized(x)


@contextmanager
def _freeze_params(module: nn.Module):
    prev = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(module.parameters(), prev, strict=True):
            p.requires_grad_(flag)


class AMPTrainer:
    """InstantAMP WGAN-GP critic trainer and differentiable style reward for world-model BPTT."""

    def __init__(self, cfg: AMPConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.dataset = AMPMotionDataset(cfg.dataset_path, cfg.frames, device)
        self.disc = WGANCritic(cfg.frames, AMP_FRAME_DIM, tuple(cfg.hidden)).to(device)
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=cfg.lr, betas=(0.5, 0.9))

        self.stairs_up: AMPTrainer | None = None
        self.stairs_down: AMPTrainer | None = None
        self.idle: AMPTrainer | None = None
        sub_base = {
            **cfg.__dict__,
            "stairs_up_dataset_path": None,
            "stairs_down_dataset_path": None,
            "idle_dataset_path": None,
        }
        if cfg.stairs_up_dataset_path:
            self.stairs_up = AMPTrainer(AMPConfig(**{**sub_base, "dataset_path": cfg.stairs_up_dataset_path}), device)
        if cfg.stairs_down_dataset_path:
            self.stairs_down = AMPTrainer(
                AMPConfig(**{**sub_base, "dataset_path": cfg.stairs_down_dataset_path}), device
            )
        if cfg.idle_dataset_path:
            self.idle = AMPTrainer(AMPConfig(**{**sub_base, "dataset_path": cfg.idle_dataset_path}), device)

    @property
    def has_stair_experts(self) -> bool:
        return self.stairs_up is not None or self.stairs_down is not None

    @property
    def has_idle_expert(self) -> bool:
        return self.idle is not None

    def ramp(self, iteration: int) -> float:
        if self.cfg.ramp_iters <= 0:
            return 1.0 if iteration >= self.cfg.delay_iters else 0.0
        return float(max(0.0, min(1.0, (iteration - self.cfg.delay_iters) / float(self.cfg.ramp_iters))))

    def style_from_scores(self, d: torch.Tensor) -> torch.Tensor:
        """InstantAMP ``style(st, d, scale)`` in ``(0, 1)``, centered at ``mu_robot``."""
        mu_d, mu_r = self.disc.mu[0], self.disc.mu[1]
        scale = float(self.cfg.style_scale)
        if scale > 0.0:
            return 0.5 * (1.0 + torch.tanh((d - mu_r) / scale))
        mid = 0.5 * (mu_d + mu_r)
        half_gap = torch.clamp(0.5 * (mu_d - mu_r), min=SCORE_FLOOR)
        return 0.5 * (1.0 + torch.tanh((d - mid) / half_gap))

    def style_reward(self, windows: torch.Tensor) -> torch.Tensor:
        """Differentiable style reward in ``(0, 1)`` for imagined windows ``(..., frames, 76)``."""
        with _freeze_params(self.disc):
            d = self.disc(windows)
            return self.style_from_scores(d)

    def style_reward_multi(
        self,
        windows: torch.Tensor,
        w_flat: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        """Terrain-routed differentiable style reward across flat, stairs-up, and stairs-down experts."""
        total = w_flat * self.style_reward(windows)
        if self.stairs_up is not None:
            total = total + w_up * self.stairs_up.style_reward(windows)
        if self.stairs_down is not None:
            total = total + (float(self.cfg.stairs_down_weight) * w_down) * self.stairs_down.style_reward(windows)
        return total

    def update_multi(
        self,
        robot_windows: torch.Tensor,
        w_flat: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> dict[str, float]:
        """Update flat, stairs-up, and stairs-down critics with their respective terrain-routed weights."""
        out = self.update(robot_windows, w_flat)
        if self.stairs_up is not None:
            up_m = self.stairs_up.update(robot_windows, w_up)
            out["amp_up_d_robot"] = up_m["amp_d_robot"]
            out["amp_up_gp"] = up_m["amp_gp"]
            out["amp_up_usable"] = up_m["amp_usable"]
        if self.stairs_down is not None:
            dn_m = self.stairs_down.update(robot_windows, w_down)
            out["amp_down_d_robot"] = dn_m["amp_d_robot"]
            out["amp_down_gp"] = dn_m["amp_gp"]
            out["amp_down_usable"] = dn_m["amp_usable"]
        return out

    def update_idle(self, robot_windows: torch.Tensor, weights: torch.Tensor) -> dict[str, float]:
        """Update the standing-idle critic strictly on stationary robot windows."""
        if self.idle is None:
            return {}
        im = self.idle.update(robot_windows, weights)
        return {
            "amp_idle_d_robot": im["amp_d_robot"],
            "amp_idle_gp": im["amp_gp"],
            "amp_idle_usable": im["amp_usable"],
        }

    def update(self, robot_windows: torch.Tensor, weights: torch.Tensor) -> dict[str, float]:
        """Run ``cfg.steps`` WGAN-GP critic updates on ``(B, frames, 76)`` robot windows with mask ``weights``."""
        n_total = robot_windows.shape[0]
        if n_total < 8 or float(weights.sum()) < 1.0:
            return {"amp_loss": 0.0, "amp_gp": 0.0, "amp_d_demo": 0.0, "amp_d_robot": 0.0, "amp_usable": 0.0}

        bs = min(self.cfg.batch_size, n_total)
        self.disc.train()
        tot_loss = tot_gp = tot_dd = tot_dr = tot_use = 0.0

        for _ in range(self.cfg.steps):
            demo = self.dataset.sample(bs)  # (bs, F, 76)
            idx = torch.randint(0, n_total, (bs,), device=self.device)
            rob = robot_windows[idx].detach()
            wt = weights[idx].detach().float()
            w_sum = wt.sum().clamp(min=1.0)

            xd = self.disc.norm(demo).detach()
            xr = self.disc.norm(rob).detach()

            d_demo = self.disc.forward_normalized(xd.reshape(bs, -1))
            d_robot_all = self.disc.forward_normalized(xr.reshape(bs, -1))
            d_robot = (wt * d_robot_all).sum() / w_sum

            eps = torch.rand(bs, 1, 1, device=self.device)
            xh = (eps * xd + (1.0 - eps) * xr).reshape(bs, -1).detach().requires_grad_(True)
            d_hat = self.disc.forward_normalized(xh)
            grad = torch.autograd.grad(
                outputs=d_hat.sum(),
                inputs=xh,
                create_graph=True,
                retain_graph=True,
            )[0]
            grad_norm = torch.sqrt(grad.pow(2).sum(dim=-1) + 1e-12)
            gp = self.cfg.gp_weight * (wt * (grad_norm - 1.0).pow(2)).sum() / w_sum

            loss = d_robot - d_demo.mean() + self.cfg.drift * d_demo.pow(2).mean() + gp

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
            self.opt.step()

            # InstantAMP updates normalizer ONLY on valid robot frames
            self.disc.norm.update(rob, weights=wt.unsqueeze(-1).expand(-1, rob.shape[1]))

            # Update EMA of [mu_demo, mu_robot]
            with torch.no_grad():
                if float(wt.sum()) > 0.0:
                    now = torch.stack((d_demo.mean(), d_robot))
                    if float(self.disc.mu[0]) == 0.0 and float(self.disc.mu[1]) == 0.0:
                        self.disc.mu.copy_(now)
                    else:
                        self.disc.mu.mul_(EMA).add_(now * (1.0 - EMA))

            tot_loss += float(loss.detach())
            tot_gp += float(gp.detach())
            tot_dd += float(d_demo.detach().mean())
            tot_dr += float(d_robot.detach())
            tot_use += float(wt.mean())

        s = float(self.cfg.steps)
        return {
            "amp_loss": tot_loss / s,
            "amp_gp": tot_gp / s,
            "amp_d_demo": tot_dd / s,
            "amp_d_robot": tot_dr / s,
            "amp_usable": tot_use / s,
        }

    def state_dict(self) -> dict:
        out: dict = {"disc": self.disc.state_dict(), "opt": self.opt.state_dict()}
        if self.stairs_up is not None:
            out["stairs_up"] = self.stairs_up.state_dict()
        if self.stairs_down is not None:
            out["stairs_down"] = self.stairs_down.state_dict()
        if self.idle is not None:
            out["idle"] = self.idle.state_dict()
        return out

    def load_state_dict(self, state: dict) -> None:
        self.disc.load_state_dict(state["disc"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
        if self.stairs_up is not None and "stairs_up" in state:
            self.stairs_up.load_state_dict(state["stairs_up"])
        if self.stairs_down is not None and "stairs_down" in state:
            self.stairs_down.load_state_dict(state["stairs_down"])
        if self.idle is not None and "idle" in state:
            self.idle.load_state_dict(state["idle"])
