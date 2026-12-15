"""Pure InstantAMP 8-mode Conditional WGAN-GP motion prior for differentiable world-model BPTT.

Follows RoboticsResearchHubVN/InstantAMP verbatim, extended to 8-mode conditional AMP:
- 10-frame window of 76-dim features: ``[q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]``
- 8-dim command condition ``c = [idle, turn_l, turn_r, walk_fwd, jog_fwd, walk_bwd, jog_bwd, side]``
- ELU MLP critic ``[frames * 76 + 8, 1024, 512, 1]`` with running normalizer (``sqrt(var + eps^2)``, ``max_count=2e8``)
- WGAN-GP loss: ``mean D(robot, c) - mean D(demo, c) + 1e-3 * mean D(demo, c)^2 + 10 * mean((||∇_x D(x_hat, c)||_2 - 1)^2)``
- Style reward centered at per-mode EMA robot score (imagined ``mu_imag(c)`` in BPTT to avoid tanh saturation):
  ``0.5 * (1 + tanh((d - mu(c)) / style_scale))``, differentiable through the critic for BPTT.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from .amp_data import AMP_COND_DIM, AMP_FRAME_DIM, AMPMotionDataset

EMA = 0.99
SCORE_FLOOR = 0.5
NORM_CLIP = 10.0


def command_to_amp_cond(command: torch.Tensor, jog_lo: float = 0.95, jog_hi: float = 1.25) -> torch.Tensor:
    """Map ``command = [vx, vy, wz]`` to 8-dim weights ``[idle, turn_l, turn_r, walk_fwd, jog_fwd, walk_bwd, jog_bwd, side]``."""
    cmd = command.detach().float()
    vx, vy, wz = cmd[..., 0], cmd[..., 1], cmd[..., 2]
    v2 = vx * vx + vy * vy
    vxy = torch.sqrt(v2 + 1e-12)
    moving = ((vxy + wz.abs()) > 0.05).float()
    translating = (vxy > 0.05).float()

    denom = v2.clamp(min=1e-8)
    w_fwd = vx.clamp(min=0.0).square() / denom
    w_bwd = (-vx).clamp(min=0.0).square() / denom
    w_side = (vy * vy) / denom

    jog_alpha = ((vx.abs() - jog_lo) / max(jog_hi - jog_lo, 1e-4)).clamp(0.0, 1.0)
    c_idle = 1.0 - moving
    c_turn = moving * (1.0 - translating)
    c_turn_l = c_turn * (wz > 0.0).float()
    c_turn_r = c_turn * (wz <= 0.0).float()
    c_walk_fwd = translating * w_fwd * (1.0 - jog_alpha)
    c_jog_fwd = translating * w_fwd * jog_alpha
    c_walk_bwd = translating * w_bwd * (1.0 - jog_alpha)
    c_jog_bwd = translating * w_bwd * jog_alpha
    c_side = translating * w_side
    return torch.stack((c_idle, c_turn_l, c_turn_r, c_walk_fwd, c_jog_fwd, c_walk_bwd, c_jog_bwd, c_side), dim=-1)


@dataclass
class AMPConfig:
    dataset_path: str = "data/amp_g1_wgan_flat8.npz"
    jog_lo: float = 0.95
    jog_hi: float = 1.25
    frames: int = 10
    hidden: tuple[int, ...] = (1024, 512)
    lerp: float = 0.5
    style_scale: float = 5.0
    track_lo: float = 0.25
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

    def __init__(self, dim: int, clip: float = NORM_CLIP, eps: float = 1e-2, max_count: float = 2e8):
        super().__init__()
        self.clip = float(clip)
        self.eps = float(eps)
        self.max_count = float(max_count)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        if float(self.count) >= self.max_count:
            return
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
        return ((x - self.mean) / torch.sqrt(self.var + self.eps**2)).clamp(-self.clip, self.clip)


class WGANCritic(nn.Module):
    """ELU MLP WGAN-GP critic on flattened ``(frames, 76)`` windows conditioned on 8-dim ``c``."""

    def __init__(
        self,
        frames: int,
        frame_dim: int = AMP_FRAME_DIM,
        hidden_dims: tuple[int, ...] = (1024, 512),
        cond_dim: int = AMP_COND_DIM,
    ):
        super().__init__()
        self.frames = int(frames)
        self.frame_dim = int(frame_dim)
        self.cond_dim = int(cond_dim)
        self.norm = RunningObsNorm(frame_dim)
        layers: list[nn.Module] = []
        in_dim = self.frames * self.frame_dim + self.cond_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ELU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(2))
        self.register_buffer("mu_mode", torch.zeros(self.cond_dim, 2))
        self.register_buffer("mu_mode_init", torch.zeros(self.cond_dim, dtype=torch.bool))
        self.register_buffer("mu_imag", torch.zeros(self.cond_dim))
        self.register_buffer("mu_imag_init", torch.zeros(self.cond_dim, dtype=torch.bool))

    def forward_normalized(self, x_norm_flat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_in = torch.cat((x_norm_flat, cond.to(dtype=x_norm_flat.dtype)), dim=-1)
        return self.net(x_in).squeeze(-1)

    def forward(self, windows: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """windows: (..., frames, 76), cond: (..., 8) -> scalar critic scores (...,)."""
        x = self.norm(windows).reshape(*windows.shape[:-2], -1)
        return self.forward_normalized(x, cond)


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
    """InstantAMP 8-mode Conditional WGAN-GP critic trainer and differentiable style reward."""

    def __init__(self, cfg: AMPConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.dataset = AMPMotionDataset(cfg.dataset_path, cfg.frames, device)
        self.disc = WGANCritic(cfg.frames, AMP_FRAME_DIM, tuple(cfg.hidden), cond_dim=AMP_COND_DIM).to(device)
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=cfg.lr, betas=(0.5, 0.9))

    def ramp(self, iteration: int) -> float:
        if self.cfg.ramp_iters <= 0:
            return 1.0 if iteration >= self.cfg.delay_iters else 0.0
        return float(max(0.0, min(1.0, (iteration - self.cfg.delay_iters) / float(self.cfg.ramp_iters))))

    @torch.no_grad()
    def _update_imag_mu(self, d: torch.Tensor, cond: torch.Tensor) -> None:
        d_f = d.detach().reshape(-1).float()
        c_f = cond.detach().reshape(-1, self.disc.cond_dim).float()
        c_sum = c_f.sum(dim=0)
        valid = c_sum >= 1.0
        if not valid.any():
            return
        mean_d = (c_f * d_f.unsqueeze(-1)).sum(dim=0) / c_sum.clamp(min=1.0)
        first = valid & (~self.disc.mu_imag_init)
        upd = valid & self.disc.mu_imag_init
        if first.any():
            self.disc.mu_imag[first] = mean_d[first]
            self.disc.mu_imag_init[first] = True
        if upd.any():
            self.disc.mu_imag[upd] = self.disc.mu_imag[upd] * EMA + mean_d[upd] * (1.0 - EMA)

    def style_from_scores(self, d: torch.Tensor, cond: torch.Tensor, *, use_imag: bool = False) -> torch.Tensor:
        """InstantAMP ``style(st, d, scale)`` in ``(0, 1)``, centered at per-mode EMA robot score."""
        eff_mu = torch.where(
            self.disc.mu_mode_init.unsqueeze(-1),
            self.disc.mu_mode,
            self.disc.mu.unsqueeze(0).expand_as(self.disc.mu_mode),
        )
        mu_c = torch.matmul(cond.to(dtype=eff_mu.dtype), eff_mu)
        mu_d, mu_r = mu_c[..., 0], mu_c[..., 1]
        if use_imag:
            eff_imag = torch.where(self.disc.mu_imag_init, self.disc.mu_imag, eff_mu[:, 1])
            mu_r = torch.matmul(cond.to(dtype=eff_imag.dtype), eff_imag)
        scale = float(self.cfg.style_scale)
        if scale > 0.0:
            return 0.5 * (1.0 + torch.tanh((d - mu_r) / scale))
        mid = 0.5 * (mu_d + mu_r)
        half_gap = torch.clamp(0.5 * (mu_d - mu_r), min=SCORE_FLOOR)
        return 0.5 * (1.0 + torch.tanh((d - mid) / half_gap))

    def style_reward(self, windows: torch.Tensor, cond: torch.Tensor, *, update_imag_mu: bool = False) -> torch.Tensor:
        """Differentiable style reward in ``(0, 1)`` for windows ``(..., frames, 76)``."""
        with _freeze_params(self.disc):
            d = self.disc(windows, cond)
            if update_imag_mu:
                self._update_imag_mu(d, cond)
            return self.style_from_scores(d, cond, use_imag=update_imag_mu)

    def update_step(
        self,
        robot_windows: torch.Tensor,
        weights: torch.Tensor,
        cond: torch.Tensor,
    ) -> dict[str, float]:
        """Run one exact InstantAMP WGAN-GP critic step on a freshly sampled batch ``(B, frames, 76)``."""
        bs = robot_windows.shape[0]
        if bs < 8 or float(weights.sum()) < 1.0:
            return {"amp_loss": 0.0, "amp_gp": 0.0, "amp_d_demo": 0.0, "amp_d_robot": 0.0, "amp_usable": 0.0}

        self.disc.train()
        rob = robot_windows.detach()
        wt = weights.detach().float()
        c = cond.detach().float()
        w_sum = wt.sum().clamp(min=1.0)

        mode_ids = torch.multinomial(c.clamp(min=0.0) + 1e-8, 1).squeeze(-1)
        demo = self.dataset.sample_by_mode(mode_ids)

        xd = self.disc.norm(demo).detach()
        xr = self.disc.norm(rob).detach()

        d_demo_all = self.disc.forward_normalized(xd.reshape(bs, -1), c)
        d_robot_all = self.disc.forward_normalized(xr.reshape(bs, -1), c)
        d_demo = (wt * d_demo_all).sum() / w_sum
        drift_term = (wt * d_demo_all.pow(2)).sum() / w_sum
        d_robot = (wt * d_robot_all).sum() / w_sum

        eps = torch.rand(bs, 1, 1, device=self.device)
        xh = (eps * xd + (1.0 - eps) * xr).reshape(bs, -1).detach().requires_grad_(True)
        d_hat = self.disc.forward_normalized(xh, c)
        grad = torch.autograd.grad(
            outputs=d_hat.sum(),
            inputs=xh,
            create_graph=True,
            retain_graph=True,
        )[0]
        grad_norm = torch.sqrt(grad.pow(2).sum(dim=-1) + 1e-12)
        gp = self.cfg.gp_weight * (wt * (grad_norm - 1.0).pow(2)).sum() / w_sum

        loss = d_robot - d_demo + self.cfg.drift * drift_term + gp

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
        self.opt.step()

        # InstantAMP updates normalizer ONLY on valid robot frames
        self.disc.norm.update(rob, weights=wt.unsqueeze(-1).expand(-1, rob.shape[1]))

        with torch.no_grad():
            if float(wt.sum()) > 0.0:
                now = torch.stack((d_demo, d_robot))
                if float(self.disc.mu[0]) == 0.0 and float(self.disc.mu[1]) == 0.0:
                    self.disc.mu.copy_(now)
                else:
                    self.disc.mu.mul_(EMA).add_(now * (1.0 - EMA))
                cw = wt.unsqueeze(-1) * c
                cw_sum = cw.sum(dim=0)
                valid_m = cw_sum >= 1.0
                if valid_m.any():
                    denom = cw_sum.clamp(min=1.0)
                    md = (cw * d_demo_all.unsqueeze(-1)).sum(dim=0) / denom
                    mr = (cw * d_robot_all.unsqueeze(-1)).sum(dim=0) / denom
                    now_m = torch.stack((md, mr), dim=-1)
                    first_m = valid_m & (~self.disc.mu_mode_init)
                    upd_m = valid_m & self.disc.mu_mode_init
                    if first_m.any():
                        self.disc.mu_mode[first_m] = now_m[first_m]
                        self.disc.mu_mode_init[first_m] = True
                    if upd_m.any():
                        self.disc.mu_mode[upd_m] = self.disc.mu_mode[upd_m] * EMA + now_m[upd_m] * (1.0 - EMA)

        return {
            "amp_loss": float(loss.detach()),
            "amp_gp": float(gp.detach()),
            "amp_d_demo": float(d_demo.detach()),
            "amp_d_robot": float(d_robot.detach()),
            "amp_usable": float(wt.mean()),
        }

    def state_dict(self) -> dict:
        return {"disc": self.disc.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.disc.load_state_dict(state["disc"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
