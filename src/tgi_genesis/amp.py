"""Differentiable Adversarial Motion Priors (AMP) discriminator and trainer for TGI."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .amp_data import AMP_OBS_DIM, AMPMotionDataset


@dataclass
class AMPConfig:
    enabled: bool = False
    dataset_path: str = "data/amp_g1_locomotion.npz"
    hidden: tuple[int, ...] = (256, 256)
    w_style: float = 3.0
    style_r_scale: float = 1.0
    lr: float = 5e-5
    weight_decay: float = 1e-4
    gp_weight: float = 5.0
    batch_size: int = 2048
    steps: int = 1
    grad_through_disc: bool = False
    warmup_iters: int = 300


class RunningObsNorm(nn.Module):
    """Exponential / Welford running normalizer for AMP observations (clamped for OOD safety)."""

    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-5):
        super().__init__()
        self.clip = float(clip)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, self.mean.shape[0]).float()
        if flat.shape[0] < 2:
            return
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False)
        b_count = float(flat.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + (delta**2) * self.count * b_count / tot
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp(min=self.eps))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class AMPDiscriminator(nn.Module):
    """Smooth SiLU discriminator taking normalized transition pairs ``(o_t, o_{t+1})``."""

    def __init__(self, obs_dim: int = AMP_OBS_DIM, hidden_dims: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.norm = RunningObsNorm(obs_dim)
        layers: list[nn.Module] = []
        in_dim = 2 * obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.SiLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.net(x_norm).squeeze(-1)

    def forward(self, o_t: torch.Tensor, o_next: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.norm(o_t), self.norm(o_next)), dim=-1)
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
    """Manages AMP expert dataset, discriminator updates with R1 GP, and differentiable style rewards."""

    def __init__(self, cfg: AMPConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.dataset = AMPMotionDataset(cfg.dataset_path, device)
        self.disc = AMPDiscriminator(AMP_OBS_DIM, tuple(cfg.hidden)).to(device)
        # Seed normalizer with expert dataset statistics right away so early iterations are well-scaled
        self.disc.norm.update(self.dataset.obs_t)
        self.opt = torch.optim.AdamW(self.disc.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def style_reward(self, o_t: torch.Tensor, o_next: torch.Tensor) -> torch.Tensor:
        """Compute classic AMP quadratic style reward ``w_style * clamp(1 - 0.25 * (s * D - 1)^2, min=0)``."""
        scale = float(self.cfg.style_r_scale)
        if self.cfg.grad_through_disc:
            with _freeze_params(self.disc):
                logits = self.disc(o_t, o_next)
                r = torch.clamp(1.0 - 0.25 * (scale * logits - 1.0) ** 2, min=0.0)
                return self.cfg.w_style * r
        with torch.no_grad():
            logits = self.disc(o_t, o_next)
            r = torch.clamp(1.0 - 0.25 * (scale * logits - 1.0) ** 2, min=0.0)
            return self.cfg.w_style * r

    def update(self, fake_o_t: torch.Tensor, fake_o_next: torch.Tensor) -> dict[str, float]:
        """Update LSGAN discriminator on real expert transitions vs simulator buffer transitions with R1 GP."""
        n_fake = fake_o_t.shape[0]
        if n_fake < 8:
            return {"amp_loss": 0.0, "amp_gp": 0.0, "amp_acc_real": 0.5, "amp_acc_fake": 0.5}

        bs = min(self.cfg.batch_size, n_fake)
        self.disc.train()
        tot_loss = tot_gp = tot_acc_r = tot_acc_f = tot_d_r = tot_d_f = 0.0

        for _ in range(self.cfg.steps):
            real_t, real_n = self.dataset.sample(bs)
            idx = torch.randint(0, n_fake, (bs,), device=self.device)
            pol_t, pol_n = fake_o_t[idx].detach(), fake_o_next[idx].detach()

            self.disc.norm.update(torch.cat((real_t, pol_t), dim=0))

            real_x = torch.cat((self.disc.norm(real_t), self.disc.norm(real_n)), dim=-1).detach().requires_grad_(True)
            fake_x = torch.cat((self.disc.norm(pol_t), self.disc.norm(pol_n)), dim=-1).detach()

            d_real = self.disc.forward_normalized(real_x)
            d_fake = self.disc.forward_normalized(fake_x)

            # LSGAN loss anchors d_real near +1 and d_fake near -1 (prevents unbounded logit saturation)
            ls_real = F.mse_loss(d_real, torch.ones_like(d_real))
            ls_fake = F.mse_loss(d_fake, -torch.ones_like(d_fake))

            # R1 gradient penalty on real expert manifold -> keeps D Lipschitz-smooth for BPTT
            grad_real = torch.autograd.grad(
                outputs=d_real.sum(),
                inputs=real_x,
                create_graph=True,
                retain_graph=True,
            )[0]
            r1_gp = 0.5 * grad_real.pow(2).sum(dim=-1).mean()
            loss = 0.5 * (ls_real + ls_fake) + self.cfg.gp_weight * r1_gp

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.disc.parameters(), 10.0)
            self.opt.step()

            tot_loss += float(loss.detach())
            tot_gp += float(r1_gp.detach())
            tot_acc_r += float((d_real.detach() > 0.0).float().mean())
            tot_acc_f += float((d_fake.detach() < 0.0).float().mean())
            tot_d_r += float(d_real.detach().mean())
            tot_d_f += float(d_fake.detach().mean())

        s = float(self.cfg.steps)
        return {
            "amp_loss": tot_loss / s,
            "amp_gp": tot_gp / s,
            "amp_acc_real": tot_acc_r / s,
            "amp_acc_fake": tot_acc_f / s,
            "amp_d_real": tot_d_r / s,
            "amp_d_fake": tot_d_f / s,
        }

    def state_dict(self) -> dict:
        return {"disc": self.disc.state_dict(), "opt": self.opt.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.disc.load_state_dict(state["disc"])
        if "opt" in state:
            self.opt.load_state_dict(state["opt"])
