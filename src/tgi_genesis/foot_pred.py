"""Continually trained Foothold Prediction Model (FPM) and replay-buffer foothold label extractor.

For a foot in stance, the label is the touchdown *after* its next lift-off; for a foot in swing,
its upcoming touchdown, expressed as (x, y) in the pelvis frame.
"""

from __future__ import annotations

import torch
from torch import nn

from .common import RunningNorm, mlp
from .g1 import SYSTEM_STATE_DIM
from .kinematics import G1Kinematics
from .mdp import unflatten_state


class FootholdPredictor(nn.Module):
    """MLP mapping 70-dim system_state -> (2, 2) next footholds (x, y) in pelvis frame."""

    def __init__(self, input_dim: int = SYSTEM_STATE_DIM, hidden_dims: tuple[int, ...] | list[int] = (128, 128)):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.network = mlp(input_dim, list(hidden_dims), 4, activation=nn.ELU)
        self.norm = RunningNorm(input_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(self.norm(state)).view(*state.shape[:-1], 2, 2)


@torch.no_grad()
def foothold_labels(
    buffer,
    kinematics: G1Kinematics,
    chunk: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (T, N, 2, 2) next-touchdown labels in pelvis frame, (T, N) validity mask, and row stamps."""
    size, num_envs, device = buffer.size, buffer.num_envs, buffer.device
    rows = buffer._row(torch.arange(size, device=device))
    s1 = buffer.data["s1"][rows]
    contact_key = "g1" if "g1" in buffer.data else "c1"
    c1 = buffer.data[contact_key][rows] > 0.5
    done = buffer.data["done"][rows]

    foot_pos = torch.empty(size, num_envs, 2, 3, device=device)
    for start in range(0, size, chunk):
        state_chunk = unflatten_state(s1[start : start + chunk])
        foot_pos[start : start + chunk] = kinematics.forward(*state_chunk)[0]

    latch_next = torch.zeros(num_envs, 2, 3, device=device)
    latch_future = torch.zeros(num_envs, 2, 3, device=device)
    ok_next = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    ok_future = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    was_air = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)

    labels_w = torch.empty(size, num_envs, 2, 3, device=device)
    valid = torch.empty(size, num_envs, 2, dtype=torch.bool, device=device)

    for t in range(size - 1, -1, -1):
        reset = done[t].unsqueeze(-1).expand(num_envs, 2)
        ok_next &= ~reset
        ok_future &= ~reset
        was_air &= ~reset
        contact = c1[t]
        lift = contact & was_air
        latch_future = torch.where(lift.unsqueeze(-1), latch_next, latch_future)
        ok_future = torch.where(lift, ok_next, ok_future)
        latch_next = torch.where(contact.unsqueeze(-1), foot_pos[t], latch_next)
        ok_next = ok_next | contact
        labels_w[t] = torch.where(contact.unsqueeze(-1), latch_future, latch_next)
        valid[t] = torch.where(contact, ok_future, ok_next)
        was_air = ~contact

    base_pos_w, base_rot_mat_w = unflatten_state(s1)[:2]
    rel = labels_w - base_pos_w.unsqueeze(-2)
    labels_root_xy = (base_rot_mat_w.transpose(-1, -2).unsqueeze(-3) @ rel.unsqueeze(-1)).squeeze(-1)[..., :2]

    label_rows = torch.zeros(buffer.capacity, num_envs, 2, 2, device=device)
    valid_rows = torch.zeros(buffer.capacity, num_envs, dtype=torch.bool, device=device)
    label_rows[rows] = labels_root_xy
    valid_rows[rows] = valid.all(-1)
    return label_rows, valid_rows, buffer.row_stamp.clone()


class FPMTrainer:
    """Continual Huber-loss trainer for the Foothold Prediction Model."""

    def __init__(self, model: FootholdPredictor, lr: float = 1e-3, huber_delta: float = 0.01):
        self.model = model
        fused = next(model.parameters()).is_cuda
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=fused)
        self.delta = huber_delta
        self.labels: torch.Tensor | None = None
        self.valid: torch.Tensor | None = None
        self.stamp: torch.Tensor | None = None
        self.cand_prev: torch.Tensor | None = None
        self.cand_env: torch.Tensor | None = None
        self.num_candidates = 0

    def refresh_labels(self, buffer, kinematics: G1Kinematics) -> None:
        self.labels, self.valid, self.stamp = foothold_labels(buffer, kinematics)
        ages = torch.arange(buffer.size - 1, device=buffer.device)
        prev_rows = buffer._row(ages)
        next_rows = buffer._row(ages + 1)
        ok = self.valid[prev_rows] & (buffer.data["ep_step"][next_rows] > 0)
        age_idx, env_idx = ok.nonzero(as_tuple=True)
        self.cand_prev = prev_rows[age_idx]
        self.cand_env = env_idx
        self.num_candidates = int(env_idx.numel())

    def sample(self, buffer, mdp, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.cand_prev is not None and self.cand_env is not None and self.stamp is not None and self.labels is not None
        draw = torch.randint(0, self.num_candidates, (2 * batch_size,), device=buffer.device)
        prev = self.cand_prev[draw]
        env = self.cand_env[draw]
        fresh = buffer.row_stamp[prev] == self.stamp[prev]
        selected = torch.argsort((~fresh).to(torch.int8), stable=True)[:batch_size]
        prev = prev[selected]
        env = env[selected]
        weights = fresh[selected].float()
        row = (prev + 1) % buffer.capacity
        x = mdp.system_state(unflatten_state(buffer.data["s"][row, env]), buffer.data["cmd"][row, env])
        return x, self.labels[prev, env], weights

    def update(self, buffer, mdp, batch_size: int, steps: int = 2) -> torch.Tensor:
        loss = torch.zeros((), device=buffer.device)
        if not self.num_candidates:
            return loss
        for _ in range(steps):
            x, target, weights = self.sample(buffer, mdp, batch_size)
            self.model.norm.update(x)
            per_sample = nn.functional.huber_loss(
                self.model(x), target, reduction="none", delta=self.delta
            ).mean((-2, -1))
            loss = (per_sample * weights).sum() / weights.sum().clamp(min=1.0)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return loss.detach()
