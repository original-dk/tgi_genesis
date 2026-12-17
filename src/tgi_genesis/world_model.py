"""Lightweight InstantAMP semi-implicit structured MLP world model (3x512, DRIFT_W=0.625)."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .common import RunningNorm, mlp, run_mlp
from .g1 import CONTROL_DT, NUM_FEET, NUM_JOINTS, XI_NORM_DIM
from .mdp import INV_DIM, invariant_features
from .rotations import mm3, mv3, so3_exp, so3_log, yaw_mat

DYN_OUT_DIM = 3 + 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # 70
DRIFT_W = 0.625  # (n + 1) / (2 n) for n = 4 semi-implicit physics substeps (InstantAMP/XSoma)


class WorldModel(nn.Module):
    """Semi-implicit structured MLP: s_{t+1} = integrate(s_t, f(x)) + foot contact logits (72 dims total)."""

    def __init__(
        self,
        terrain_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 512, 512),
        *,
        column_dim: int = 0,
    ):
        super().__init__()
        self.base_input_dim = INV_DIM + terrain_dim + 2 * NUM_JOINTS + XI_NORM_DIM
        self.column_dim = int(column_dim)
        self.input_dim = self.base_input_dim + self.column_dim
        self.network = mlp(
            self.input_dim, list(hidden_dims), DYN_OUT_DIM + NUM_FEET, activation=nn.SiLU, layer_norm=True
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.input_normalizer = RunningNorm(self.base_input_dim)
        self.output_normalizer = RunningNorm(DYN_OUT_DIM, epsilon=1e-4)
        self.increment_normalizer = RunningNorm(DYN_OUT_DIM, epsilon=1e-4)

    def load_compatible_state_dict(self, saved: dict[str, torch.Tensor]) -> bool:
        """Load exact weights or zero-expand first layer when adding FootColumnField inputs."""
        first = "network.0.weight"
        if self.column_dim and saved[first].shape[1] == self.base_input_dim:
            expanded = dict(saved)
            expanded[first] = F.pad(saved[first], (0, self.column_dim))
            self.load_state_dict(expanded)
            return True
        self.load_state_dict(saved)
        return False

    def inputs(
        self,
        state: tuple[torch.Tensor, ...],
        terrain_features: torch.Tensor,
        joint_target: torch.Tensor,
        prev_joint_target: torch.Tensor,
        normalized_xi: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            (invariant_features(state), terrain_features, joint_target, prev_joint_target, normalized_xi),
            dim=-1,
        )

    @staticmethod
    def _drift(
        state: tuple[torch.Tensor, ...],
        v1: torch.Tensor,
        w1: torch.Tensor,
        qd1: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, r_mat, v, w, _, qd = state
        a, b = dt * (1.0 - DRIFT_W), dt * DRIFT_W
        return (
            mv3(yaw_mat(r_mat).transpose(-1, -2), a * v + b * v1),
            mv3(r_mat.transpose(-1, -2), a * w + b * w1),
            a * qd + b * qd1,
        )

    @staticmethod
    def increments(state: tuple[torch.Tensor, ...], next_state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p, r_mat, v, w, q, qd = state
        p1, r1, v1, w1, q1, qd1 = next_state
        heading_rot = yaw_mat(r_mat)
        world_to_base = r_mat.transpose(-1, -2)
        return torch.cat(
            (
                mv3(heading_rot.transpose(-1, -2), p1 - p),
                so3_log(mm3(world_to_base, r1)),
                mv3(world_to_base, v1 - v),
                mv3(world_to_base, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            dim=-1,
        )

    @classmethod
    def targets(
        cls,
        state: tuple[torch.Tensor, ...],
        next_state: tuple[torch.Tensor, ...],
        dt: float = CONTROL_DT,
    ) -> torch.Tensor:
        """Network target: increments minus semi-implicit velocity drift of (v1, w1, qd1)."""
        inc = cls.increments(state, next_state)
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, NUM_JOINTS, NUM_JOINTS), dim=-1)
        gp, gth, gq = cls._drift(state, next_state[2], next_state[3], next_state[5], dt)
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), dim=-1)

    @classmethod
    def integrate(
        cls,
        state: tuple[torch.Tensor, ...],
        deltas: torch.Tensor,
        dt: float = CONTROL_DT,
    ) -> tuple[torch.Tensor, ...]:
        """Advance velocities first, then integrate pose & joints with semi-implicit drift + correction."""
        p, r_mat, v, w, q, qd = state
        dp, dth, dv, dw, dq, dqd = deltas.split((3, 3, 3, 3, NUM_JOINTS, NUM_JOINTS), dim=-1)
        v1 = v + mv3(r_mat, dv)
        w1 = w + mv3(r_mat, dw)
        qd1 = qd + dqd
        gp, gth, gq = cls._drift(state, v1, w1, qd1, dt)
        return (
            p + mv3(yaw_mat(r_mat), dp + gp),
            mm3(r_mat, so3_exp(dth + gth)),
            v1,
            w1,
            q + dq + gq,
            qd1,
        )

    def step(
        self,
        state: tuple[torch.Tensor, ...],
        terrain_features: torch.Tensor,
        joint_target: torch.Tensor,
        prev_joint_target: torch.Tensor,
        normalized_xi: torch.Tensor,
        dt: float = CONTROL_DT,
        column_features: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        x = self.input_normalizer(
            self.inputs(state, terrain_features, joint_target, prev_joint_target, normalized_xi)
        )
        if self.column_dim:
            assert column_features is not None
            x = torch.cat((x, column_features.to(x.dtype)), dim=-1)
        raw = run_mlp(self.network, x)
        deltas = raw[..., :DYN_OUT_DIM] * self.output_normalizer.std() + self.output_normalizer.mean
        return self.integrate(state, deltas, dt), raw[..., DYN_OUT_DIM:]

    @staticmethod
    def state_error(predicted_state: tuple[torch.Tensor, ...], state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p, r_mat, v, w, q, qd = state
        ph, rh, vh, wh, qh, qdh = predicted_state
        heading_rot = yaw_mat(r_mat)
        world_to_base = r_mat.transpose(-1, -2)
        return torch.cat(
            (
                mv3(heading_rot.transpose(-1, -2), ph - p),
                so3_log(mm3(world_to_base, rh)),
                mv3(world_to_base, vh - v),
                mv3(world_to_base, wh - w),
                qh - q,
                qdh - qd,
            ),
            dim=-1,
        )
