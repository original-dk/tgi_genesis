"""Semi-implicit InstantAMP and contact-impulse world models."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from . import common
from .common import RunningNorm, mlp, run_mlp
from .g1 import CONTROL_DT, NUM_FEET, NUM_JOINTS, SOLE_HALF, XI_NORM_DIM
from .mdp import INV_DIM, invariant_features
from .rotations import mm3, mv3, so3_exp, so3_log, yaw_mat

DYN_OUT_DIM = 3 + 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # 70
DRIFT_W = 0.625  # (n + 1) / (2 n) for n = 4 semi-implicit physics substeps (InstantAMP/XSoma)


class _WorldModelBase(nn.Module):
    def __init__(
        self,
        terrain_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        output_dim: int,
        *,
        column_dim: int = 0,
    ):
        super().__init__()
        self.base_input_dim = INV_DIM + terrain_dim + 2 * NUM_JOINTS + XI_NORM_DIM
        self.column_dim = int(column_dim)
        self.input_dim = self.base_input_dim + self.column_dim
        self.network = mlp(
            self.input_dim, list(hidden_dims), output_dim, activation=nn.SiLU, layer_norm=True
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.input_normalizer = RunningNorm(self.base_input_dim)
        self.output_normalizer = RunningNorm(DYN_OUT_DIM, epsilon=1e-4)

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


class WorldModel(_WorldModelBase):
    """Semi-implicit structured MLP with two foot contact logits."""

    def __init__(
        self,
        terrain_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 512, 512),
        *,
        column_dim: int = 0,
    ):
        super().__init__(terrain_dim, hidden_dims, DYN_OUT_DIM + NUM_FEET, column_dim=column_dim)
        self.increment_normalizer = RunningNorm(DYN_OUT_DIM, epsilon=1e-4)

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


class ImpulseWorldModel(_WorldModelBase):
    """Contact-impulse world model for G1 soles.

    Next state is free motion plus contact-wrench impulse through the exact contact Jacobian:

        s_{t+1} = s_t + f(x) + B(x) J(s_t)^T W,   W_b = (F_b, M_b) for each sole b.

    The gap ``phi_b`` between each sole and the highest terrain under it gates load probability
    (no force off the ground), the surface normal sets the normal force direction, tangential force
    stays inside the friction cone, and sole moments keep the CoP inside the sole rectangle.
    """

    GATE_EPS = 0.04
    GATE_TAU = 0.01
    F0 = 100.0
    MU = 1.0
    MU_Z = 0.02
    Q_SCALE = (350.0, 100.0, 50.0)

    def __init__(
        self,
        terrain_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        joint_mask: torch.Tensor,
        sole_half: tuple[float, float] = SOLE_HALF,
        *,
        column_dim: int = 0,
    ):
        self.num_bodies = joint_mask.shape[0]
        self.num_gen = 6 + joint_mask.shape[1]
        self.params_per_sole = 7  # load logit, magnitude, tangential(2), moment(3)
        self.peak_dim = self.num_bodies
        self.wall_dim = 4 * self.num_bodies if column_dim else 0
        self.top_dim = self.num_bodies if column_dim else 0
        self.base_out = DYN_OUT_DIM + self.params_per_sole * self.num_bodies + DYN_OUT_DIM * self.num_gen
        super().__init__(terrain_dim, hidden_dims, self.base_out + self.wall_dim + self.top_dim, column_dim=column_dim)
        # Separate 2-output linear head keeps network[-1].out_features == 2544 (16-aligned for BF16 Tensor Cores).
        self.peak_head = nn.Linear(hidden_dims[-1], self.peak_dim)
        nn.init.zeros_(self.peak_head.weight)
        nn.init.constant_(self.peak_head.bias, -2.0)
        self.register_buffer("joint_mask", joint_mask.float())
        self.register_buffer("moment_arm", torch.tensor((sole_half[1], sole_half[0], self.MU_Z)))

    @classmethod
    def targets(cls, state, next_state, dt: float = CONTROL_DT):
        # m05 learns the entire increment, including drift.
        return cls.increments(state, next_state)

    def integrate(self, state: tuple[torch.Tensor, ...], increments: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p, r_mat, v, w, q, qd = state
        heading_rot = yaw_mat(r_mat)
        dp, dth, dv, dw, dq, dqd = increments.split((3, 3, 3, 3, NUM_JOINTS, NUM_JOINTS), dim=-1)
        return (
            p + mv3(heading_rot, dp),
            mm3(r_mat, so3_exp(dth)),
            v + mv3(r_mat, dv),
            w + mv3(r_mat, dw),
            q + dq,
            qd + dqd,
        )

    def load_compatible_state_dict(self, saved: dict[str, torch.Tensor]) -> bool:
        """Expand legacy WMs (missing column/wall or plank-top heads). Preserve all old row offsets."""
        first = "network.0.weight"
        last = f"network.{len(self.network) - 1}"
        weight, bias = last + ".weight", last + ".bias"
        if not self.column_dim or (
            saved[first].shape == self.network[0].weight.shape
            and saved[weight].shape == self.network[-1].weight.shape
        ):
            self.load_state_dict(saved)
            return False
        expanded = dict(saved)
        if saved[first].shape[1] == self.input_dim and saved[weight].shape[0] == self.base_out + self.wall_dim:
            # Column+wall checkpoint predating the plank-top contact head: append zero-weight top logits.
            expanded[weight] = F.pad(saved[weight], (0, 0, 0, self.top_dim))
            expanded[bias] = F.pad(saved[bias], (0, self.top_dim))
            expanded[bias][self.base_out + self.wall_dim :] = -2.0
            self.load_state_dict(expanded)
            return True
        if saved[first].shape[1] != self.base_input_dim or saved[weight].shape[0] != self.base_out:
            raise ValueError("Incompatible checkpoint for column contact WM")
        expanded[first] = F.pad(saved[first], (0, self.column_dim))
        expanded[weight] = F.pad(saved[weight], (0, 0, 0, self.wall_dim + self.top_dim))
        expanded[bias] = F.pad(saved[bias], (0, self.wall_dim + self.top_dim))
        # Initially add little wall load or plank-top bias to a trained model, leaving both gates trainable.
        expanded[bias][self.base_out : self.base_out + self.wall_dim : 4] = -4.0
        expanded[bias][self.base_out + self.wall_dim :] = -2.0
        self.load_state_dict(expanded)
        return True

    def _wall_force(self, raw, geo):
        """Friction spans the horizontal wall tangent and the vertical axis."""
        y = raw.unflatten(-1, (self.num_bodies, 4))
        n = geo["wall_n"]
        nx, ny, _ = n.unbind(-1)
        gate = torch.sigmoid((self.GATE_EPS - geo["wall_phi"]) / self.GATE_TAU)
        prob = gate * torch.sigmoid(y[..., 0]) * (nx.abs() + ny.abs())
        load = prob * nn.functional.softplus(y[..., 1]) * self.F0
        u, v = y[..., 2], y[..., 3]
        tangent = torch.stack((-ny * u, nx * u, v), -1)
        norm = torch.sqrt(u.square() + v.square() + 1e-8)
        force = load[..., None] * (n + (self.MU * torch.tanh(norm) / norm)[..., None] * tangent)
        return prob, force

    def step_full(
        self,
        state: tuple[torch.Tensor, ...],
        terrain_features: torch.Tensor,
        joint_target: torch.Tensor,
        prev_joint_target: torch.Tensor,
        normalized_xi: torch.Tensor,
        geo: dict[str, torch.Tensor],
        *,
        return_ground: bool = False,
        return_wall: bool = False,
        return_plank_top: bool = False,
        return_peak: bool = False,
        flat: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], ...]:
        """Returns (next_state, foot_contact_logits, world_contact_forces, load_probabilities[, wall_prob[, plank_top_prob[, force_peaks]]]).

        ``foot_contact_logits`` models total 3D foot contact (ground support OR wall impact) for WM BCE
        supervision against Genesis ``c1``. Pass ``return_ground=True`` to receive pure ground-support
        probability ``p_ground`` as the fourth output so wall kicks do not masquerade as stance.
        """
        p, r_mat = state[0], state[1]
        heading_rot = yaw_mat(r_mat)
        inputs = self.input_normalizer(
            self.inputs(state, terrain_features, joint_target, prev_joint_target, normalized_xi)
        )
        if self.column_dim:
            # Already scaled to [-1, 1]. Keep legacy running statistics and critic inputs unchanged.
            normals = geo["column_n"].flatten(-3, -2) @ heading_rot
            inputs = torch.cat((inputs, geo["column_d"].flatten(-2), normals.flatten(-2)), -1)
        if common.AMP_DTYPE is not None and inputs.device.type == "cuda":
            with torch.autocast("cuda", dtype=common.AMP_DTYPE):
                h = inputs
                for i in range(len(self.network) - 1):
                    h = self.network[i](h)
                raw = self.network[-1](h).float()
                y_peak = self.peak_head(h).float() if return_peak else None
        else:
            h = inputs
            for i in range(len(self.network) - 1):
                h = self.network[i](h)
            raw = self.network[-1](h)
            y_peak = self.peak_head(h) if return_peak else None
        y_free = raw[..., :DYN_OUT_DIM]
        c_end = DYN_OUT_DIM + self.params_per_sole * self.num_bodies
        yc = raw[..., DYN_OUT_DIM:c_end].unflatten(-1, (self.num_bodies, self.params_per_sole))
        inv_inertia = raw[..., c_end : self.base_out].unflatten(-1, (DYN_OUT_DIM, self.num_gen))

        phi, normal, contact_pt = geo["phi"], geo["n"], geo["x"]
        gate = torch.sigmoid((self.GATE_EPS - phi) / self.GATE_TAU)
        p_ground = gate * torch.sigmoid(yc[..., 0])
        lam = p_ground * nn.functional.softplus(yc[..., 1]) * self.F0

        tan_local = F.pad(yc[..., 2:4], (0, 1))
        tan_world = (heading_rot.unsqueeze(-3) @ tan_local.unsqueeze(-1)).squeeze(-1)
        tan_perp = tan_world - (tan_world * normal).sum(-1, keepdim=True) * normal
        tan_norm = torch.sqrt((tan_perp**2).sum(-1, keepdim=True) + 1e-8)
        forces_w = lam.unsqueeze(-1) * (normal + self.MU * torch.tanh(tan_norm) * tan_perp / tan_norm)

        moments_local = lam.unsqueeze(-1) * self.moment_arm * torch.tanh(yc[..., 4:7])
        moments_w = (geo["foot_R"] @ moments_local.unsqueeze(-1)).squeeze(-1)
        p_load = p_ground
        wall_prob = torch.zeros_like(p_ground)
        plank_top_prob = torch.zeros_like(p_ground)
        if self.column_dim and not flat:
            wall_end = self.base_out + self.wall_dim
            wall_prob, wall_force = self._wall_force(raw[..., self.base_out:wall_end], geo)
            p_load = p_ground + (1 - p_ground) * wall_prob
            # Shift the wall wrench to the foot site before applying the existing Jacobian.
            moments_w = moments_w + torch.cross(geo["wall_x"] - contact_pt, wall_force, dim=-1)
            forces_w = forces_w + wall_force
            top_gate = torch.where(
                geo["top_present"],
                torch.sigmoid((self.GATE_EPS - geo["top_phi"]) / self.GATE_TAU),
                torch.zeros_like(p_ground),
            )
            # Detach p_ground so plank-top BCE never perturbs ground-support physics and policy BPTT
            # flows cleanly through top_gate (3D Z+XY escape) and the supervised plank-top logit.
            plank_top_prob = top_gate * p_ground.detach() * torch.sigmoid(raw[..., wall_end:])

        # Generalized contact wrench J^T W: base force & moment in base frame, joint torques
        base_force_w = forces_w.sum(-2)
        base_moment_w = (torch.cross(contact_pt - p.unsqueeze(-2), forces_w, dim=-1) + moments_w).sum(-2)
        lever = contact_pt.unsqueeze(-2) - geo["org"].unsqueeze(-3)  # (..., nb, nj, 3)
        joint_mom = torch.cross(lever, forces_w.unsqueeze(-2).expand_as(lever), dim=-1) + moments_w.unsqueeze(-2)
        joint_tau = ((geo["ax"].unsqueeze(-3) * joint_mom).sum(-1) * self.joint_mask).sum(-2)

        world_to_base = r_mat.transpose(-1, -2)
        f_scale, m_scale, t_scale = self.Q_SCALE
        gen_wrench = torch.cat(
            (
                mv3(world_to_base, base_force_w) / f_scale,
                mv3(world_to_base, base_moment_w) / m_scale,
                joint_tau / t_scale,
            ),
            dim=-1,
        )

        y_dyn = y_free + (inv_inertia @ gen_wrench.unsqueeze(-1)).squeeze(-1)
        increments = y_dyn * self.output_normalizer.std() + self.output_normalizer.mean
        next_state = self.integrate(state, increments)

        # Per-foot substep peak force excess above the 20 ms mean force norm.
        # Detach the mean-force and load-probability bases while training WM parameters so peak supervision
        # never perturbs 20 ms impulse dynamics; keep full gradients during frozen-WM policy BPTT.
        force_peaks = None
        if return_peak:
            assert y_peak is not None
            if self.peak_head.weight.requires_grad:
                f_base = torch.sqrt((forces_w.detach() ** 2).sum(-1) + 1e-12)
                p_base = p_load.detach()
            else:
                f_base = torch.sqrt((forces_w**2).sum(-1) + 1e-12)
                p_base = p_load
            force_peaks = f_base + p_base * nn.functional.softplus(y_peak) * self.F0

        p_clamped = p_load.clamp(1e-5, 1.0 - 1e-5)
        contact_logits = torch.log(p_clamped) - torch.log1p(-p_clamped)
        p_out = p_ground if return_ground else p_load
        out: list[torch.Tensor | tuple[torch.Tensor, ...]] = [next_state, contact_logits, forces_w, p_out]
        if return_wall:
            out.append(wall_prob)
        if return_plank_top:
            out.append(plank_top_prob)
        if return_peak:
            out.append(force_peaks)
        return tuple(out)
