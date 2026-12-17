"""Differentiable flat-ground InstantAMP MDP shared by simulator and imagination.

Preserves our full deployable perception (99-dim proprio + 102-dim foothold scan + 66-dim corridor scan),
while using exact InstantAMP 9-term rewards (no termination penalty, no rise/get-up), 76-dim AMP frame
features, and shared command sampling / heading-control / tick logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .g1 import (
    ACTION_CLIP,
    ANG_VEL_NOISE,
    ANG_VEL_SCALE,
    BOOTSTRAP_FOOTHOLDS,
    CORRIDOR_NOISE,
    CORRIDOR_POINTS,
    CORRIDOR_START,
    CORRIDOR_STEP,
    EXTRA_OBS_DIM,
    GRAV_NOISE,
    LIN_VEL_NOISE,
    NUM_JOINTS,
    PATCH_N,
    QPOS_NOISE,
    QVEL_NOISE,
    QVEL_SCALE,
    SCAN_NOISE,
    SCAN_OFFSET,
    SCAN_RES,
    SCAN_SIZE,
    XI_NORM_DIM,
    JointMap,
)
from .heightmap import HeightMap, TerrainFeatures
from .kinematics import G1Kinematics
from .rotations import mat_to_6d, mat_to_quat, mv3, quat_to_mat, yaw_mat

INV_DIM = 6 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # tilt(6) + v_b(3) + w_b(3) + q(29) + qd(29)
TURN_FRAME_DIM = 6  # cos/sin of foot yaw difference, world wz, turn target, heading-frame vx and vy


@dataclass
class RewardConfig:
    """Flat-locomotion rewards with optional tracking widths for in-place turns."""

    w_lin: float = 1.0
    std_lin: float = 0.5
    w_ang: float = 1.0
    std_ang: float = 0.75
    w_body_ang_vel_xy: float = 0.5
    w_joint_acc: float = -2.5e-7
    w_limits: float = -10.0
    w_action_rate: float = -0.01
    w_slip: float = -0.25
    w_self_collision: float = -0.1
    w_wrist_pose: float = 0.0
    term_angle: float = 0.7
    term_height: float = 0.3
    # Older checkpoints use the same tracking widths for every command.
    turn_std_lin: float | None = None
    turn_std_ang: float | None = None
    w_turn_progress: float = 0.0
    turn_progress_window: int = 30
    turn_progress_scale: float = 0.2
    turn_drift_weight: float = 0.0  # Old checkpoints retain their original score.
    turn_drift_deadzone: float = 0.01
    turn_drift_scale: float = 0.04
    turn_drift_full_wz: float = 0.30
    turn_drift_end_wz: float = 0.45

    def __post_init__(self):
        if not math.isfinite(self.w_turn_progress) or self.w_turn_progress < 0:
            raise ValueError("w_turn_progress must be finite and nonnegative")
        if not isinstance(self.turn_progress_window, int) or self.turn_progress_window < 2:
            raise ValueError("turn_progress_window must be an integer >= 2")
        if not math.isfinite(self.turn_progress_scale) or self.turn_progress_scale <= 0:
            raise ValueError("turn_progress_scale must be finite and positive")
        if not 0 <= self.turn_drift_weight <= 1:
            raise ValueError("turn_drift_weight must be in [0, 1]")
        if not math.isfinite(self.turn_drift_deadzone) or self.turn_drift_deadzone < 0:
            raise ValueError("turn_drift_deadzone must be finite and nonnegative")
        if not math.isfinite(self.turn_drift_scale) or self.turn_drift_scale <= 0:
            raise ValueError("turn_drift_scale must be finite and positive")
        if not 0 <= self.turn_drift_full_wz < self.turn_drift_end_wz < math.inf:
            raise ValueError("Expected 0 <= turn_drift_full_wz < turn_drift_end_wz < infinity")


def _is_in_place_turn(command: torch.Tensor) -> torch.Tensor:
    return (command[..., :2].norm(dim=-1) < 0.05) & (command[..., 2].abs() > 0.05)


def heading_velocity_xy(base_rot: torch.Tensor, world_velocity: torch.Tensor) -> torch.Tensor:
    """Rotate each velocity before averaging so sustained backing up cannot cancel during a turn."""
    return mv3(yaw_mat(base_rot).transpose(-1, -2), world_velocity)[..., :2]


def turn_frame(
    body_rot: torch.Tensor, wz: torch.Tensor, command: torch.Tensor, velocity_xy: torch.Tensor
) -> torch.Tensor:
    """Post-step foot headings and base motion paired with the command that produced them."""
    # Project each foot's forward axis onto the ground. Avoid angle wrap and atan2(0, 0).
    axes = torch.nn.functional.normalize(body_rot[..., 1:3, :2, 0].float(), dim=-1, eps=1e-6)
    left, right = axes.unbind(-2)
    cos = (left * right).sum(-1)
    sin = left[..., 1] * right[..., 0] - left[..., 0] * right[..., 1]
    target = torch.where(_is_in_place_turn(command), command[..., 2], 0.0)
    vx, vy = velocity_xy.unbind(-1)
    return torch.stack((cos, sin, wz, target.detach(), vx, vy), dim=-1)


class TurnProgress(NamedTuple):
    score: torch.Tensor
    valid: torch.Tensor
    raw: torch.Tensor
    drift_valid: torch.Tensor
    mean_xy: torch.Tensor
    speed: torch.Tensor
    penalty: torch.Tensor


def turn_progress_terms(frames: torch.Tensor, cfg: RewardConfig) -> TurnProgress:
    """Score each full window. Keep drift diagnostics available even for a zero-weight control."""
    if frames.ndim != 3 or frames.shape[-1] != TURN_FRAME_DIM:
        raise ValueError(f"Expected (time, batch, {TURN_FRAME_DIM}) turn frames")
    windows = frames.unfold(0, cfg.turn_progress_window, 1)
    cos, sin, wz, targets = windows[:, :, :4].unbind(2)
    target = targets[..., -1]
    # A zero target also marks padding, resets and commands outside in-place turns.
    valid = (target != 0) & (targets == target.unsqueeze(-1)).all(-1)
    variance = cos.var(-1, correction=0) + sin.var(-1, correction=0)
    scale = cfg.turn_progress_scale * target.abs().clamp(0.5, 1.5)
    swing = -torch.expm1(-variance / scale.square())
    mean_wz = wz.mean(-1)
    progress = (mean_wz * target.sign() / (0.8 * target.abs().clamp_min(0.1))).clamp(0, 1)
    tracking = torch.exp(-((mean_wz - target) / (0.5 * target.abs() + 0.1)).square())
    raw = torch.where(valid, progress * tracking * swing, 0.0)

    # Average vectors first: alternating weight shifts should cancel within the window.
    mean_xy = windows[:, :, 4:6].mean(-1)
    speed = mean_xy.norm(dim=-1)
    drift_valid = valid & (target.abs() < cfg.turn_drift_end_wz)
    span = cfg.turn_drift_end_wz - cfg.turn_drift_full_wz
    gate = (1.0 - (target.abs() - cfg.turn_drift_full_wz) / span).clamp(0, 1)
    excess_sq = ((speed - cfg.turn_drift_deadzone).relu() / cfg.turn_drift_scale).square()
    penalty = torch.where(drift_valid, gate * (excess_sq / (1.0 + excess_sq)), 0.0)
    score = raw * (1.0 - cfg.turn_drift_weight * penalty) if cfg.turn_drift_weight else raw
    return TurnProgress(score, valid, raw, drift_valid, mean_xy, speed, penalty)


def turn_progress_reward(frames: torch.Tensor, cfg: RewardConfig) -> tuple[torch.Tensor, torch.Tensor]:
    terms = turn_progress_terms(frames, cfg)
    return terms.score, terms.valid


def _tracking_variance(command: torch.Tensor, std: float, turn_std: float | None) -> torch.Tensor | float:
    if turn_std is None:
        return std**2
    return torch.where(_is_in_place_turn(command), turn_std**2, std**2)


@dataclass
class CommandConfig:
    """Velocity command distribution shared identically by Genesis collector and imagination."""

    lin_vel_x: tuple[float, float] = (-2.0, 2.0)
    lin_vel_y: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: tuple[float, float] = (-1.8, 1.8)
    heading_range: tuple[float, float] = (-math.pi / 2.0, math.pi / 2.0)
    resample_time: tuple[float, float] = (3.0, 8.0)
    rel_standing: float = 0.05
    rel_turning: float = 0.10
    rel_straight: float = 0.25
    rel_heading: float = 0.25
    heading_k: float = 1.0
    turn_min_wz: float = 0.2


def sample_cmd_state(n: int, device: str | torch.device, cfg: CommandConfig | None = None) -> torch.Tensor:
    """Draw ``(n, 8)`` command state: ``[raw_vx, raw_vy, raw_wz, heading, is_heading, is_standing, is_turning, time_left]``."""
    c = cfg or CommandConfig()
    vx = torch.empty(n, device=device).uniform_(c.lin_vel_x[0], c.lin_vel_x[1])
    vy = torch.empty(n, device=device).uniform_(c.lin_vel_y[0], c.lin_vel_y[1])
    wz = torch.empty(n, device=device).uniform_(c.ang_vel_z[0], c.ang_vel_z[1])
    heading = torch.empty(n, device=device).uniform_(c.heading_range[0], c.heading_range[1])
    is_heading = (torch.rand(n, device=device) <= c.rel_heading).float()
    u_mode = torch.rand(n, device=device)
    is_standing = (u_mode < c.rel_standing).float()
    is_turning = ((u_mode >= c.rel_standing) & (u_mode < c.rel_standing + c.rel_turning)).float()
    is_straight = (
        (u_mode >= c.rel_standing + c.rel_turning) & (u_mode < c.rel_standing + c.rel_turning + c.rel_straight)
    )
    # Explicit pure straight-line walking/jogging (vy=0, wz=0) to eliminate long-line yaw/lateral drift
    vy = torch.where(is_straight, torch.zeros_like(vy), vy)
    wz = torch.where(is_straight, torch.zeros_like(wz), wz)
    is_heading = torch.where(is_straight, torch.zeros_like(is_heading), is_heading)
    # Sample signed in-place turns independently of heading control and translational commands.
    wz_max = max(abs(c.ang_vel_z[0]), abs(c.ang_vel_z[1]), 0.25)
    turn_lo = min(c.turn_min_wz, wz_max)
    turn_sign = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    turn_wz = turn_sign * torch.empty(n, device=device).uniform_(turn_lo, wz_max)
    wz = torch.where(is_turning > 0.5, turn_wz, wz)
    time_left = torch.empty(n, device=device).uniform_(c.resample_time[0], c.resample_time[1])
    return torch.stack((vx, vy, wz, heading, is_heading, is_standing, is_turning, time_left), dim=-1)


def eval_command(cmd_state: torch.Tensor, base_rot_mat_w: torch.Tensor, cfg: CommandConfig | None = None) -> torch.Tensor:
    """Compute observed ``(..., 3)`` command ``[vx, vy, wz]`` from ``cmd_state`` and current pelvis rotation."""
    c = cfg or CommandConfig()
    yaw = torch.atan2(base_rot_mat_w[..., 1, 0], base_rot_mat_w[..., 0, 0])
    err = cmd_state[..., 3] - yaw
    err = torch.atan2(torch.sin(err), torch.cos(err))
    wz_hd = (c.heading_k * err).clamp(c.ang_vel_z[0], c.ang_vel_z[1])
    wz = torch.where(cmd_state[..., 4] > 0.5, wz_hd, cmd_state[..., 2])
    out = torch.stack((cmd_state[..., 0], cmd_state[..., 1], wz), dim=-1)
    turn_cmd = torch.stack(
        (torch.zeros_like(wz), torch.zeros_like(wz), cmd_state[..., 2]),
        dim=-1,
    )
    out = torch.where((cmd_state[..., 6] > 0.5).unsqueeze(-1), turn_cmd, out)
    return torch.where((cmd_state[..., 5] > 0.5).unsqueeze(-1), torch.zeros_like(out), out)


def tick_cmd_state(cmd_state: torch.Tensor, dt: float, cfg: CommandConfig | None = None) -> torch.Tensor:
    """Advance command timer by ``dt`` and resample expired rows (branchless on GPU)."""
    c = cfg or CommandConfig()
    next_t = cmd_state[..., 7] - dt
    updated = torch.cat((cmd_state[..., :7], next_t.unsqueeze(-1)), dim=-1)
    fresh = sample_cmd_state(cmd_state.shape[0], cmd_state.device, c)
    return torch.where((next_t <= 0.0).unsqueeze(-1), fresh, updated)


def tick_cmd_state_pre(cmd_state: torch.Tensor, fresh_cmd_state: torch.Tensor, dt: float) -> torch.Tensor:
    """Zero-RNG branchless tick using a pre-drawn ``fresh_cmd_state`` (exact whenever ``horizon * dt < resample_lo``)."""
    next_t = cmd_state[..., 7] - dt
    updated = torch.cat((cmd_state[..., :7], next_t.unsqueeze(-1)), dim=-1)
    return torch.where((next_t <= 0.0).unsqueeze(-1), fresh_cmd_state, updated)


def unflatten_state(flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        flat[..., 0:3],
        quat_to_mat(flat[..., 3:7]),
        flat[..., 7:10],
        flat[..., 10:13],
        flat[..., 13 : 13 + NUM_JOINTS],
        flat[..., 13 + NUM_JOINTS : 13 + 2 * NUM_JOINTS],
    )


def flatten_state(state: tuple[torch.Tensor, ...]) -> torch.Tensor:
    base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
    return torch.cat(
        (base_pos_w, mat_to_quat(base_rot_mat_w), base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel),
        dim=-1,
    )


def invariant_features(state: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Heading- and xy-position-invariant features: tilt (6D), body-frame velocities, joints."""
    _, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
    heading_rot = yaw_mat(base_rot_mat_w)
    world_to_base = base_rot_mat_w.transpose(-1, -2)
    return torch.cat(
        (
            mat_to_6d(heading_rot.transpose(-1, -2) @ base_rot_mat_w),
            mv3(world_to_base, base_lin_vel_w),
            mv3(world_to_base, base_ang_vel_w),
            joint_pos,
            joint_vel,
        ),
        dim=-1,
    )


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Dynamics-relevant context (9D); encoder bias xi[4:33] only affects observations."""
    extra = xi[..., 4 + NUM_JOINTS :]
    return torch.cat(
        (
            (xi[..., :1] - 0.75) / 0.45,
            xi[..., 1:4] / 0.03,
            extra[..., 0:1] / 0.15 - 1.0,
            extra[..., 1:2] / 0.075 - 1.0,
            (extra[..., 2:3] - 1.1) / 0.4,
            extra[..., 3:4] / 2.0 - 1.0,
            (extra[..., 4:5] - 1.0) / 2.0,
        ),
        dim=-1,
    )


def _uniform(tensor: torch.Tensor, half_width: float) -> torch.Tensor:
    return (2.0 * torch.rand_like(tensor) - 1.0) * half_width


def base_quantities(state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, _, _ = state
    world_to_base = base_rot_mat_w.transpose(-1, -2)
    lin_vel_b = mv3(world_to_base, base_lin_vel_w)
    ang_vel_b = mv3(world_to_base, base_ang_vel_w)
    projected_gravity = -base_rot_mat_w[..., 2, :]
    return lin_vel_b, ang_vel_b, projected_gravity


def policy_proprio(
    state: tuple[torch.Tensor, ...],
    last_action_isaac: torch.Tensor,
    command: torch.Tensor,
    default_q_isaac: torch.Tensor,
    jmap: JointMap,
    bias_mj: torch.Tensor | None = None,
    noise: bool = True,
) -> torch.Tensor:
    """99-dim proprioceptive policy observation in Isaac joint order."""
    joint_pos, joint_vel = state[4], state[5]
    lin_vel_b, ang_vel_b, projected_gravity = base_quantities(state)
    joint_pos_rel = jmap.to_isaac(joint_pos if bias_mj is None else joint_pos + bias_mj) - default_q_isaac
    joint_vel_isaac = jmap.to_isaac(joint_vel)
    if noise:
        lin_spike = (torch.rand_like(lin_vel_b[..., :1]) < 1e-4).float()
        ang_spike = (torch.rand_like(ang_vel_b[..., :1]) < 1e-4).float()
        lin_vel_b = lin_vel_b + _uniform(lin_vel_b, LIN_VEL_NOISE) + lin_spike * _uniform(lin_vel_b, 5.0)
        ang_vel_b = ang_vel_b + _uniform(ang_vel_b, ANG_VEL_NOISE) + ang_spike * _uniform(ang_vel_b, 10.0)
        projected_gravity = projected_gravity + _uniform(projected_gravity, GRAV_NOISE)
        joint_pos_rel = joint_pos_rel + _uniform(joint_pos_rel, QPOS_NOISE)
        joint_vel_isaac = joint_vel_isaac + _uniform(joint_vel_isaac, QVEL_NOISE)
    return torch.cat(
        (
            lin_vel_b,
            ANG_VEL_SCALE * ang_vel_b,
            projected_gravity,
            command,
            joint_pos_rel,
            QVEL_SCALE * joint_vel_isaac,
            last_action_isaac.clamp(-ACTION_CLIP, ACTION_CLIP),
        ),
        dim=-1,
    )


def system_state(
    state: tuple[torch.Tensor, ...],
    command: torch.Tensor,
    default_q_isaac: torch.Tensor,
    jmap: JointMap,
) -> torch.Tensor:
    """70-dim FPM input: base_lin_vel, base_ang_vel, projected_gravity, command, q_rel, qd."""
    lin_vel_b, ang_vel_b, projected_gravity = base_quantities(state)
    return torch.cat(
        (
            lin_vel_b,
            ang_vel_b,
            projected_gravity,
            command,
            jmap.to_isaac(state[4]) - default_q_isaac,
            jmap.to_isaac(state[5]),
        ),
        dim=-1,
    )


def bootstrap_footholds(batch_size: int, device: str | torch.device) -> torch.Tensor:
    return torch.tensor(BOOTSTRAP_FOOTHOLDS, dtype=torch.float32, device=device).expand(batch_size, 2, 2)


class FootholdScan:
    """Foothold-gated perception: 7x7 height patches around each predicted foothold on torso yaw-aligned grid."""

    def __init__(self, heightmap: HeightMap, device: str | torch.device):
        self.hm = heightmap
        self.nx = int(SCAN_SIZE[0] / SCAN_RES) + 1
        self.ny = int(SCAN_SIZE[1] / SCAN_RES) + 1
        offsets = torch.arange(-(PATCH_N // 2), PATCH_N // 2 + 1, device=device)
        ox, oy = torch.meshgrid(offsets, offsets, indexing="ij")
        self.off_x = ox.flatten()
        self.off_y = oy.flatten()

    def __call__(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        torso_pos_w: torch.Tensor,
        torso_rot_mat_w: torch.Tensor,
        footholds_root: torch.Tensor,
        xy_drift: torch.Tensor | None = None,
        z_drift: torch.Tensor | None = None,
        noise: bool = True,
    ) -> torch.Tensor:
        """footholds_root: (..., 2, 2) in pelvis frame -> (..., 102) foothold scan."""
        if self.hm.is_flat:
            heights = torso_pos_w[..., 2, None, None] - SCAN_OFFSET
            if z_drift is not None:
                heights = heights + z_drift[..., None, None]
            heights = heights.expand(*footholds_root.shape[:-1], PATCH_N * PATCH_N)
            out = torch.cat((footholds_root, heights), dim=-1)
            if noise:
                out = out + _uniform(out, SCAN_NOISE)
            return out.clamp(-1.0, 1.0).flatten(-2)

        fb = torch.cat((footholds_root, torch.zeros_like(footholds_root[..., :1])), dim=-1)
        feet_w = base_pos_w.unsqueeze(-2) + (base_rot_mat_w.unsqueeze(-3) @ fb.unsqueeze(-1)).squeeze(-1)
        rel = feet_w - torso_pos_w.unsqueeze(-2)
        feet_sensor = (torso_rot_mat_w.transpose(-1, -2).unsqueeze(-3) @ rel.unsqueeze(-1)).squeeze(-1)
        if xy_drift is not None:
            feet_sensor = torch.cat((feet_sensor[..., :2] + xy_drift.unsqueeze(-2), feet_sensor[..., 2:]), dim=-1)

        ax = torch.round((feet_sensor[..., 0] + SCAN_SIZE[0] / 2.0) / SCAN_RES).long()
        ay = torch.round((feet_sensor[..., 1] + SCAN_SIZE[1] / 2.0) / SCAN_RES).long()
        ix = (ax.unsqueeze(-1) + self.off_x).clamp(0, self.nx - 1)
        iy = (ay.unsqueeze(-1) + self.off_y).clamp(0, self.ny - 1)
        gx = ix.float() * SCAN_RES - SCAN_SIZE[0] / 2.0
        gy = iy.float() * SCAN_RES - SCAN_SIZE[1] / 2.0

        torso_yaw_2d = yaw_mat(torso_rot_mat_w)[..., :2, :2].unsqueeze(-3).unsqueeze(-3)
        grid_xy = torch.stack((gx, gy), dim=-1)
        pts = torso_pos_w[..., None, None, :2] + (torso_yaw_2d @ grid_xy.unsqueeze(-1)).squeeze(-1)
        hz = self.hm.query_nearest(pts)
        heights = torso_pos_w[..., 2, None, None] - hz - SCAN_OFFSET
        if z_drift is not None:
            heights = heights + z_drift[..., None, None]

        out = torch.cat((footholds_root, heights), dim=-1)
        if noise:
            out = out + _uniform(out, SCAN_NOISE)
        return out.clamp(-1.0, 1.0).flatten(-2)


class MDP:
    """Shared differentiable MDP for world-model inputs, deployable perception, InstantAMP rewards, and critic."""

    def __init__(
        self,
        kinematics: G1Kinematics,
        terrain: TerrainFeatures,
        default_q: torch.Tensor,
        joint_names: list[str] | tuple[str, ...],
        soft_lo: torch.Tensor,
        soft_hi: torch.Tensor,
        action_scale: torch.Tensor,
        reward_config: RewardConfig | None = None,
    ):
        self.kin = kinematics
        self.terrain = terrain
        self.cfg = reward_config or RewardConfig()
        self.default_q = default_q
        self.action_scale = action_scale
        self.soft_lo = soft_lo
        self.soft_hi = soft_hi
        device = default_q.device
        self.jmap = JointMap(joint_names, device)
        self.scan = FootholdScan(terrain.hm, device)
        self.default_q_isaac = self.jmap.to_isaac(default_q)
        self.wrist_idx = torch.tensor(
            [i for i, name in enumerate(joint_names) if "wrist" in name],
            dtype=torch.long,
            device=device,
        )
        self.critic_dim = INV_DIM + terrain.wm_dim + 2 + 6 + 3 + XI_NORM_DIM + terrain.critic_dim
        self.extra_dim = EXTRA_OBS_DIM
        self.corr_d = CORRIDOR_START + CORRIDOR_STEP * torch.arange(
            CORRIDOR_POINTS, device=device, dtype=torch.float32
        )
        self.corr_l_unit = torch.tensor((-1.0, 0.0, 1.0), device=device)
        self._bootstrap_fh = torch.tensor(BOOTSTRAP_FOOTHOLDS, dtype=torch.float32, device=device).unsqueeze(0)

    def bootstrap_footholds(self, batch_size: int) -> torch.Tensor:
        return self._bootstrap_fh.expand(batch_size, 2, 2)

    def context_pose(self, state: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        """Pose-only context (skips foot velocity cross products during imagination rollout)."""
        base_pos_w, base_rot_mat_w, _, _, joint_pos, _ = state
        foot_pos_w, body_rot_w, body_pos_w = self.kin.forward_poses(base_pos_w, base_rot_mat_w, joint_pos)
        foot_rot_w = body_rot_w[..., 1:3, :, :]
        tf, clear, _, _ = self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, foot_rot_w)

        g = self.terrain.foot_grid
        sole_z = foot_pos_w[..., 2:3] + foot_rot_w[..., 2, 0:1] * g[:, 0] + foot_rot_w[..., 2, 1:2] * g[:, 1]
        return {
            "fp": foot_pos_w,
            "rot": body_rot_w,
            "tf": tf,
            "clear": clear,
            "hb": tf[..., 0],
            "torso_p": body_pos_w[..., 0, :],
            "torso_R": body_rot_w[..., 0, :, :],
            "sole_min_z": sole_z.gather(-1, sole_z.detach().argmin(-1, keepdim=True)).squeeze(-1),
        }

    def context(self, state: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        base_pos_w, base_rot_mat_w = state[0], state[1]
        foot_pos_w, foot_vel_w, body_rot_w, body_pos_w = self.kin.forward(*state)
        foot_rot_w = body_rot_w[..., 1:3, :, :]
        tf, clear, _, _ = self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, foot_rot_w)

        g = self.terrain.foot_grid
        sole_z = foot_pos_w[..., 2:3] + foot_rot_w[..., 2, 0:1] * g[:, 0] + foot_rot_w[..., 2, 1:2] * g[:, 1]
        return {
            "fp": foot_pos_w,
            "fv": foot_vel_w,
            "rot": body_rot_w,
            "tf": tf,
            "clear": clear,
            "hb": tf[..., 0],
            "torso_p": body_pos_w[..., 0, :],
            "torso_R": body_rot_w[..., 0, :, :],
            "sole_min_z": sole_z.gather(-1, sole_z.detach().argmin(-1, keepdim=True)).squeeze(-1),
        }

    def wm_terrain(self, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        base_pos_w, base_rot_mat_w, _, _, joint_pos, _ = state
        foot_pos_w, body_rot_w, _ = self.kin.forward_poses(base_pos_w, base_rot_mat_w, joint_pos)
        return self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, body_rot_w[..., 1:3, :, :])[0]

    def proprio(
        self,
        state: tuple[torch.Tensor, ...],
        last_action_mj: torch.Tensor,
        command: torch.Tensor,
        xi: torch.Tensor,
        noise: bool = True,
    ) -> torch.Tensor:
        return policy_proprio(
            state,
            self.jmap.to_isaac(last_action_mj),
            command,
            self.default_q_isaac,
            self.jmap,
            bias_mj=xi[..., 4 : 4 + NUM_JOINTS],
            noise=noise,
        )

    def system_state(self, state: tuple[torch.Tensor, ...], command: torch.Tensor) -> torch.Tensor:
        return system_state(state, command, self.default_q_isaac, self.jmap)

    def _corridor_points(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        xy_drift: torch.Tensor | None,
        command: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fp_xy = ctx["fp"][..., :2].detach()
        yaw2 = yaw_mat(state[1].detach())[..., :2, :2]
        fwd_w = yaw2[..., :, 0]
        if command is not None:
            cmd_xy = command[..., :2].detach()
            cmd_n = cmd_xy.norm(dim=-1, keepdim=True)
            u_cmd_b = cmd_xy / cmd_n.clamp(min=1e-4)
            u_cmd_w = (yaw2 @ u_cmd_b.unsqueeze(-1)).squeeze(-1)
            u_dir = torch.where(cmd_n > 0.05, u_cmd_w, fwd_w)
        else:
            u_dir = fwd_w
        u_dir = u_dir.unsqueeze(-2).expand_as(fp_xy)
        u_lat = torch.stack((-u_dir[..., 1], u_dir[..., 0]), dim=-1)

        foot_yaw = yaw_mat(ctx["rot"][..., 1:3, :, :].detach())[..., :2, :2]
        foot_fwd, foot_left = foot_yaw[..., :, 0], foot_yaw[..., :, 1]
        a, b = self.terrain.FOOT_X[1], self.terrain.FOOT_Y[1]
        r_lead = a * (u_dir * foot_fwd).sum(-1).abs() + b * (u_dir * foot_left).sum(-1).abs()
        r_lat = a * (u_lat * foot_fwd).sum(-1).abs() + b * (u_lat * foot_left).sum(-1).abs()

        if xy_drift is not None:
            drift_w = (yaw2 @ xy_drift.unsqueeze(-1)).squeeze(-1).unsqueeze(-2)
            fp_xy = fp_xy + drift_w

        lead_xy = fp_xy + r_lead.unsqueeze(-1) * u_dir
        d_shape = (1,) * (fp_xy.ndim - 1) + (CORRIDOR_POINTS, 1, 1)
        l_shape = (1,) * (fp_xy.ndim - 1) + (1, 3, 1)
        pts = (
            lead_xy.unsqueeze(-2).unsqueeze(-2)
            + self.corr_d.view(d_shape) * u_dir.unsqueeze(-2).unsqueeze(-2)
            + r_lat[..., None, None, None] * self.corr_l_unit.view(l_shape) * u_lat.unsqueeze(-2).unsqueeze(-2)
        )
        return pts, fp_xy, u_dir

    def _corridor_scan(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        xy_drift: torch.Tensor | None = None,
        noise: bool = True,
        command: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """66-dim uniform 2 cm leading-edge corridor profile: per-foot [rel_h(32), foot_clear(1)]."""
        min_sole_z = ctx["fp"][..., 2].detach().amin(dim=-1, keepdim=True)
        if self.terrain.hm.is_flat:
            h_ref = min_sole_z.clamp(min=0.0).expand_as(ctx["fp"][..., 2])
            rel_h = (-h_ref).unsqueeze(-1).expand(*h_ref.shape, CORRIDOR_POINTS)
        else:
            pts, fp_xy, _ = self._corridor_points(state, ctx, xy_drift, command)
            h_sub = self.terrain.hm.query_nearest(pts).amax(dim=-1)
            h_under = self.terrain.hm.query_nearest(fp_xy)
            h_ref = torch.maximum(h_under, min_sole_z)
            rel_h = h_sub - h_ref.unsqueeze(-1)
        if noise:
            rel_h = rel_h + _uniform(rel_h, CORRIDOR_NOISE)
        rel_h = rel_h.clamp(-0.5, 0.5)
        sole_min_z = ctx["sole_min_z"].detach()
        foot_clear = (sole_min_z - h_ref).clamp(-0.5, 0.5).unsqueeze(-1)
        return torch.cat((rel_h, foot_clear), dim=-1).flatten(-2)

    def perceive(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        footholds: torch.Tensor,
        xy_drift: torch.Tensor | None = None,
        z_drift: torch.Tensor | None = None,
        noise: bool = True,
        command: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fh_scan = self.scan(
            state[0], state[1], ctx["torso_p"], ctx["torso_R"], footholds, xy_drift, z_drift, noise=noise
        )
        corr_scan = self._corridor_scan(state, ctx, xy_drift, noise=noise, command=command)
        return torch.cat((fh_scan, corr_scan), dim=-1)

    def joint_target(self, action_mj: torch.Tensor) -> torch.Tensor:
        return self.default_q + self.action_scale * action_mj

    def amp_frame(self, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """76-dim differentiable InstantAMP frame: [q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]."""
        p, R, _, w, q, qd = state
        w_b = mv3(R.transpose(-1, -2), w)
        g_b = -R[..., 2, :]
        kp = self.kin.key_positions(p, R, q)
        yaw_inv = yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
        kp_rel = mv3(yaw_inv, kp - p.unsqueeze(-2)).reshape(*p.shape[:-1], 12)
        return torch.cat((q, qd, w_b, g_b, kp_rel), dim=-1)

    def track_lin(self, state: tuple[torch.Tensor, ...], command: torch.Tensor) -> torch.Tensor:
        """InstantAMP linear-velocity tracking in pelvis yaw frame (includes vz), in (0, 1]."""
        _, base_rot_mat_w, base_lin_vel_w, _, _, _ = state
        v_yaw = mv3(yaw_mat(base_rot_mat_w).transpose(-1, -2), base_lin_vel_w)
        target = torch.cat((command[..., :2], torch.zeros_like(command[..., :1])), dim=-1)
        variance = _tracking_variance(command, self.cfg.std_lin, self.cfg.turn_std_lin)
        return torch.exp(-((v_yaw - target) ** 2).sum(-1) / variance)

    def _yaw_tracking_error(self, state: tuple[torch.Tensor, ...], command: torch.Tensor) -> torch.Tensor:
        variance = _tracking_variance(command, self.cfg.std_ang, self.cfg.turn_std_ang)
        return (state[3][..., 2] - command[..., 2]) ** 2 / variance

    def track_ang(self, state: tuple[torch.Tensor, ...], command: torch.Tensor) -> torch.Tensor:
        """World-frame yaw-rate tracking kernel in (0, 1]."""
        return torch.exp(-self._yaw_tracking_error(state, command))

    def amp_style_gate(
        self, state: tuple[torch.Tensor, ...], command: torch.Tensor, track_lo: float
    ) -> torch.Tensor:
        """Allow weight shifts during in-place turns while the task reward still tracks velocity."""
        turning = _is_in_place_turn(command)
        gate = track_lo + self.track_lin(state, command) * self.track_ang(state, command)
        return torch.where(turning, torch.ones_like(gate), gate)

    def reward_components(
        self,
        state: tuple[torch.Tensor, ...],
        prev_state: tuple[torch.Tensor, ...],
        ctx: dict,
        contact: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """InstantAMP flat-ground reward scaled by ``dt``: ``(task_reward, reg_reward)``."""
        cf = self.cfg
        _, base_rot_mat_w, _, base_ang_vel_w, joint_pos, joint_vel = state
        w_b = mv3(base_rot_mat_w.transpose(-1, -2), base_ang_vel_w)

        r_lin = self.track_lin(state, command)
        tilt_rate_error = (w_b[..., :2] ** 2).sum(-1) / (3.14**2)
        r_ang = torch.exp(-(self._yaw_tracking_error(state, command) + tilt_rate_error))
        r_root_rot = torch.exp(-tilt_rate_error)

        acc = (joint_vel - prev_state[5]) / dt
        r_joint_acc = (acc**2).sum(-1)
        r_limits = (torch.relu(self.soft_lo - joint_pos) + torch.relu(joint_pos - self.soft_hi)).sum(-1)
        r_action_rate = ((action - last_action) ** 2).sum(-1)
        r_slip = ((ctx["fv"][..., :2] ** 2).sum(-1) * contact).sum(-1)
        r_wrist = ((joint_pos[..., self.wrist_idx] - self.default_q[self.wrist_idx]) ** 2).sum(-1)

        task = cf.w_lin * r_lin + cf.w_ang * r_ang
        reg = (
            cf.w_body_ang_vel_xy * r_root_rot
            + cf.w_joint_acc * r_joint_acc
            + cf.w_limits * r_limits
            + cf.w_action_rate * r_action_rate
            + cf.w_slip * r_slip
            + cf.w_wrist_pose * r_wrist
        )
        return task * dt, reg * dt

    def reward(
        self,
        state: tuple[torch.Tensor, ...],
        prev_state: tuple[torch.Tensor, ...],
        ctx: dict,
        contact: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        task, reg = self.reward_components(state, prev_state, ctx, contact, action, last_action, command, dt)
        return task + reg

    def soft_termination(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        tz: float = 0.02,
        tt: float = 0.03,
    ) -> torch.Tensor:
        base_rot_mat_w = state[1]
        alive = torch.sigmoid((base_rot_mat_w[..., 2, 2] - math.cos(self.cfg.term_angle)) / tt) * torch.sigmoid(
            (ctx["hb"] - self.cfg.term_height) / tz
        )
        return 1.0 - alive

    def critic_features(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        contact: torch.Tensor,
        command: torch.Tensor,
        normalized_xi: torch.Tensor,
    ) -> torch.Tensor:
        base_pos_w, base_rot_mat_w = state[0], state[1]
        heading_rot = yaw_mat(base_rot_mat_w)
        feet_heading = (
            heading_rot.transpose(-1, -2).unsqueeze(-3) @ (ctx["fp"] - base_pos_w.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1).flatten(-2)
        scan = self.terrain.critic_scan(base_pos_w, base_rot_mat_w)
        return torch.cat((invariant_features(state), ctx["tf"], contact, feet_heading, command, normalized_xi, scan), -1)
