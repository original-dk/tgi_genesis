"""Differentiable MDP heads shared by simulator and imagination: state transforms, perception, rewards, terminations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from .g1 import (
    ACTION_CLIP,
    ANG_VEL_NOISE,
    ANG_VEL_SCALE,
    BOOTSTRAP_FOOTHOLDS,
    CORRIDOR_BINS,
    CORRIDOR_NOISE,
    CORRIDOR_SCAN_DIM,
    EXTRA_OBS_DIM,
    FOOTHOLD_SCAN_DIM,
    GRAV_NOISE,
    LIN_VEL_NOISE,
    NUM_JOINTS,
    PATCH_N,
    POSE_STD,
    QPOS_NOISE,
    QVEL_NOISE,
    QVEL_SCALE,
    SCAN_NOISE,
    SCAN_OFFSET,
    SCAN_RES,
    SCAN_SIZE,
    XI_NORM_DIM,
    JointMap,
    match_values,
)
from .heightmap import HeightMap, TerrainFeatures
from .kinematics import G1Kinematics
from .rotations import mat_to_6d, mat_to_quat, mv3, quat_to_mat, yaw_mat

INV_DIM = 6 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # tilt(6) + v_b(3) + w_b(3) + q(29) + qd(29)


@dataclass
class RewardConfig:
    w_impact: float = -1.0
    impact_n: float = 450.0
    impact_n_down: float = 450.0
    w_lin: float = 2.0
    std_lin: float = math.sqrt(0.25)
    w_ang: float = 2.0
    std_ang: float = math.sqrt(0.5)
    w_upright: float = 0.25
    std_upright: float = math.sqrt(0.2)
    w_pose: float = 2.5
    w_limits: float = -1.0
    w_action_rate: float = -0.1
    w_clearance: float = -2.0
    clearance_target: float = 0.1
    w_foot_colli: float = 0.0
    foot_colli_dist: float = 0.30
    foot_colli_margin: float = 0.03
    foot_colli_slope: float = 0.8
    # "dist": legacy foot-site rays with linear distance decay; "ttc": toe-origin rays weighted by time-to-collision
    foot_colli_mode: str = "dist"
    foot_colli_toe: float = 0.09  # toe offset ahead of the foot site along the approach direction (m)
    foot_colli_ttc_full: float = 0.15  # full weight / full clearance requirement while ttc <= this (s)
    foot_colli_ttc_max: float = 0.35  # weight and clearance ramp reach their floor at this ttc (s)
    foot_colli_ramp_min: float = 0.5  # fraction of (h_obs + margin - h_under) still required at ttc_max
    foot_colli_vfloor: float = 2.0  # airborne foot approach speed floor = vfloor * |cmd_xy| (lift-off planning)
    # Stance-foot "toe parked against a vertical face" penalty (non-stair tiles only)
    w_toe_wall: float = 0.0
    toe_wall_dist: float = 0.08
    w_slip: float = -0.1
    w_body_ang_vel: float = -0.05
    w_gait: float = 0.25
    w_foothold: float = -3.0
    w_still: float = -1.0
    w_dev_waist: float = -1.0
    w_dev_hip: float = -1.0
    w_dev_arms: float = -0.1
    w_dev_arm_side: float = -1.0
    w_edge: float = -0.5
    w_flat: float = -300.0
    w_overspeed: float = -4.0
    w_torso_roll: float = -20.0
    w_torso_roll_rate: float = -1.0
    w_lin_z: float = -0.5
    w_ang_xy: float = -0.05
    lava_clear: float = 0.05
    cmd_threshold: float = 0.05
    walking_threshold: float = 0.05
    running_threshold: float = 1.5
    term_angle: float = 0.7
    term_height: float = 0.3
    term_hole: float = 0.3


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


def amp_obs(state: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """66-dim differentiable, terrain-invariant AMP observation: [q(29), qd(29), g_b(3), v_b_xy(2), w_b(3)]."""
    lin_vel_b, ang_vel_b, projected_gravity = base_quantities(state)
    return torch.cat((state[4], state[5], projected_gravity, lin_vel_b[..., :2], ang_vel_b), dim=-1)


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
    """Shared differentiable MDP for world-model inputs, policy perception, rewards, terminations, and critic."""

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

        def _mask(pattern: str) -> torch.Tensor:
            return torch.tensor([1.0 if re.fullmatch(pattern, n) else 0.0 for n in joint_names], device=device)

        self.m_waist = _mask(r"waist.*")
        self.m_hip = _mask(r".*_hip_(roll|yaw)_joint")
        self.m_arms = _mask(r".*_(shoulder_.*|elbow|wrist_.*)_joint")
        self.m_arm_side = _mask(r".*_shoulder_(roll|yaw)_joint")
        self.m_waist_roll = _mask(r"waist_roll_joint")

        self.default_q_isaac = self.jmap.to_isaac(default_q)
        self.pose_std = {
            key: torch.tensor(match_values(POSE_STD[key], joint_names), device=device)
            for key in ("std_standing", "std_walking", "std_running")
        }
        self.critic_dim = INV_DIM + terrain.wm_dim + 2 + 6 + 3 + XI_NORM_DIM + terrain.critic_dim
        self.extra_dim = EXTRA_OBS_DIM
        # Anti-aliased foveated per-foot forward swing-corridor scan: 8 bins over [0.04, 0.60]m
        # ([4..8, 8..12, 12..16, 16..20, 20..28, 28..36, 36..48, 48..60] cm),
        # 2cm uniform longitudinal sub-sampling (28 pts: 0.05..0.59m) x 3 lateral offsets = 84 pts/foot -> bin amax.
        sub_d = 0.05 + 0.02 * torch.arange(28, device=device, dtype=torch.float32)  # (28,)
        sub_l = torch.tensor((-0.04, 0.0, 0.04), device=device)  # (3,)
        self.corr_d = sub_d.unsqueeze(-1).expand(28, 3)
        self.corr_l = sub_l.unsqueeze(0).expand(28, 3)
        # Precompute one-sided max neighbor slope on heightmap (catches 1-node 4cm thin planks cleanly, unlike central diff)
        h_grid = terrain.hm.h
        h_pad = torch.nn.functional.pad(h_grid[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        self.hm_slope = (
            torch.maximum(
                torch.maximum((h_grid - h_pad[2:, 1:-1]).abs(), (h_grid - h_pad[:-2, 1:-1]).abs()),
                torch.maximum((h_grid - h_pad[1:-1, 2:]).abs(), (h_grid - h_pad[1:-1, :-2]).abs()),
            )
            / terrain.hm.res
        )
        # 30-deg cone ({-15, 0, +15} deg) x 2cm longitudinal rays over [0.06, foot_colli_dist]m (arXiv:2603.07928v2 Eq. 4-6)
        fc_dist = max(float(self.cfg.foot_colli_dist), 0.14)
        n_fc_d = max(2, int(round((fc_dist - 0.06) / 0.02)) + 1)
        fc_d = torch.linspace(0.06, fc_dist, n_fc_d, device=device)
        fc_ang = torch.tensor((-15.0, 0.0, 15.0), device=device) * (math.pi / 180.0)
        dd_fc, aa_fc = torch.meshgrid(fc_d, fc_ang, indexing="ij")
        self.fc_d = dd_fc.flatten()
        self.fc_cos = torch.cos(aa_fc).flatten()
        self.fc_sin = torch.sin(aa_fc).flatten()
        d_unsafe_toe = max(fc_dist - 0.10, 0.04)
        self.fc_d_factor = (1.0 - (self.fc_d - 0.10).clamp(min=0.0) / d_unsafe_toe).clamp(min=0.0)
        self.fc_near_wall = (self.fc_d <= 0.14).float()
        # v0.5.6 "ttc" mode: 3-ray cone x 2cm samples over [0, foot_colli_dist]m measured from the TOE
        n_ft_d = max(2, int(round(max(float(self.cfg.foot_colli_dist), 0.04) / 0.02)) + 1)
        ft_d = torch.linspace(0.0, max(float(self.cfg.foot_colli_dist), 0.04), n_ft_d, device=device)
        dd_ft, aa_ft = torch.meshgrid(ft_d, fc_ang, indexing="ij")
        self.ft_d = dd_ft.flatten()
        self.ft_cos = torch.cos(aa_ft).flatten()
        self.ft_sin = torch.sin(aa_ft).flatten()
        # Toe-wall stance scan: 1cm samples over [0, toe_wall_dist]m ahead of the toe x 3 lateral offsets
        n_tw = max(2, int(round(max(float(self.cfg.toe_wall_dist), 0.02) / 0.01)) + 1)
        tw_s = torch.linspace(0.0, max(float(self.cfg.toe_wall_dist), 0.02), n_tw, device=device)
        ss_tw, ll_tw = torch.meshgrid(tw_s, torch.tensor((-0.03, 0.0, 0.03), device=device), indexing="ij")
        self.tw_s = ss_tw.flatten()
        self.tw_l = ll_tw.flatten()

    def context(self, state: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        base_pos_w, base_rot_mat_w = state[0], state[1]
        foot_pos_w, foot_vel_w, body_rot_w, body_pos_w = self.kin.forward(*state)
        foot_rot_w = body_rot_w[..., 1:3, :, :]
        tf, clear, rough, unsup = self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, foot_rot_w)

        ctx: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "fp": foot_pos_w,
            "fv": foot_vel_w,
            "rot": body_rot_w,
            "tf": tf,
            "clear": clear,
            "rough": rough,
            "unsup": unsup,
            "hb": tf[..., 0],
            "torso_p": body_pos_w[..., 0, :],
            "torso_R": body_rot_w[..., 0, :, :],
            "hole": self.terrain.hole_margin(base_pos_w, base_rot_mat_w),
            "geo": self._geo(state, foot_pos_w, foot_rot_w),
        }

        terrain = self.terrain
        base_pts = terrain._points(base_pos_w[..., :2], terrain._yaw2(base_rot_mat_w), terrain.base_grid)
        ctx["base_lava"] = terrain.hm.query_lava(base_pts).amax(dim=-1)
        if terrain.hm.stair is not None:
            ctx["is_stair"] = terrain.hm.query_stair(base_pos_w[..., :2])
        pts = terrain._points(foot_pos_w[..., :2], terrain._yaw2(foot_rot_w), terrain.foot_grid)
        heights = terrain.hm.query(pts)
        g = terrain.foot_grid
        sole_z = foot_pos_w[..., 2:3] + foot_rot_w[..., 2, 0:1] * g[:, 0] + foot_rot_w[..., 2, 1:2] * g[:, 1]
        gap = sole_z - heights
        ctx["gap_min"] = gap.gather(-1, gap.detach().argmin(-1, keepdim=True)).squeeze(-1)
        ctx["sole_min_z"] = sole_z.gather(-1, sole_z.detach().argmin(-1, keepdim=True)).squeeze(-1)
        ctx["flat"] = ((gap - gap.mean(-1, keepdim=True)).clamp(-0.05, 0.05) ** 2).mean(-1)
        ctx["edge"] = terrain.hm.query_edge(pts).mean(-1)
        return ctx

    def _geo(
        self, state: tuple[torch.Tensor, ...], foot_pos_w: torch.Tensor, foot_rot_w: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        axes, origins = self.kin.joint_frames(state[0], state[1], state[4])
        geo = self.terrain.foot_contact_geometry(foot_pos_w, foot_rot_w)
        geo["ax"] = axes
        geo["org"] = origins
        return geo

    def wm_inputs(self, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base_pos_w, base_rot_mat_w = state[0], state[1]
        foot_pos_w, _, body_rot_w, _ = self.kin.forward(*state)
        foot_rot_w = body_rot_w[..., 1:3, :, :]
        tf = self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, foot_rot_w)[0]
        return tf, self._geo(state, foot_pos_w, foot_rot_w)

    def wm_terrain(self, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        base_pos_w, base_rot_mat_w = state[0], state[1]
        foot_pos_w, _, body_rot_w, _ = self.kin.forward(*state)
        return self.terrain.wm_features(base_pos_w, base_rot_mat_w, foot_pos_w, body_rot_w[..., 1:3, :, :])[0]

    def amp_routing_context(self, state: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        """Lightweight context for ``amp_expert_weights`` (includes ``tf``, ``base_lava``, and ``is_stair``)."""
        base_pos_w, base_rot_mat_w = state[0], state[1]
        terrain = self.terrain
        base_pts = terrain._points(base_pos_w[..., :2], terrain._yaw2(base_rot_mat_w), terrain.base_grid)
        ctx: dict[str, torch.Tensor] = {
            "tf": self.wm_terrain(state),
            "base_lava": terrain.hm.query_lava(base_pts).amax(dim=-1),
        }
        if terrain.hm.stair is not None:
            ctx["is_stair"] = terrain.hm.query_stair(base_pos_w[..., :2])
        return ctx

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
        fp_xy = ctx["fp"][..., :2].detach()  # (..., 2, 2)
        yaw2 = yaw_mat(state[1].detach())[..., :2, :2]
        fwd_w = yaw2[..., :, 0]  # torso forward heading (..., 2)
        if command is not None:
            cmd_xy = command[..., :2].detach()
            cmd_n = cmd_xy.norm(dim=-1, keepdim=True)
            u_cmd_b = cmd_xy / cmd_n.clamp(min=1e-4)
            u_cmd_w = (yaw2 @ u_cmd_b.unsqueeze(-1)).squeeze(-1)
            u_dir = torch.where(cmd_n > 0.05, u_cmd_w, fwd_w)
        else:
            u_dir = fwd_w
        u_dir = u_dir.unsqueeze(-2).expand_as(fp_xy)  # (..., 2, 2)
        u_lat = torch.stack((-u_dir[..., 1], u_dir[..., 0]), dim=-1)

        if xy_drift is not None:
            drift_w = (yaw2 @ xy_drift.unsqueeze(-1)).squeeze(-1).unsqueeze(-2)
            fp_xy = fp_xy + drift_w

        d_shape = (1,) * (fp_xy.ndim - 1) + (28, 3, 1)
        pts = (
            fp_xy.unsqueeze(-2).unsqueeze(-2)
            + self.corr_d.view(d_shape) * u_dir.unsqueeze(-2).unsqueeze(-2)
            + self.corr_l.view(d_shape) * u_lat.unsqueeze(-2).unsqueeze(-2)
        )
        return pts, fp_xy, u_dir

    def hurdle_replay_bucket(
        self, state: tuple[torch.Tensor, ...], ctx: dict, command: torch.Tensor, kind_grid: torch.Tensor
    ) -> torch.Tensor:
        """Label the nearest raised plank ahead of an advancing airborne foot.

        Adjacent labels share an 8 cm distance bin and a 2 cm rise bin, with thin first.
        Zero is an ordinary replay frame. Labels are sampled from clean geometry.
        """
        pts, fp_xy, direction = self._corridor_points(state, ctx, None, command)
        hm = self.terrain.hm
        indices = hm.nearest_indices(pts)
        kind = kind_grid[indices]
        h_under = hm.query_nearest(fp_xy)
        rise = hm.h[indices] - h_under[..., None, None]
        forward_speed = (ctx["fv"][..., :2] * direction).sum(-1)
        swing = (forward_speed > 0.3) & (ctx["gap_min"] > 0.015)
        valid = (kind > 0) & (rise > 0.025) & swing[..., None, None]
        # Search longitudinal 2cm steps before feet and lateral sub-samples (4 steps = 8 cm).
        ordered = valid.transpose(-3, -2).flatten(-3)
        first = ordered.int().argmax(-1, keepdim=True)
        first_kind = kind.transpose(-3, -2).flatten(-3).gather(-1, first).squeeze(-1).long()
        first_rise = rise.transpose(-3, -2).flatten(-3).gather(-1, first).squeeze(-1)
        distance_bin = first.squeeze(-1) // (4 * 2 * 3)
        height_bin = (first_rise / 0.02).round().long().clamp(0, 15)
        bucket = 2 * (16 * distance_bin + height_bin) + first_kind
        moving = command[..., :2].norm(dim=-1) > 0.2
        return torch.where(moving & ordered.any(-1), bucket, 0)

    def _corridor_scan(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        xy_drift: torch.Tensor | None = None,
        z_drift: torch.Tensor | None = None,
        noise: bool = True,
        command: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """16-dim anti-aliased foveated swing-corridor profile: h_max(d) - max(h_under, min_sole_z) over [0.04..0.60]m."""
        pts, fp_xy, _ = self._corridor_points(state, ctx, xy_drift, command)
        min_sole_z = ctx["fp"][..., 2].detach().amin(dim=-1, keepdim=True)  # (..., 1)
        h_sub = self.terrain.hm.query_nearest(pts).amax(dim=-1)  # (..., 2, 28)
        lead = h_sub.shape[:-1]
        h_bin = torch.cat(
            (
                h_sub[..., 0:8].reshape(*lead, 4, 2).amax(dim=-1),    # 4..8, 8..12, 12..16, 16..20 cm
                h_sub[..., 8:16].reshape(*lead, 2, 4).amax(dim=-1),   # 20..28, 28..36 cm
                h_sub[..., 16:28].reshape(*lead, 2, 6).amax(dim=-1),  # 36..48, 48..60 cm
            ),
            dim=-1,
        )  # (..., 2, 8)
        h_under = self.terrain.hm.query_nearest(fp_xy)  # (..., 2)
        # Reference = max(ground under this foot, lowest foot):
        # 0 on flat ground (no -sole_z press-down), no pit explosion on stepping stones, no stairs-down crosstalk.
        h_ref = torch.maximum(h_under, min_sole_z)  # (..., 2)
        rel_h = h_bin - h_ref.unsqueeze(-1)
        if noise:
            rel_h = rel_h + _uniform(rel_h, CORRIDOR_NOISE)
        return rel_h.clamp(-0.5, 0.5).flatten(-2)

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
        corr_scan = self._corridor_scan(state, ctx, xy_drift, z_drift, noise=noise, command=command)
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
        """Unweighted linear-velocity tracking term in (0, 1] used by InstantAMP's ``track_shift`` gate."""
        _, base_rot_mat_w, base_lin_vel_w, _, _, _ = state
        v_b = mv3(base_rot_mat_w.transpose(-1, -2), base_lin_vel_w)
        return torch.exp(-((command[..., :2] - v_b[..., :2]) ** 2).sum(-1) / self.cfg.std_lin**2)

    def amp_terrain_gate(self, ctx: dict, min_weight: float = 1.0, scale: float = 0.05) -> torch.Tensor:
        """Detached terrain gate in [min_weight, 1.0]: 1.0 on flat ground, decays on stairs/rough/gaps."""
        tf = ctx["tf"]
        if min_weight >= 1.0 or scale <= 0.0:
            return torch.ones_like(tf[..., 0])
        nb = self.terrain.base_grid.shape[0]
        relief = tf[..., 1 : 1 + nb].detach().std(dim=-1)
        return float(min_weight) + (1.0 - float(min_weight)) * torch.exp(-((relief / float(scale)) ** 2))

    def amp_expert_weights(
        self,
        ctx: dict,
        terrain_min: float = 0.35,
        terrain_scale: float = 0.03,
        slope_threshold: float = 0.06,
        slope_width: float = 0.03,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detached terrain routing weights ``(w_flat, w_up, w_down)`` for multi-expert AMP."""
        tf = ctx["tf"]
        nx, ny = self.terrain.BASE_X[2], self.terrain.BASE_Y[2]
        nb = nx * ny
        base_scan = tf[..., 1 : 1 + nb].detach().reshape(*tf.shape[:-1], nx, ny)
        relief = base_scan.std(dim=(-2, -1))
        if terrain_scale > 0.0:
            flat_raw = torch.exp(-((relief / float(terrain_scale)) ** 2))
        else:
            flat_raw = torch.ones_like(relief)
        non_flat = 1.0 - flat_raw
        front_dz = base_scan[..., 4:, :].mean(dim=(-2, -1)) - base_scan[..., :3, :].mean(dim=(-2, -1))
        up_act = torch.sigmoid((front_dz - float(slope_threshold)) / float(slope_width))
        down_act = torch.sigmoid((-front_dz - float(slope_threshold)) / float(slope_width))
        # Gate stair experts exclusively to stair tiles when stair_mask is present, and exclude lava pits
        is_stair = ctx.get("is_stair")
        stair_gate = is_stair.detach().clamp(0.0, 1.0) if is_stair is not None else 1.0
        base_lava = ctx.get("base_lava")
        no_lava = (1.0 - base_lava.detach()).clamp(0.0, 1.0) if base_lava is not None else 1.0
        w_up = stair_gate * non_flat * up_act
        w_down = stair_gate * non_flat * down_act * no_lava
        rem = (1.0 - w_up - w_down).clamp(min=0.0)
        t_min = float(terrain_min)
        w_flat = rem * (t_min + (1.0 - t_min) * flat_raw)
        return w_flat, w_up, w_down

    def _foot_colli_ttc(
        self,
        ctx: dict,
        fp_xy: torch.Tensor,
        sole_min_z: torch.Tensor,
        vnorm_d: torch.Tensor,
        cmd_spd_d: torch.Tensor,
        u_v: torch.Tensor,
        u_lat: torch.Tensor,
        h_under: torch.Tensor,
        contact: torch.Tensor,
    ) -> torch.Tensor:
        """v0.5.6 foot-collision cost (>= 0, summed over feet): toe-origin rays weighted by time-to-collision.

        Rays start at the toe (foot site + ``foot_colli_toe`` along the approach direction). Each sample gets a
        time-to-collision ``ttc = d_toe / v_app``; weight is 1 for ``ttc <= ttc_full`` and decays linearly to 0 at
        ``ttc_max``. The required sole height ramps from ``h_obs + margin`` (near) down to
        ``h_under + ramp_min * (h_obs + margin - h_under)`` (far) so the lift gradient starts early without demanding
        full clearance half a stride away. Airborne feet get an approach-speed floor ``vfloor * |cmd|`` so the cost is
        already active at lift-off. Only ``sole_min_z`` carries gradient (no v_xy braking shortcut).
        """
        cf = self.cfg
        hm = self.terrain.hm
        p_shape = (1,) * (fp_xy.ndim - 1) + (-1, 1)
        sole_z_d = sole_min_z.detach()
        toe_xy = fp_xy + float(cf.foot_colli_toe) * u_v
        pts = (
            toe_xy.unsqueeze(-2)
            + (self.ft_d * self.ft_cos).view(p_shape) * u_v.unsqueeze(-2)
            + (self.ft_d * self.ft_sin).view(p_shape) * u_lat.unsqueeze(-2)
        )
        indices = hm.nearest_indices(pts)
        h_pts = hm.h[indices]
        s_pts = self.hm_slope[indices]
        fv3 = ctx["fv"].detach().norm(dim=-1)
        airborne = (contact.detach() < 0.5) & ((fv3 > 0.15) | (ctx["clear"].detach() > 0.02))
        v_floor = float(cf.foot_colli_vfloor) * cmd_spd_d.unsqueeze(-1).expand_as(vnorm_d)
        v_ref = torch.where(airborne, torch.maximum(vnorm_d, v_floor), vnorm_d)
        v_app = (v_ref.unsqueeze(-1) * self.ft_cos.view(p_shape[:-1])).clamp(min=0.0)
        ttc = self.ft_d.view(p_shape[:-1]) / v_app.clamp(min=1e-3)
        t_full = float(cf.foot_colli_ttc_full)
        t_max = max(float(cf.foot_colli_ttc_max), t_full + 1e-3)
        frac = ((ttc - t_full) / (t_max - t_full)).clamp(0.0, 1.0)
        w_t = 1.0 - frac
        ramp = 1.0 - (1.0 - float(cf.foot_colli_ramp_min)) * frac
        hu = h_under.unsqueeze(-1)
        req = hu + (h_pts + cf.foot_colli_margin - hu) * ramp
        valid = (
            (s_pts > cf.foot_colli_slope)
            & (h_pts > hu + 0.025)
            & (req > sole_z_d.unsqueeze(-1))
            & (v_app > 1e-3)
        ).float()
        w = valid * v_app * w_t
        score = w * torch.relu(req - sole_z_d.unsqueeze(-1))
        idx_star = score.argmax(dim=-1, keepdim=True)
        w_star = w.gather(-1, idx_star).squeeze(-1).detach()
        req_star = req.gather(-1, idx_star).squeeze(-1).detach()
        return (w_star * torch.relu(req_star - sole_min_z)).sum(-1)

    def _toe_wall(self, ctx: dict, contact: torch.Tensor) -> torch.Tensor:
        """Stance cost (>= 0, summed over feet) for a planted toe within ``toe_wall_dist`` of a vertical face ahead.

        ``d`` is the distance from the toe to the first steep, raised heightmap cell along the foot heading; the cost
        ``contact * relu(toe_wall_dist - d) / toe_wall_dist`` is differentiable w.r.t. the foot position (pushes the
        foothold back from the plank root). Disabled on stair tiles where toes near risers are expected.
        """
        cf = self.cfg
        hm = self.terrain.hm
        dist = max(float(cf.toe_wall_dist), 1e-3)
        fp_xy = ctx["fp"][..., :2]
        fwd = ctx["rot"][..., 1:3, :2, 0].detach()
        u = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        u_lat = torch.stack((-u[..., 1], u[..., 0]), dim=-1)
        toe = fp_xy + float(cf.foot_colli_toe) * u
        toe_d = toe.detach()
        p_shape = (1,) * (fp_xy.ndim - 1) + (-1, 1)
        pts = toe_d.unsqueeze(-2) + self.tw_s.view(p_shape) * u.unsqueeze(-2) + self.tw_l.view(p_shape) * u_lat.unsqueeze(-2)
        indices = hm.nearest_indices(pts)
        h_pts = hm.h[indices]
        s_pts = self.hm_slope[indices]
        h_under = hm.query_nearest(fp_xy.detach())
        valid = (s_pts > cf.foot_colli_slope) & (h_pts > h_under.unsqueeze(-1) + 0.025)
        s_all = self.tw_s.view(p_shape[:-1]).expand_as(h_pts)
        s_star = torch.where(valid, s_all, torch.full_like(s_all, float("inf"))).amin(-1)
        hit = torch.isfinite(s_star)
        d = torch.where(hit, s_star, torch.zeros_like(s_star)) + ((toe_d - toe) * u).sum(-1)
        cost = torch.relu(dist - d) / dist * hit.float()
        is_stair = ctx.get("is_stair")
        if is_stair is not None:
            cost = cost * (1.0 - is_stair.detach().clamp(0.0, 1.0)).unsqueeze(-1)
        return (contact * cost).sum(-1)

    def reward_components(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        contact: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(task_reward, reg_reward)`` scaled by ``dt`` whose sum equals ``reward(...)``."""
        cf = self.cfg
        _, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
        world_to_base = base_rot_mat_w.transpose(-1, -2)
        v_b = mv3(world_to_base, base_lin_vel_w)
        w_b = mv3(world_to_base, base_ang_vel_w)
        foot_vel_w, body_rot_w = ctx["fv"], ctx["rot"]

        speed = command[..., :2].norm(dim=-1) + command[..., 2].abs()
        active = (speed > cf.cmd_threshold).float()

        r_lin = torch.exp(-((command[..., :2] - v_b[..., :2]) ** 2).sum(-1) / cf.std_lin**2)
        r_ang = torch.exp(-((command[..., 2] - w_b[..., 2]) ** 2) / cf.std_ang**2)
        r_extra = cf.w_lin_z * v_b[..., 2] ** 2 + cf.w_ang_xy * (w_b[..., :2] ** 2).sum(-1)

        g_torso = -body_rot_w[..., 0, 2, :]
        r_upright = torch.exp(-(g_torso[..., :2] ** 2).sum(-1) / cf.std_upright**2)

        stand = (speed < cf.walking_threshold).float().unsqueeze(-1)
        run = (speed >= cf.running_threshold).float().unsqueeze(-1)
        pose_std = (
            self.pose_std["std_standing"] * stand
            + self.pose_std["std_running"] * run
            + self.pose_std["std_walking"] * (1.0 - stand - run)
        )
        r_pose = torch.exp(-(((joint_pos - self.default_q) / pose_std) ** 2).mean(-1)) * stand.squeeze(-1)

        r_limits = (torch.relu(joint_pos - self.soft_hi) + torch.relu(self.soft_lo - joint_pos)).sum(-1)
        r_action_rate = ((action - last_action) ** 2).sum(-1)

        foot_vxy = foot_vel_w[..., :2].norm(dim=-1)
        r_clearance = (torch.relu(cf.clearance_target - ctx["gap_min"]) * foot_vxy).sum(-1) * active
        if cf.w_foot_colli != 0.0:
            # BPTT-adapted Foot-collision penalty (arXiv:2603.07928v2 Eq. 4-6):
            # detach horizontal approach velocity & distance factor (blocks v_xy->0 braking shortcut),
            # multiply by differentiable vertical clearance relu(h_obs + margin - sole_min_z) so BPTT
            # lifts the lowest sole point (toe/heel under AMP pitch) without braking.
            fp_xy = ctx["fp"][..., :2].detach()
            sole_min_z = ctx.get("sole_min_z", ctx["fp"][..., 2])
            sole_z_d = sole_min_z.detach()
            vxy_d = foot_vel_w[..., :2].detach()
            vnorm_d = vxy_d.norm(dim=-1)
            cmd_xy = command[..., :2].detach()
            cmd_spd_d = cmd_xy.norm(dim=-1)
            u_cmd_b = cmd_xy / cmd_spd_d.clamp(min=1e-4).unsqueeze(-1)
            u_cmd_w = (yaw_mat(base_rot_mat_w.detach())[..., :2, :2] @ u_cmd_b.unsqueeze(-1)).squeeze(-1)
            u_cmd_w = u_cmd_w.unsqueeze(-2).expand_as(vxy_d)
            u_vel = vxy_d / vnorm_d.clamp(min=1e-4).unsqueeze(-1)
            u_v = torch.where((vnorm_d >= 0.10).unsqueeze(-1), u_vel, u_cmd_w)
            u_lat = torch.stack((-u_v[..., 1], u_v[..., 0]), dim=-1)
            p_shape = (1,) * (fp_xy.ndim - 1) + (-1, 1)
            hm = self.terrain.hm
            h_under = hm.query_nearest(fp_xy)
            if cf.foot_colli_mode == "ttc":
                r_foot_colli = self._foot_colli_ttc(
                    ctx, fp_xy, sole_min_z, vnorm_d, cmd_spd_d, u_v, u_lat, h_under, contact
                ) * active
            else:
                pts_fc = (
                    fp_xy.unsqueeze(-2)
                    + (self.fc_d * self.fc_cos).view(p_shape) * u_v.unsqueeze(-2)
                    + (self.fc_d * self.fc_sin).view(p_shape) * u_lat.unsqueeze(-2)
                )
                indices = hm.nearest_indices(pts_fc)
                h_pts = hm.h[indices]
                s_pts = self.hm_slope[indices]
                # If airborne foot stalls right against a vertical wall (d <= 14cm), keep firing via cmd_spd fallback
                stalled_air = ((vnorm_d < 0.15) & (ctx["clear"].detach() > 0.02) & (cmd_spd_d.unsqueeze(-1) > 0.05)).float()
                v_fallback = cmd_spd_d.clamp(max=0.6).unsqueeze(-1).expand_as(vnorm_d)
                v_eff = vnorm_d.unsqueeze(-1) + (
                    (v_fallback - vnorm_d).clamp(min=0.0).unsqueeze(-1)
                    * stalled_air.unsqueeze(-1)
                    * self.fc_near_wall.view(p_shape[:-1])
                )
                p_colli = (v_eff * self.fc_cos.view(p_shape[:-1])).clamp(min=0.0)
                d_colli = self.fc_d_factor.view(p_shape[:-1])
                valid = (
                    (s_pts > cf.foot_colli_slope)
                    & (h_pts > (h_under.unsqueeze(-1) + 0.025))
                    & ((h_pts + cf.foot_colli_margin) > sole_z_d.unsqueeze(-1))
                ).float()
                score = valid * p_colli * d_colli * torch.relu(h_pts + cf.foot_colli_margin - sole_z_d.unsqueeze(-1))
                idx_star = score.argmax(dim=-1, keepdim=True)
                w_star = (valid * p_colli * d_colli).gather(-1, idx_star).squeeze(-1).detach()
                h_star = h_pts.gather(-1, idx_star).squeeze(-1).detach()
                r_foot_colli = (w_star * torch.relu(h_star + cf.foot_colli_margin - sole_min_z)).sum(-1) * active
        else:
            r_foot_colli = torch.zeros_like(r_clearance)
        if cf.w_toe_wall != 0.0:
            r_toe_wall = self._toe_wall(ctx, contact) * active
        else:
            r_toe_wall = torch.zeros_like(r_clearance)
        r_slip = ((foot_vel_w[..., :2] ** 2).sum(-1) * contact).sum(-1) * active
        r_bav = (base_ang_vel_w[..., :2] ** 2).sum(-1)

        cl, cr = contact[..., 0], contact[..., 1]
        walking = (speed > 0.2).float()
        r_gait = walking * (cl * (1.0 - cr) + cr * (1.0 - cl) - 2.0 * (1.0 - cl) * (1.0 - cr))

        r_foothold = (contact * ctx["unsup"].sum(-1)).sum(-1)
        r_still = stand.squeeze(-1) * (1.0 - contact).sum(-1)

        dev_abs = (joint_pos - self.default_q).abs()
        r_dev_joints = (
            cf.w_dev_waist * (dev_abs * self.m_waist).sum(-1)
            + cf.w_dev_hip * (dev_abs * self.m_hip).sum(-1)
            + cf.w_dev_arms * (dev_abs * self.m_arms).sum(-1)
            + cf.w_dev_arm_side * (dev_abs * self.m_arm_side).sum(-1)
        )
        r_edge = (contact * ctx["edge"]).sum(-1)
        r_flat = (contact * ctx["flat"]).sum(-1)
        speed_b = torch.sqrt((v_b[..., :2] ** 2).sum(-1) + 1e-6)
        r_overspeed = torch.relu(speed_b - command[..., :2].detach().norm(dim=-1) - 0.1) ** 2
        r_torso_roll = g_torso[..., 1] ** 2
        r_torso_roll_rate = (w_b[..., 0] + (joint_vel * self.m_waist_roll).sum(-1)) ** 2
        if cf.impact_n_down > cf.impact_n:
            _, _, w_down = self.amp_expert_weights(ctx)
            impact_thresh = (cf.impact_n + (cf.impact_n_down - cf.impact_n) * w_down).unsqueeze(-1)
        else:
            impact_thresh = cf.impact_n
        r_impact = (torch.relu(ctx["ff"] - impact_thresh) / 100.0).sum(-1)

        task = (
            cf.w_lin * r_lin
            + cf.w_ang * r_ang
            + cf.w_overspeed * r_overspeed
            + cf.w_foothold * r_foothold
            + cf.w_edge * r_edge
            + cf.w_flat * r_flat
            + cf.w_clearance * r_clearance
            + cf.w_foot_colli * r_foot_colli
            + cf.w_toe_wall * r_toe_wall
        )
        reg = (
            cf.w_impact * r_impact
            + cf.w_upright * r_upright
            + cf.w_pose * r_pose
            + cf.w_limits * r_limits
            + cf.w_action_rate * r_action_rate
            + cf.w_slip * r_slip
            + cf.w_body_ang_vel * r_bav
            + cf.w_gait * r_gait
            + cf.w_still * r_still
            + r_dev_joints
            + cf.w_torso_roll * r_torso_roll
            + cf.w_torso_roll_rate * r_torso_roll_rate
            + r_extra
        )
        return task * dt, reg * dt

    def reward(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        contact: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        command: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        task, reg = self.reward_components(state, ctx, contact, action, last_action, command, dt)
        return task + reg

    def lava_hit(self, foot_pos_w: torch.Tensor, clear: torch.Tensor) -> torch.Tensor:
        lava = self.terrain.hm.query_lava(foot_pos_w[..., :2])
        return ((lava > 0.5) & (clear < self.cfg.lava_clear)).any(-1)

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
        if self.cfg.term_hole > 0:
            alive = alive * torch.sigmoid((ctx["hole"] - self.cfg.term_hole) / tz)
        if self.cfg.lava_clear > 0:
            lava = self.terrain.hm.query_lava(ctx["fp"][..., :2])
            alive = alive * (1.0 - lava * torch.sigmoid((self.cfg.lava_clear - ctx["clear"]) / tz)).prod(-1)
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
