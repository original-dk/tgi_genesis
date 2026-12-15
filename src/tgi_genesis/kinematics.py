"""Differentiable forward kinematics of Unitree G1 built from its MuJoCo MJCF.

Computes foot site positions/velocities, selected body poses, kinematic chain joint masks,
and hinge frames (axis and origin in world frame) for exact contact-wrench Jacobians J^T W.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .g1 import FOOT_SITES, TRACKED_BODIES
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class G1Kinematics:
    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: list[str] | tuple[str, ...],
        device: str | torch.device,
        site_names: tuple[str, ...] = FOOT_SITES,
        body_names: tuple[str, ...] = TRACKED_BODIES,
    ):
        self.device = device
        joint_id_by_name: dict[str, int] = {}
        for i in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
            joint_id_by_name[name] = joint_id_by_name[name.split("/")[-1]] = i

        self.body_joint: dict[int, tuple[int, torch.Tensor]] = {}
        for joint_index, name in enumerate(joint_names):
            mj_joint = joint_id_by_name[name]
            assert model.jnt_type[mj_joint] == mujoco.mjtJoint.mjJNT_HINGE
            assert np.allclose(model.jnt_pos[mj_joint], 0.0), name
            self.body_joint[int(model.jnt_bodyid[mj_joint])] = (
                joint_index,
                torch.tensor(model.jnt_axis[mj_joint], dtype=torch.float32, device=device),
            )

        free_joints = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free_joints) == 1, "Expected exactly one floating base joint"
        self.root = int(model.jnt_bodyid[free_joints[0]])
        self.model_parent = np.array(model.body_parentid)

        def body_id(name: str) -> int:
            for i in range(model.nbody):
                candidate = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                if candidate == name or (candidate and candidate.endswith("/" + name)):
                    return i
            raise KeyError(name)

        def site_id(name: str) -> int:
            for i in range(model.nsite):
                candidate = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i)
                if candidate == name or (candidate and candidate.endswith("/" + name)):
                    return i
            raise KeyError(name)

        self._body_id = body_id

        targets: list[tuple[int, torch.Tensor]] = []
        for site_name in site_names:
            idx = site_id(site_name)
            targets.append(
                (int(model.site_bodyid[idx]), torch.tensor(model.site_pos[idx], dtype=torch.float32, device=device))
            )
        for body_name in body_names:
            targets.append((body_id(body_name), torch.zeros(3, device=device)))
        self.num_sites = len(site_names)
        self.targets = targets

        self.chains: list[list[int]] = []
        for target_body, _ in targets:
            chain: list[int] = []
            cursor = target_body
            while cursor != self.root:
                chain.append(cursor)
                cursor = int(model.body_parentid[cursor])
            self.chains.append(chain[::-1])

        self.body_pos: dict[int, torch.Tensor] = {}
        self.body_rot: dict[int, torch.Tensor] = {}
        for chain in self.chains:
            for b in chain:
                if b not in self.body_pos:
                    self.body_pos[b] = torch.tensor(model.body_pos[b], dtype=torch.float32, device=device)
                    self.body_rot[b] = quat_to_mat(
                        torch.tensor(model.body_quat[b], dtype=torch.float32, device=device)
                    )

        self.joint_body = {joint_index: b for b, (joint_index, _) in self.body_joint.items()}
        self.num_joints = len(joint_names)
        self.joint_chains: list[list[int]] = []
        for joint_index in range(self.num_joints):
            cursor = self.joint_body[joint_index]
            chain = []
            while cursor != self.root:
                chain.append(cursor)
                cursor = int(model.body_parentid[cursor])
            self.joint_chains.append(chain[::-1])
            for b in chain:
                if b not in self.body_pos:
                    self.body_pos[b] = torch.tensor(model.body_pos[b], dtype=torch.float32, device=device)
                    self.body_rot[b] = quat_to_mat(
                        torch.tensor(model.body_quat[b], dtype=torch.float32, device=device)
                    )

        lower_limits = np.zeros(self.num_joints, dtype=np.float32)
        upper_limits = np.zeros(self.num_joints, dtype=np.float32)
        for joint_index, name in enumerate(joint_names):
            mj_joint = joint_id_by_name[name]
            lower_limits[joint_index], upper_limits[joint_index] = model.jnt_range[mj_joint]
        self.joint_pos_lower_limit = torch.tensor(lower_limits, dtype=torch.float32, device=device)
        self.joint_pos_upper_limit = torch.tensor(upper_limits, dtype=torch.float32, device=device)

        key_body_names = (
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        )
        self.key_chains: list[list[int]] = []
        for kname in key_body_names:
            kb = body_id(kname)
            chain = []
            cursor = kb
            while cursor != self.root:
                chain.append(cursor)
                cursor = int(model.body_parentid[cursor])
            self.key_chains.append(chain[::-1])
            for b in chain:
                if b not in self.body_pos:
                    self.body_pos[b] = torch.tensor(model.body_pos[b], dtype=torch.float32, device=device)
                    self.body_rot[b] = quat_to_mat(
                        torch.tensor(model.body_quat[b], dtype=torch.float32, device=device)
                    )

    def key_positions(
        self, base_pos_w: torch.Tensor, base_rot_mat_w: torch.Tensor, joint_pos: torch.Tensor
    ) -> torch.Tensor:
        """World positions ``(..., 4, 3)`` of (L/R ankle_roll_link, L/R wrist_yaw_link) for InstantAMP."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        out: list[torch.Tensor] = []
        for chain in self.key_chains:
            rot_b, pos_b = base_rot_mat_w, base_pos_w
            for b in chain:
                if b in cache:
                    rot_b, pos_b = cache[b]
                    continue
                pos_b = pos_b + mv3(rot_b, self.body_pos[b])
                rot_b = mm3(rot_b, self.body_rot[b])
                if b in self.body_joint:
                    k, axis = self.body_joint[b]
                    rot_b = mm3(rot_b, axis_angle_to_mat(axis, joint_pos[..., k]))
                cache[b] = (rot_b, pos_b)
            out.append(pos_b)
        return torch.stack(out, dim=-2)

    def soft_joint_limits(self, factor: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
        center = 0.5 * (self.joint_pos_lower_limit + self.joint_pos_upper_limit)
        half_span = 0.5 * (self.joint_pos_upper_limit - self.joint_pos_lower_limit) * factor
        return center - half_span, center + half_span

    def joint_mask(self, body_names: tuple[str, ...] | list[str]) -> torch.Tensor:
        """(n_bodies, n_joints): 1.0 where joint lies on the kinematic chain from root to body."""
        mask = torch.zeros(len(body_names), self.num_joints, device=self.device)
        for i, name in enumerate(body_names):
            cursor = self._body_id(name)
            while cursor != self.root:
                if cursor in self.body_joint:
                    mask[i, self.body_joint[cursor][0]] = 1.0
                cursor = int(self.model_parent[cursor])
        return mask

    def joint_frames(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """World-frame axis and origin of every hinge joint: (..., num_joints, 3) each."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
        axes: list[torch.Tensor | None] = [None] * self.num_joints
        origins: list[torch.Tensor | None] = [None] * self.num_joints
        for joint_index, chain in enumerate(self.joint_chains):
            rot_b, pos_b = base_rot_mat_w, base_pos_w
            for b in chain:
                if b in cache:
                    rot_b, pos_b, _ = cache[b]
                    continue
                pos_b = pos_b + mv3(rot_b, self.body_pos[b])
                rot_b = mm3(rot_b, self.body_rot[b])
                axis_w = None
                if b in self.body_joint:
                    k, axis = self.body_joint[b]
                    axis_w = mv3(rot_b, axis)
                    rot_b = mm3(rot_b, axis_angle_to_mat(axis, joint_pos[..., k]))
                cache[b] = (rot_b, pos_b, axis_w)
            last = cache[chain[-1]]
            axes[joint_index], origins[joint_index] = last[2], last[1]
        return torch.stack(axes, dim=-2), torch.stack(origins, dim=-2)

    def forward_poses(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pose-only FK (no velocities/cross products): returns ``(site_pos, body_rot, body_pos)``."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        site_pos_out: list[torch.Tensor] = []
        body_rot_out: list[torch.Tensor] = []
        body_pos_out: list[torch.Tensor] = []

        for target_idx, ((_, local_offset), chain) in enumerate(zip(self.targets, self.chains)):
            rot_b, pos_b = base_rot_mat_w, base_pos_w
            for b in chain:
                if b in cache:
                    rot_b, pos_b = cache[b]
                    continue
                pos_b = pos_b + mv3(rot_b, self.body_pos[b])
                rot_b = mm3(rot_b, self.body_rot[b])
                if b in self.body_joint:
                    k, axis = self.body_joint[b]
                    rot_b = mm3(rot_b, axis_angle_to_mat(axis, joint_pos[..., k]))
                cache[b] = (rot_b, pos_b)

            world_pos = pos_b + mv3(rot_b, local_offset)
            if target_idx < self.num_sites:
                site_pos_out.append(world_pos)
            else:
                body_rot_out.append(rot_b)
                body_pos_out.append(world_pos)

        return (
            torch.stack(site_pos_out, dim=-2),
            torch.stack(body_rot_out, dim=-3),
            torch.stack(body_pos_out, dim=-2),
        )

    def foot_velocities(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        base_lin_vel_w: torch.Tensor,
        base_ang_vel_w: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> torch.Tensor:
        """World linear velocities ``(..., num_sites, 3)`` of foot sites only (for batched foot_slip)."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[int]]] = {}
        site_vel_out: list[torch.Tensor] = []

        for (_, local_offset), chain in zip(self.targets[: self.num_sites], self.chains[: self.num_sites]):
            rot_b, pos_b = base_rot_mat_w, base_pos_w
            axes_w: list[torch.Tensor] = []
            origins: list[torch.Tensor] = []
            joints: list[int] = []
            for b in chain:
                if b in cache:
                    rot_b, pos_b, axes_w, origins, joints = cache[b]
                    continue
                pos_b = pos_b + mv3(rot_b, self.body_pos[b])
                rot_b = mm3(rot_b, self.body_rot[b])
                axes_w, origins, joints = list(axes_w), list(origins), list(joints)
                if b in self.body_joint:
                    k, axis = self.body_joint[b]
                    axes_w.append(mv3(rot_b, axis))
                    origins.append(pos_b)
                    joints.append(k)
                    rot_b = mm3(rot_b, axis_angle_to_mat(axis, joint_pos[..., k]))
                cache[b] = (rot_b, pos_b, axes_w, origins, joints)

            world_pos = pos_b + mv3(rot_b, local_offset)
            vel = base_lin_vel_w + torch.cross(base_ang_vel_w, world_pos - base_pos_w, dim=-1)
            for axis_w, origin_w, k in zip(axes_w, origins, joints):
                vel = vel + joint_vel[..., k : k + 1] * torch.cross(axis_w, world_pos - origin_w, dim=-1)
            site_vel_out.append(vel)

        return torch.stack(site_vel_out, dim=-2)

    def forward(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        base_lin_vel_w: torch.Tensor,
        base_ang_vel_w: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (site_pos, site_vel, body_rot, body_pos) for foot sites and tracked bodies."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[int]]] = {}
        site_pos_out: list[torch.Tensor] = []
        site_vel_out: list[torch.Tensor] = []
        body_rot_out: list[torch.Tensor] = []
        body_pos_out: list[torch.Tensor] = []

        for target_idx, ((_, local_offset), chain) in enumerate(zip(self.targets, self.chains)):
            rot_b, pos_b = base_rot_mat_w, base_pos_w
            axes_w: list[torch.Tensor] = []
            origins: list[torch.Tensor] = []
            joints: list[int] = []
            for b in chain:
                if b in cache:
                    rot_b, pos_b, axes_w, origins, joints = cache[b]
                    continue
                pos_b = pos_b + mv3(rot_b, self.body_pos[b])
                rot_b = mm3(rot_b, self.body_rot[b])
                axes_w, origins, joints = list(axes_w), list(origins), list(joints)
                if b in self.body_joint:
                    k, axis = self.body_joint[b]
                    axes_w.append(mv3(rot_b, axis))
                    origins.append(pos_b)
                    joints.append(k)
                    rot_b = mm3(rot_b, axis_angle_to_mat(axis, joint_pos[..., k]))
                cache[b] = (rot_b, pos_b, axes_w, origins, joints)

            world_pos = pos_b + mv3(rot_b, local_offset)
            if target_idx < self.num_sites:
                vel = base_lin_vel_w + torch.cross(base_ang_vel_w, world_pos - base_pos_w, dim=-1)
                for axis_w, origin_w, k in zip(axes_w, origins, joints):
                    vel = vel + joint_vel[..., k : k + 1] * torch.cross(axis_w, world_pos - origin_w, dim=-1)
                site_pos_out.append(world_pos)
                site_vel_out.append(vel)
            else:
                body_rot_out.append(rot_b)
                body_pos_out.append(world_pos)

        return (
            torch.stack(site_pos_out, dim=-2),
            torch.stack(site_vel_out, dim=-2),
            torch.stack(body_rot_out, dim=-3),
            torch.stack(body_pos_out, dim=-2),
        )
