"""Tests for SO(3) rotation utilities and differentiable G1 kinematics vs MuJoCo."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from tgi_genesis.g1 import CONTACT_BODIES, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.rotations import mat_to_quat, quat_to_mat, so3_exp, so3_log, yaw_mat


def test_rotation_roundtrips():
    torch.manual_seed(0)
    rotvec = 0.5 * torch.randn(32, 3)
    mat = so3_exp(rotvec)
    torch.testing.assert_close(so3_log(mat), rotvec, atol=1e-5, rtol=1e-5)

    quat = mat_to_quat(mat)
    torch.testing.assert_close(quat_to_mat(quat), mat, atol=1e-5, rtol=1e-5)

    yaw = yaw_mat(mat)
    # Yaw matrix is orthogonal and keeps z axis fixed
    torch.testing.assert_close(yaw @ yaw.transpose(-1, -2), torch.eye(3).expand_as(yaw), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(yaw[:, :, 2], torch.tensor([0.0, 0.0, 1.0]).expand(32, 3), atol=1e-6, rtol=1e-6)


def test_g1_kinematics_matches_mujoco_and_is_differentiable():
    model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
    data = mujoco.MjData(model)
    kin = G1Kinematics(model, G1_JOINT_NAMES, device="cpu")

    rng = np.random.default_rng(42)
    base_pos = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
    base_pos[2] = 0.85
    rotvec = rng.uniform(-0.3, 0.3, size=3).astype(np.float32)
    base_rot = so3_exp(torch.from_numpy(rotvec))
    base_quat = mat_to_quat(base_rot).numpy()
    q = rng.uniform(-0.3, 0.3, size=NUM_JOINTS).astype(np.float32)

    data.qpos[:3] = base_pos
    data.qpos[3:7] = base_quat
    data.qpos[7 : 7 + NUM_JOINTS] = q
    mujoco.mj_forward(model, data)

    p_t = torch.from_numpy(base_pos).unsqueeze(0).requires_grad_(True)
    r_t = base_rot.unsqueeze(0)
    v_t = torch.zeros(1, 3)
    w_t = torch.zeros(1, 3)
    q_t = torch.from_numpy(q).unsqueeze(0).requires_grad_(True)
    qd_t = torch.zeros(1, NUM_JOINTS)

    site_pos, _site_vel, body_rot, body_pos = kin.forward(p_t, r_t, v_t, w_t, q_t, qd_t)

    left_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    right_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    torch.testing.assert_close(site_pos[0, 0], torch.from_numpy(data.site_xpos[left_site_id]).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(site_pos[0, 1], torch.from_numpy(data.site_xpos[right_site_id]).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(body_pos[0, 0], torch.from_numpy(data.xpos[torso_id]).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        body_rot[0, 0], torch.from_numpy(data.xmat[torso_id].reshape(3, 3)).float(), atol=1e-5, rtol=1e-5
    )

    # Check differentiability and joint mask
    (site_pos.sum() + body_pos.sum()).backward()
    assert p_t.grad is not None and torch.isfinite(p_t.grad).all()
    assert q_t.grad is not None and torch.isfinite(q_t.grad).all() and q_t.grad.abs().sum() > 0

    jmask = kin.joint_mask(CONTACT_BODIES)
    assert jmask.shape == (2, NUM_JOINTS)
    assert int(jmask[0].sum()) == 6  # 6 left leg joints
    assert int(jmask[1].sum()) == 6  # 6 right leg joints
