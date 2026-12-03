"""Batched differentiable rotation utilities (wxyz quaternions, rotation matrices acting on column vectors)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mm3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b


def mv3(a: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return (a @ vector.unsqueeze(-1)).squeeze(-1)


def quat_to_mat(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternion (..., 4) to rotation matrix (..., 3, 3)."""
    quaternion = F.normalize(quaternion, dim=-1)
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quaternion.shape[:-1] + (3, 3))


def mat_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """Robust rotation matrix (..., 3, 3) -> wxyz quaternion (..., 4) with w >= 0."""
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    candidates = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
            torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
            torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
            torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
        ),
        dim=-2,
    )
    index = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    quaternion = torch.gather(candidates, -2, index[..., None, None].expand(index.shape + (1, 4))).squeeze(-2)
    quaternion = F.normalize(quaternion, dim=-1)
    return quaternion * torch.where(quaternion[..., :1] < 0, -1.0, 1.0)


def skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(vector.shape[:-1] + (3, 3))


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation matrix for a unit axis (3,) and batched angle (...)."""
    skew_axis = skew(axis)
    sin_a = torch.sin(angle)[..., None, None]
    cos_a = torch.cos(angle)[..., None, None]
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
    return eye + sin_a * skew_axis + (1.0 - cos_a) * (skew_axis @ skew_axis)


def so3_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Exponential map on SO(3), smooth at zero."""
    theta_sq = (rotvec * rotvec).sum(-1, keepdim=True).unsqueeze(-1)
    theta = torch.sqrt(theta_sq + 1e-12)
    small = theta_sq < 1e-8
    coef_a = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta)
    coef_b = torch.where(small, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12))
    skew_v = skew(rotvec)
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand_as(skew_v)
    return eye + coef_a * skew_v + coef_b * (skew_v @ skew_v)


def so3_log(matrix: torch.Tensor) -> torch.Tensor:
    """Logarithmic map on SO(3) via trace/acos, smooth near zero."""
    trace = matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2]
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(cos_theta)
    vee = torch.stack(
        (
            matrix[..., 2, 1] - matrix[..., 1, 2],
            matrix[..., 0, 2] - matrix[..., 2, 0],
            matrix[..., 1, 0] - matrix[..., 0, 1],
        ),
        dim=-1,
    )
    scale = torch.where(theta < 1e-4, 0.5 + theta * theta / 12.0, theta / (2.0 * torch.sin(theta)))
    return scale.unsqueeze(-1) * vee


def yaw_mat(rotation_matrix: torch.Tensor) -> torch.Tensor:
    """Pure-yaw rotation sharing the heading of ``rotation_matrix``."""
    yaw = torch.atan2(rotation_matrix[..., 1, 0], rotation_matrix[..., 0, 0])
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(cos_y), torch.ones_like(cos_y)
    return torch.stack((cos_y, -sin_y, zero, sin_y, cos_y, zero, zero, zero, one), -1).reshape(
        rotation_matrix.shape[:-2] + (3, 3)
    )


def mat_to_6d(rotation_matrix: torch.Tensor) -> torch.Tensor:
    """Continuous 6D rotation representation (first two columns flattened)."""
    return rotation_matrix[..., :, :2].flatten(-2)
