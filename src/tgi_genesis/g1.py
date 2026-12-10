"""Unitree G1 (29 DoF) robot constants, actuator gains, joint ordering, and left-right mirror maps."""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
G1_MJCF_PATH = str(ASSETS_DIR / "g1_kinematics.xml")

CONTACT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_SITES = ("left_foot", "right_foot")
TRACKED_BODIES = ("torso_link", "left_ankle_roll_link", "right_ankle_roll_link")
SOLE_HALF = (0.093, 0.04)  # half length (x), half width (y) of the sole around the foot site

NUM_JOINTS = 29
NUM_FEET = len(CONTACT_BODIES)
STATE_DIM = 3 + 4 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # p, quat(wxyz), v_w, w_w, q, qd
# foot friction (1), torso com offset (3), encoder bias (29),
# joint friction loss (1), joint damping (1), armature scale (1), actuation lag (1), torso added mass (1)
XI_DIM = 1 + 3 + NUM_JOINTS + 5
XI_NORM_DIM = 9
MAX_LAG_STEPS = 4  # up to 4 physics steps of 5 ms = 20 ms actuation latency
ACTION_SCALE = 0.25
ACTION_CLIP = 10.0

CONTROL_DT = 0.02
DECIMATION = 4
PHYSICS_DT = CONTROL_DT / DECIMATION

# MJCF depth-first joint order (matching g1_kinematics.xml)
G1_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Isaac Lab / FPM breadth-first joint order (used in policy observations & actions for parity with upstream TGI)
ISAAC_JOINTS = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

# Default standing pose from upstream fpm/tgi G1 configuration
DEFAULT_JOINT_POS_PATTERNS = {
    ".*_hip_pitch_joint": -0.18,
    ".*_knee_joint": 0.40,
    ".*_ankle_pitch_joint": -0.22,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
    ".*": 0.0,
}

# Motor parameters (effort limit, velocity limit, armature) matching fpm/assets/__init__.py
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0

_M5020 = (25.0, 37.0, ARMATURE_5020)
_M4010 = (5.0, 22.0, ARMATURE_4010)
JOINT_MOTORS = {
    "hip_pitch": (88.0, 32.0, ARMATURE_7520_14),
    "hip_roll": (139.0, 20.0, ARMATURE_7520_22),
    "hip_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "knee": (139.0, 20.0, ARMATURE_7520_22),
    "ankle_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "ankle_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_yaw": (88.0, 32.0, ARMATURE_7520_14),
    "waist_roll": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "waist_pitch": (50.0, 37.0, 2.0 * ARMATURE_5020),
    "shoulder_pitch": _M5020,
    "shoulder_roll": _M5020,
    "shoulder_yaw": _M5020,
    "elbow": _M5020,
    "wrist_roll": _M5020,
    "wrist_pitch": _M4010,
    "wrist_yaw": _M4010,
}

POSE_STD = {
    "std_standing": {".*": 0.05},
    "std_walking": {
        ".*hip_pitch.*": 0.3,
        ".*hip_roll.*": 0.15,
        ".*hip_yaw.*": 0.15,
        ".*knee.*": 0.35,
        ".*ankle_pitch.*": 0.25,
        ".*ankle_roll.*": 0.1,
        ".*waist_yaw.*": 0.2,
        ".*waist_roll.*": 0.08,
        ".*waist_pitch.*": 0.1,
        ".*shoulder_pitch.*": 0.15,
        ".*shoulder_roll.*": 0.15,
        ".*shoulder_yaw.*": 0.1,
        ".*elbow.*": 0.15,
        ".*wrist.*": 0.3,
    },
    "std_running": {
        ".*hip_pitch.*": 0.5,
        ".*hip_roll.*": 0.2,
        ".*hip_yaw.*": 0.2,
        ".*knee.*": 0.6,
        ".*ankle_pitch.*": 0.35,
        ".*ankle_roll.*": 0.15,
        ".*waist_yaw.*": 0.3,
        ".*waist_roll.*": 0.08,
        ".*waist_pitch.*": 0.2,
        ".*shoulder_pitch.*": 0.5,
        ".*shoulder_roll.*": 0.2,
        ".*shoulder_yaw.*": 0.15,
        ".*elbow.*": 0.35,
        ".*wrist.*": 0.3,
    },
}

# Observation & foothold-scan layout constants
PROPRIO_DIM = 3 + 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS + NUM_JOINTS  # 99
SYSTEM_STATE_DIM = 3 + 3 + 3 + 3 + NUM_JOINTS + NUM_JOINTS  # 70
PATCH_N = 7
SCAN_RES = 0.05
SCAN_SIZE = (1.6, 1.0)
SCAN_OFFSET = 0.5
FOOTHOLD_SCAN_DIM = 2 * (2 + PATCH_N**2)  # 102
CORRIDOR_BINS = 8
CORRIDOR_SCAN_DIM = 2 * CORRIDOR_BINS  # 16 (per-foot forward swing-corridor max-height profile)
CORRIDOR_NOISE = 0.02
EXTRA_OBS_DIM = FOOTHOLD_SCAN_DIM + CORRIDOR_SCAN_DIM  # 118
TERRAIN_ID_NAMES = (
    "flat",
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "boxes",
    "random_rough",
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "pit",
    "stepping_stones",
    "stepping_stones_flat",
    "pit_step",
    "hurdles",
)
NUM_TERRAIN_IDS = len(TERRAIN_ID_NAMES)  # 12
TERRAIN_NAME_TO_ID = {name: idx for idx, name in enumerate(TERRAIN_ID_NAMES)}
TERRAIN_NAME_TO_ID["thin_hurdles"] = TERRAIN_NAME_TO_ID["hurdles"]
TERRAIN_EXTRA_OBS_DIM = EXTRA_OBS_DIM + NUM_TERRAIN_IDS  # 130
POLICY_OBS_DIM = PROPRIO_DIM + FOOTHOLD_SCAN_DIM  # 201
BOOTSTRAP_FOOTHOLDS = ((0.0, 0.1), (0.0, -0.1))

LIN_VEL_NOISE = 0.15
ANG_VEL_NOISE = 0.2
GRAV_NOISE = 0.05
QPOS_NOISE = 0.01
QVEL_NOISE = 1.5
SCAN_NOISE = 0.1
ANG_VEL_SCALE = 0.2
QVEL_SCALE = 0.05
XY_DRIFT = 0.05
Z_DRIFT = 0.05


def motor_of(joint_name: str) -> tuple[float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def joint_stiffness(joint_name: str) -> float:
    return motor_of(joint_name)[2] * NATURAL_FREQ**2


def joint_damping(joint_name: str) -> float:
    return 2.0 * DAMPING_RATIO * motor_of(joint_name)[2] * NATURAL_FREQ


def joint_effort_limit(joint_name: str) -> float:
    return motor_of(joint_name)[0]


def joint_armature(joint_name: str) -> float:
    return motor_of(joint_name)[2]


def match_values(patterns: dict[str, float], names: list[str] | tuple[str, ...]) -> list[float]:
    """Value of the first regex in ``patterns`` that fully matches each name."""
    matched: list[float] = []
    for name in names:
        values = [val for pat, val in patterns.items() if re.fullmatch(pat, name)]
        if not values:
            raise KeyError(f"No regex pattern matched joint name {name!r}")
        matched.append(values[0])
    return matched


def default_joint_pos_list(joint_names: list[str] | tuple[str, ...] = G1_JOINT_NAMES) -> list[float]:
    return match_values(DEFAULT_JOINT_POS_PATTERNS, joint_names)


class JointMap:
    """Permutations between MJCF joint order and Isaac/FPM policy joint order."""

    def __init__(self, mj_joints: list[str] | tuple[str, ...], device: str | torch.device):
        assert sorted(mj_joints) == sorted(ISAAC_JOINTS)
        self.mj_to_isaac_idx = torch.tensor([mj_joints.index(name) for name in ISAAC_JOINTS], device=device)
        self.isaac_to_mj_idx = torch.tensor([ISAAC_JOINTS.index(name) for name in mj_joints], device=device)

    def to_isaac(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[..., self.mj_to_isaac_idx]

    def to_mj(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[..., self.isaac_to_mj_idx]


# Left/right mirror permutation and signs in Isaac joint order
_JOINT_PAIRS = (
    (0, 1, 1.0),
    (3, 4, -1.0),
    (6, 7, -1.0),
    (9, 10, 1.0),
    (11, 12, 1.0),
    (13, 14, 1.0),
    (15, 16, -1.0),
    (17, 18, -1.0),
    (19, 20, -1.0),
    (21, 22, 1.0),
    (23, 24, -1.0),
    (25, 26, 1.0),
    (27, 28, -1.0),
)
_JOINT_SINGLES = ((2, -1.0), (5, -1.0), (8, 1.0))
JOINT_PERM = list(range(NUM_JOINTS))
JOINT_SIGN = [1.0] * NUM_JOINTS
for _a, _b, _s in _JOINT_PAIRS:
    JOINT_PERM[_a], JOINT_PERM[_b] = _b, _a
    JOINT_SIGN[_a] = JOINT_SIGN[_b] = _s
for _i, _s in _JOINT_SINGLES:
    JOINT_SIGN[_i] = _s


def mirror_joints(values: torch.Tensor) -> torch.Tensor:
    signs = values.new_tensor(JOINT_SIGN)
    return values[..., JOINT_PERM] * signs


def mirror_proprio(proprio: torch.Tensor) -> torch.Tensor:
    """Mirror the 99-dim proprioceptive policy observation (Isaac joint order)."""
    s_lin = proprio.new_tensor((1.0, -1.0, 1.0))
    s_ang = proprio.new_tensor((-1.0, 1.0, -1.0))
    s_cmd = proprio.new_tensor((1.0, -1.0, -1.0))
    return torch.cat(
        (
            proprio[..., 0:3] * s_lin,
            proprio[..., 3:6] * s_ang,
            proprio[..., 6:9] * s_lin,
            proprio[..., 9:12] * s_cmd,
            mirror_joints(proprio[..., 12:41]),
            mirror_joints(proprio[..., 41:70]),
            mirror_joints(proprio[..., 70:99]),
        ),
        dim=-1,
    )


def mirror_scan(scan: torch.Tensor) -> torch.Tensor:
    """Mirror foothold scan (+ optional per-foot swing-corridor scan): swap feet, negate y, flip patches."""
    stride = 2 + PATCH_N * PATCH_N
    fh_scan = scan[..., :FOOTHOLD_SCAN_DIM]
    left_foot, right_foot = fh_scan[..., :stride], fh_scan[..., stride:]
    mirrored = []
    for source in (right_foot, left_foot):
        patch = (
            source[..., 2:]
            .reshape(*source.shape[:-1], PATCH_N, PATCH_N)
            .flip(-1)
            .reshape(*source.shape[:-1], PATCH_N * PATCH_N)
        )
        mirrored.append(torch.cat((source[..., 0:1], -source[..., 1:2], patch), dim=-1))
    out = torch.cat(mirrored, dim=-1)
    if scan.shape[-1] > FOOTHOLD_SCAN_DIM:
        corr = scan[..., FOOTHOLD_SCAN_DIM:EXTRA_OBS_DIM]
        half = corr.shape[-1] // 2
        out = torch.cat((out, corr[..., half:], corr[..., :half]), dim=-1)
    if scan.shape[-1] > EXTRA_OBS_DIM:
        # Terrain type one-hot ID is left-right symmetric.
        out = torch.cat((out, scan[..., EXTRA_OBS_DIM:]), dim=-1)
    return out
