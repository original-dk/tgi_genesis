"""Geometry and gradients for the thin-plank landing penalty."""

from __future__ import annotations

import mujoco
import torch

from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import FootholdScan, MDP, RewardConfig


def plank_heightmap() -> HeightMap:
    heights = torch.zeros(32, 32)
    heights[10, 8:13] = 0.10
    heights[20:23, 8:13] = 0.10
    return HeightMap(heights, (0.0, 0.0), 0.04)


def expected_penalty(distance: torch.Tensor) -> torch.Tensor:
    return 0.01 * torch.nn.functional.softplus((0.15 - distance) / 0.01)


def test_foothold_scan_uses_the_edge_in_the_direction_of_motion():
    scan = FootholdScan(plank_heightmap(), "cpu")
    xy = torch.tensor(
        [
            [0.285, 0.40], [0.255, 0.40], [0.515, 0.40], [0.515, 0.40],
            [0.40, 0.205], [0.40, 0.205], [0.285, 0.40], [0.285, 0.40],
            [0.35, 0.25], [0.35, 0.25],
            [0.34, 0.40], [0.46, 0.40], [0.36, 0.40],
        ],
    ).unsqueeze(1)
    velocity = torch.tensor(
        [
            [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0],
            [0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0],
            [1.0, 0.0], [1.0, 1.0],
            [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0],
        ],
    )
    torso_rot = torch.eye(3).repeat(len(xy), 1, 1)
    torso_rot[7] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    penalty = scan.leading_edge_penalty(xy, torso_rot, velocity, height_threshold=0.03).squeeze(-1)
    miss = torch.inf
    distances = torch.tensor(
        [0.095, 0.125, 0.095, miss, 0.095, miss, miss, 0.095, miss, 0.08 / 2**0.5, 0.04, 0.04, miss]
    )
    torch.testing.assert_close(penalty, expected_penalty(distances))


def test_same_distance_has_same_penalty_when_torso_turns():
    scan = FootholdScan(plank_heightmap(), "cpu")
    xy = torch.tensor([[[0.279, 0.40]], [[0.279, 0.40]], [[0.22, 0.40]]])
    rotation = torch.eye(3).repeat(3, 1, 1)
    rotation[1:, :2, :2] = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / 2**0.5
    velocity = torch.tensor([[0.6, 0.0]]).expand(3, 2)

    penalty = scan.leading_edge_penalty(xy, rotation, velocity, height_threshold=0.03)[:, 0]
    assert penalty[0] > penalty[2] > 0
    torch.testing.assert_close(penalty[0], penalty[1])


def test_leading_edge_detects_a_thin_plank_between_scan_rows():
    hm = plank_heightmap()
    scan = FootholdScan(hm, "cpu")
    xy = torch.tensor(
        [[[0.274, 0.40]], [[0.526, 0.40]], [[0.526, 0.40]], [[0.279, 0.40]], [[0.2795, 0.40]]],
        requires_grad=True,
    )
    velocity = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    row_distances = torch.tensor([0.10, 0.15])
    original_rows = xy[:2] + velocity[:2, None, :] * row_distances[None, :, None]
    torch.testing.assert_close(hm.query_nearest(original_rows), torch.zeros(2, 2))

    penalty = scan.leading_edge_penalty(xy, torch.eye(3).expand(len(xy), 3, 3), velocity, height_threshold=0.03)
    distances = torch.tensor([0.106, 0.106, torch.inf, 0.101, 0.1005])
    torch.testing.assert_close(penalty[:, 0], expected_penalty(distances))
    penalty.sum().backward()
    expected_gradient = torch.sigmoid((0.15 - distances) / 0.01) * torch.tensor([1.0, -1.0, 0.0, 1.0, 1.0])
    torch.testing.assert_close(xy.grad[:, 0, 0], expected_gradient)


def test_height_above_the_foothold_only_gates_the_distance_penalty():
    heights = torch.full((32, 32), 0.125)
    heights[10, 3] = 0.15625
    heights[10, 15] = 0.1875
    heights[10, 27] = 0.25
    scan = FootholdScan(HeightMap(heights, (0.0, 0.0), 0.04), "cpu")
    penalty = scan.leading_edge_penalty(
        torch.tensor([[[0.279, 0.12]], [[0.279, 0.60]], [[0.279, 1.08]]]),
        torch.eye(3).expand(3, 3, 3),
        torch.tensor([[1.0, 0.0]]).expand(3, 2),
        height_threshold=0.03125,
    )
    torch.testing.assert_close(penalty[:, 0], expected_penalty(torch.tensor([torch.inf, 0.101, 0.101])))


def test_thin_plank_landing_penalty_uses_predicted_footholds_without_contact():
    hm = plank_heightmap()
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), G1_JOINT_NAMES, "cpu")
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES))
    lo, hi = kin.soft_joint_limits(0.9)
    terrain = TerrainFeatures(hm, "cpu")
    args = (kin, terrain, default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))
    enabled = MDP(*args, RewardConfig(w_thin_plank_landing=-3.0))
    higher_threshold = MDP(*args, RewardConfig(w_thin_plank_landing=-3.0, foothold_rv_gt_h=0.11))
    baseline = MDP(*args, RewardConfig())
    first_foothold = torch.tensor(
        [
            [0.285, 0.40],
            [0.515, 0.40],
            [0.40, 0.40],
            [0.285, 0.40],
            [0.58, 0.40],
            [0.285, 0.40],
            [0.84, 0.40],
            [0.285, 0.40],
        ],
    )
    second_foothold = torch.tensor([1.10, 0.40]).expand_as(first_foothold)
    batch = len(first_foothold)
    contact = torch.zeros(batch, 2)
    contact[3, 0] = 1.0
    contact[5, 0] = 0.5
    contact.requires_grad_()
    base_velocity = torch.zeros(batch, 3)
    base_velocity[:, 0] = 0.6
    base_velocity[1, 0] = -0.6
    base_velocity[7, 0] = 0.0
    state = (
        torch.tensor([[0.55, 0.35, 0.78]]).expand(batch, 3),
        torch.eye(3).expand(batch, 3, 3),
        base_velocity,
        torch.zeros(batch, 3),
        default_q.expand(batch, NUM_JOINTS),
        torch.zeros(batch, NUM_JOINTS),
    )
    ctx = enabled.context(state)
    footholds_w = torch.stack((first_foothold, second_foothold), dim=1)
    footholds_root = (footholds_w - state[0][..., None, :2]).requires_grad_()
    ctx.update(
        fp=torch.tensor([1.10, 0.40, 0.0]).expand(batch, 2, 3),
        ff=torch.full_like(contact, 2.0),
        footholds_root=footholds_root,
    )
    action = torch.zeros(batch, NUM_JOINTS)
    command = torch.tensor([[0.6, 0.0, 0.0]]).expand(batch, 3)
    reward_args = (state, ctx, contact, action, action, command, 1.0)
    reference = baseline.reward(*reward_args)
    delta = enabled.reward(*reward_args) - reference
    distances = torch.tensor([0.095, 0.095, torch.inf, 0.095, torch.inf, 0.095, torch.inf, torch.inf])
    torch.testing.assert_close(delta, -3.0 * expected_penalty(distances))
    torch.testing.assert_close(higher_threshold.reward(*reward_args), reference)
    pos_grad, contact_grad = torch.autograd.grad(delta.sum(), (footholds_root, contact))
    assert pos_grad[0, 0, 0] < 0 and pos_grad[1, 0, 0] > 0
    torch.testing.assert_close(contact_grad, torch.zeros_like(contact_grad))
