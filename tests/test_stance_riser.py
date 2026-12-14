"""Stance clearance geometry, contact gating, and integration into the task reward."""

import json
import math
from pathlib import Path

import mujoco
import pytest
import torch

from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import HeightMap, RiserClearance, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP, RewardConfig


def _board(width=1):
    # Same node alignment as eval_hurdles: x=1.60 is the first high node.
    h = torch.zeros(101, 51)
    h[65 : 65 + width] = 0.10
    return HeightMap(h, (-1.0, -1.0), 0.04)


@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize("side", [1, -1])
def test_face_clearance_and_retreat_gradient(width, side):
    field = RiserClearance(_board(width), 0.10, 0.04, 0.08)
    face = 1.58 if side == 1 else 1.58 + 0.04 * width
    gap = torch.tensor([0.11, 0.05, 0.01, 0.0, -0.01, -0.025])
    x = (face - side * (0.10 + gap)).requires_grad_()
    xy = torch.stack((x, torch.zeros_like(x)), -1)
    measured = field(xy, torch.eye(2).expand(len(x), 2, 2))
    torch.testing.assert_close(measured, gap.clamp_max(0.08), atol=1e-6, rtol=0)
    cost = torch.relu(0.08 - measured).square()
    grad = torch.autograd.grad(cost.sum(), x)[0]
    assert grad[0] == 0
    assert (grad[1:] * side > 0).all()  # gradient descent moves away, including after penetration


def test_yawed_sole_and_lateral_face():
    board = _board()
    field = RiserClearance(HeightMap(board.h.T, (-1.0, -1.0), 0.04), 0.10, 0.04, 0.08)
    theta = torch.tensor([0.0, math.pi / 4, math.pi / 2])
    c, s = theta.cos(), theta.sin()
    rot = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
    xy = torch.tensor([[0.0, 1.47]]).expand(3, 2)
    expected = 0.11 - 0.10 * s - 0.04 * c
    torch.testing.assert_close(field(xy, rot), expected, atol=1e-6, rtol=0)


def test_upper_surface_ignores_drop_but_sees_next_riser():
    h = torch.zeros(50, 25)
    h[10:] = 0.10
    h[20:] = 0.20
    field = RiserClearance(HeightMap(h, (0, 0), 0.04), 0.10, 0.04, 0.08)
    xy = torch.tensor([[0.49, 0.4], [0.63, 0.4], [0.89, 0.4]])
    torch.testing.assert_close(field(xy, torch.eye(2).expand(3, 2, 2)), torch.tensor([0.08, 0.05, 0.08]))


def test_flat_ramp_and_low_bumps_are_not_risers():
    h = torch.zeros(75, 25)
    h[:25] = torch.arange(25, 0, -1)[:, None] * 0.02
    h[55] = 0.02
    field = RiserClearance(HeightMap(h, (0, 0), 0.04), 0.10, 0.04, 0.08)
    xy = torch.tensor([[0.4, 0.4], [1.6, 0.4], [2.05, 0.4]])
    torch.testing.assert_close(field(xy, torch.eye(2).expand(3, 2, 2)), torch.full((3,), 0.08))


def test_stance_cost_task_only_and_no_contact_gradient():
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), G1_JOINT_NAMES, "cpu")
    default = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES))
    args = (
        kin,
        TerrainFeatures(_board(), "cpu"),
        default,
        G1_JOINT_NAMES,
        *kin.soft_joint_limits(0.9),
        torch.full((NUM_JOINTS,), ACTION_SCALE),
    )
    off = MDP(*args)
    on = MDP(*args, RewardConfig(w_stance_riser=-1.5))
    with pytest.raises(ValueError, match="margin"):
        MDP(*args, RewardConfig(w_stance_riser=-1.5, stance_riser_margin=0.0))
    state = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default[None],
        torch.zeros(1, NUM_JOINTS),
    )
    ref = off.context(state)
    assert off.riser is None and "riser_gap" not in ref
    yaw = off.terrain._yaw2(ref["rot"][:, 1:3])
    pts = off.terrain._points(ref["fp"][..., :2], yaw, off.terrain.foot_grid)
    state[0][0, 0] = 1.58 - 0.04 - pts[0, 0, :, 0].max()
    state[0].requires_grad_()
    contact = torch.tensor([[0.5, 0.0]], requires_grad=True)
    ctx = dict(on.context(state), ff=torch.zeros(1, 2))
    cmd_fwd = torch.tensor([[0.6, 0.0, 0.0]])
    cost = on.stance_riser_penalty(state, ctx, contact, cmd_fwd)
    torch.testing.assert_close(cost, torch.tensor([[0.125, 0.0]]))
    grad_pos, grad_contact = torch.autograd.grad(cost.sum(), (state[0], contact), allow_unused=True)
    assert grad_contact is None
    assert grad_pos[0, 0] > 0 and grad_pos[0, 2] == 0
    # Same foot position after crossing backward (board is behind travel direction -> landing side = 0.0)
    cost_bwd = on.stance_riser_penalty(state, ctx, contact, torch.tensor([[-0.6, 0.0, 0.0]]))
    torch.testing.assert_close(cost_bwd, torch.zeros_like(cost_bwd))
    # Standing (no travel direction) -> 0.0
    cost_stand = on.stance_riser_penalty(state, ctx, contact, torch.zeros(1, 3))
    torch.testing.assert_close(cost_stand, torch.zeros_like(cost_stand))
    action = torch.zeros_like(default[None])
    inputs = (contact, action, action, cmd_fwd, 0.02)
    task, reg = on.reward_components(state, ctx, *inputs)
    base, base_reg = off.reward_components(state, dict(off.context(state), ff=ctx["ff"]), *inputs)
    torch.testing.assert_close(task - base, -1.5 * 0.02 * cost.sum(-1))
    torch.testing.assert_close(reg, base_reg)


def test_riser_clearance_approach_only_along_travel_dir():
    field = RiserClearance(_board(width=1), 0.10, 0.04, 0.08)
    # Board occupies [1.58, 1.62]; left foot at x=1.44 (gap=0.04 on -x side), right at x=1.76 (gap=0.04 on +x side)
    xy = torch.tensor([[1.44, 0.0], [1.76, 0.0]])
    rot = torch.eye(2).expand(2, 2, 2)

    # Moving +x: x=1.44 is approach side (gap=0.04), x=1.76 is landing side (ignored -> 0.08)
    u_fwd = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    torch.testing.assert_close(field(xy, rot, u_fwd), torch.tensor([0.04, 0.08]), atol=1e-6, rtol=0)

    # Moving -x: x=1.44 is landing side (ignored -> 0.08), x=1.76 is approach side (gap=0.04)
    u_bwd = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]])
    torch.testing.assert_close(field(xy, rot, u_bwd), torch.tensor([0.08, 0.04]), atol=1e-6, rtol=0)


def test_amp_v546_has_no_default_checkpoint():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "config_amp.json").read_text(encoding="utf-8"))
    assert cfg["resume"] is None
    assert cfg["log_dir"] == "runs/tgi_g1_25d_amp_wgan_v546_amp_style_opt"
    assert cfg["world_model"]["use_foot_column_contact"] is True
    assert cfg["policy"]["corridor_scan"] is True
    assert cfg["reward"]["w_stance_riser"] == -1.5
    assert cfg["reward"]["stance_riser_margin"] == 0.08
