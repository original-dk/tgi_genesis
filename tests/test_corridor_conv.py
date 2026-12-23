"""Tests for 32-point 2.5 cm full-sole + corridor CorridorScan and shared 1D-Conv CorridorEncoder."""

import math

import mujoco
import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.g1 import (
    ACTION_SCALE,
    CORRIDOR_FOOT_DIM,
    CORRIDOR_POINTS,
    CORRIDOR_SCAN_DIM,
    CORRIDOR_START,
    CORRIDOR_STEP,
    EXTRA_OBS_DIM,
    FOOTHOLD_SCAN_DIM,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    NUM_JOINTS,
    PROPRIO_DIM,
    REWARD_CORRIDOR_POINTS,
    REWARD_CORRIDOR_START,
    REWARD_CORRIDOR_STEP,
    default_joint_pos_list,
    mirror_scan,
)
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP, RewardConfig
from tgi_genesis.optimizers import make_optimizer
from tgi_genesis.policy import CorridorEncoder, Policy


def _make_mdp(
    h_grid: torch.Tensor,
    origin: tuple[float, float] = (-2.0, -2.0),
    res: float = 0.04,
    reward_cfg: RewardConfig | None = None,
) -> tuple[MDP, torch.Tensor]:
    dev = torch.device("cpu")
    hm = HeightMap(h_grid, origin, res)
    hm.build_support_field()
    hm.build_edge_field()
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)
    mdp = MDP(
        kin,
        TerrainFeatures(hm, dev),
        default_q,
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
        reward_config=reward_cfg,
    )
    return mdp, default_q


def test_leading_edge_origin_forward_backward_sideways_and_yawed():
    # Origin (-2, -2), res 0.04 -> index 50 is 0.00 m
    h = torch.zeros(101, 101)
    # Forward plank at x = +0.40 m (idx 60)
    h[60, :] = 0.12
    # Backward plank at x = -0.40 m (idx 40)
    h[40, :] = 0.14
    # Sideways small post at (x = +0.08 m, y = +0.28 m) -> tests full 20 cm lateral span during sideways strafing
    h[52, 57] = 0.16  # x = 0.08, y = 0.28
    mdp, default_q = _make_mdp(h)

    state = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    ctx = mdp.context(state)
    ctx["fp"] = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    ctx["sole_min_z"] = torch.zeros(1, 2)
    ctx["rot"] = torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3).clone()
    fh = torch.zeros(1, 2, 2)

    # 1) Forward: lead_x = +0.10 -> plank at x=0.40 is at d=0.30 -> idx = (0.30 - (-0.20)) / 0.025 = 20
    ex_fwd = mdp.perceive(state, ctx, fh, noise=False, command=torch.tensor([[0.6, 0.0, 0.0]]))
    rel_fwd = ex_fwd[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[0, :CORRIDOR_POINTS]
    assert rel_fwd[20].item() == pytest.approx(0.12)
    assert rel_fwd[:20].abs().max().item() < 1e-6

    # 2) Backward: lead_x = -0.10 (heel!) -> plank at x=-0.40 is at d=0.30 -> idx = 20
    ex_bwd = mdp.perceive(state, ctx, fh, noise=False, command=torch.tensor([[-0.6, 0.0, 0.0]]))
    rel_bwd = ex_bwd[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[0, :CORRIDOR_POINTS]
    assert rel_bwd[20].item() == pytest.approx(0.14)
    assert rel_bwd[:20].abs().max().item() < 1e-6

    # 3) Sideways (+y): lead_y = +0.04, r_lat = 0.10 -> post at (x=0.08, y=0.28) spans d=0.225..0.25 (idx 17..18)
    ex_lat = mdp.perceive(state, ctx, fh, noise=False, command=torch.tensor([[0.0, 0.4, 0.0]]))
    rel_lat = ex_lat[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[0, :CORRIDOR_POINTS]
    assert rel_lat[18].item() == pytest.approx(0.16)
    assert rel_lat[:17].abs().max().item() < 1e-6

    # 4) 45-deg yawed sole moving forward: r_lead = (0.10 + 0.04) / sqrt(2) ~= 0.099 m
    theta = math.pi / 4
    c, s = math.cos(theta), math.sin(theta)
    rot_z = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    ctx["rot"][0, 1] = rot_z
    pts, _, _ = mdp._corridor_points(state, ctx, None, torch.tensor([[0.6, 0.0, 0.0]]))
    expected_lead = (0.10 + 0.04) / math.sqrt(2.0)
    # idx 8 is d = 0.00 m (-0.20 + 8 * 0.025), lateral center is idx 1
    assert abs(pts[0, 0, 8, 1, 0].item() - expected_lead) < 1e-5


def test_sole_coverage_detects_thin_plank_under_heel_and_arch():
    # 2 cm heightmap grid: 4 cm thin plank at x in [-0.08, -0.06] (directly under heel when fp_x = 0.00)
    h = torch.zeros(101, 21)
    # origin (-1.0, -0.2), res 0.02 -> idx 50 is x = 0.00; idx 46, 47 are x = -0.08, -0.06
    h[46:48, :] = 0.10
    mdp, default_q = _make_mdp(h, origin=(-1.0, -0.2), res=0.02)

    state = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    ctx = mdp.context(state)
    ctx["fp"] = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    ctx["sole_min_z"] = torch.zeros(1, 2)
    ctx["rot"] = torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3).clone()
    fh = torch.zeros(1, 2, 2)

    # Moving forward (+x): lead_x = +0.10, heel at x=-0.08 is d=-0.18 (idx 1 -> d=-0.175, x=-0.075)
    ex = mdp.perceive(state, ctx, fh, noise=False, command=torch.tensor([[0.6, 0.0, 0.0]]))
    rel = ex[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[0, :CORRIDOR_POINTS]
    assert rel[1].item() == pytest.approx(0.10)
    assert rel[8:].abs().max().item() < 1e-6  # nothing ahead of toe


def test_reward_corridor_decoupled_from_obs_corridor():
    cfg = load_config("config_amp_plank.json", restore_training_config=False)
    # 2 cm grid, 4 cm plank at x in [-0.08, -0.06] (under heel) + nothing ahead of toe
    h = torch.zeros(101, 21)
    h[46:48, :] = 0.10
    mdp, default_q = _make_mdp(h, origin=(-1.0, -0.2), res=0.02, reward_cfg=RewardConfig(**cfg.reward))
    assert mdp.plank_rewards is not None

    expected_obs = CORRIDOR_START + CORRIDOR_STEP * torch.arange(CORRIDOR_POINTS, dtype=torch.float32)
    expected_rew = REWARD_CORRIDOR_START + REWARD_CORRIDOR_STEP * torch.arange(
        REWARD_CORRIDOR_POINTS, dtype=torch.float32
    )
    torch.testing.assert_close(mdp.corr_d, expected_obs)
    torch.testing.assert_close(mdp.plank_rewards.dist, expected_rew)
    assert mdp.corr_d[0].item() == pytest.approx(-0.20)
    assert mdp.plank_rewards.dist[0].item() == pytest.approx(-0.04)
    assert mdp.plank_rewards.dist[-1].item() == pytest.approx(0.58)

    # Verify reward corridor queries [-0.04, +0.58] (blind to heel-only plank at x=-0.08)
    # while observation corridor [-0.20, +0.575] sees it clearly.
    state = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    ctx = mdp.context(state)
    ctx["fp"] = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    ctx["sole_min_z"] = torch.zeros(1, 2)
    ctx["rot"] = torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3).clone()
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    obs_pts, _, _ = mdp._corridor_points(state, ctx, None, cmd)
    rew_pts, _, _ = mdp._corridor_points(state, ctx, None, cmd, corr_d=mdp.plank_rewards.dist)
    assert mdp.terrain.hm.query_nearest(obs_pts).max().item() == pytest.approx(0.10)
    assert mdp.terrain.hm.query_nearest(rew_pts).max().item() == pytest.approx(0.0)


def test_25mm_precision_distinguishes_positions_inside_old_8cm_bin():
    h_a = torch.zeros(101, 21)
    h_b = torch.zeros(101, 21)
    # Two boards 4 cm apart inside the old [20..28] cm coarse bin (x=0.32 vs x=0.36)
    h_a[58, :] = 0.10  # x = 0.32 m
    h_b[59, :] = 0.10  # x = 0.36 m
    mdp_a, q = _make_mdp(h_a, origin=(-2.0, -0.4))
    mdp_b, _ = _make_mdp(h_b, origin=(-2.0, -0.4))
    st = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        q[None],
        torch.zeros(1, NUM_JOINTS),
    )
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    fh = torch.zeros(1, 2, 2)
    ctx_a, ctx_b = mdp_a.context(st), mdp_b.context(st)
    # Offset fp_x by +0.01 m to stay strictly off half-cell rounding boundaries
    ctx_a["fp"] = ctx_b["fp"] = torch.tensor([[[0.01, 0.0, 0.0], [0.01, 0.0, 0.0]]])
    ctx_a["rot"] = ctx_b["rot"] = torch.eye(3).view(1, 1, 3, 3).expand(1, 3, 3, 3)
    rel_a = mdp_a.perceive(st, ctx_a, fh, noise=False, command=cmd)[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[
        0, :CORRIDOR_POINTS
    ]
    rel_b = mdp_b.perceive(st, ctx_b, fh, noise=False, command=cmd)[0, FOOTHOLD_SCAN_DIM:].view(2, CORRIDOR_FOOT_DIM)[
        0, :CORRIDOR_POINTS
    ]
    assert rel_a.argmax().item() != rel_b.argmax().item()
    assert abs(rel_a.argmax().item() - rel_b.argmax().item()) >= 1


def test_corridor_encoder_preserves_active_d_pos_on_legacy_checkpoint_load():
    policy = Policy(obs_dim=PROPRIO_DIM, history_length=1, hidden_dims=(128, 64), extra_dim=EXTRA_OBS_DIM)
    assert policy.corridor_encoder is not None
    expected_d_pos = policy.corridor_encoder.d_pos.clone()

    legacy_sd = {k: v.clone() for k, v in policy.state_dict().items()}
    legacy_d_pos = (-0.04 + 0.02 * torch.arange(CORRIDOR_POINTS, dtype=torch.float32)) / CorridorEncoder.DIST_SCALE
    legacy_sd["corridor_encoder.d_pos"] = legacy_d_pos.view(1, 1, CORRIDOR_POINTS)
    legacy_sd["corridor_encoder.conv.0.weight"].fill_(0.123)

    policy.load_state_dict(legacy_sd, strict=True)
    torch.testing.assert_close(policy.corridor_encoder.d_pos, expected_d_pos)
    torch.testing.assert_close(
        policy.corridor_encoder.conv[0].weight,
        torch.full_like(policy.corridor_encoder.conv[0].weight, 0.123),
    )


def test_corridor_encoder_mirror_equivariance_and_policy_bptt_muon():
    torch.manual_seed(0)
    enc = CorridorEncoder(hidden=16)
    raw = torch.randn(4, EXTRA_OBS_DIM)
    mir = mirror_scan(raw)
    z = enc(raw[:, FOOTHOLD_SCAN_DIM:])
    z_mir = enc(mir[:, FOOTHOLD_SCAN_DIM:])
    assert z.shape == (4, 64)
    half = z.shape[-1] // 2
    torch.testing.assert_close(z_mir, torch.cat((z[:, half:], z[:, :half]), dim=-1), atol=1e-5, rtol=1e-5)

    policy = Policy(obs_dim=PROPRIO_DIM, history_length=1, hidden_dims=(128, 64), extra_dim=EXTRA_OBS_DIM)
    assert policy.extra_norm.mean.shape == (FOOTHOLD_SCAN_DIM,)
    assert policy.network[0].weight.shape == (128, PROPRIO_DIM + FOOTHOLD_SCAN_DIM + enc.out_dim)

    obs = torch.randn(8, 1, PROPRIO_DIM, requires_grad=True)
    extra = torch.randn(8, EXTRA_OBS_DIM)
    policy.update_norms(obs[:, 0], extra)
    opt = make_optimizer("muon", policy, lr=1e-3, muon_lr_mult=2.0)
    out = policy(obs, extra)
    assert out.shape == (8, NUM_JOINTS)
    out.square().mean().backward()
    assert obs.grad is not None and torch.isfinite(obs.grad).all()
    for name, p in policy.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {name}"
    opt.step()
    assert CORRIDOR_SCAN_DIM == 2 * (CORRIDOR_POINTS + 1)
