"""Unit tests for pure flat-ground 9-mode Conditional InstantAMP, 9-term rewards, RSI dataset, and BPTT loop."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from tgi_genesis.amp import AMPConfig, AMPTrainer, RunningObsNorm, command_to_amp_cond, sample_wrong_modes
from tgi_genesis.amp_data import (
    AMP_COND_DIM,
    AMP_FRAME_DIM,
    AMP_MODES,
    IDLE_CLIPS,
    LOCOMOTION_CLIPS,
    AMPMotionDataset,
    infer_amp_mode,
)
from tgi_genesis.config import load_config
from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import (
    MDP,
    CommandConfig,
    RewardConfig,
    eval_command,
    sample_cmd_state,
    tick_cmd_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "amp_g1_wgan_flat9_pure.npz"


def _random_state(batch: int = 8, requires_grad: bool = False):
    pos = torch.randn(batch, 3).requires_grad_(requires_grad)
    rot = torch.eye(3).unsqueeze(0).repeat(batch, 1, 1).requires_grad_(requires_grad)
    vel = torch.randn(batch, 3).requires_grad_(requires_grad)
    ang = torch.randn(batch, 3).requires_grad_(requires_grad)
    q = (torch.randn(batch, NUM_JOINTS) * 0.2).requires_grad_(requires_grad)
    qd = (torch.randn(batch, NUM_JOINTS) * 0.5).requires_grad_(requires_grad)
    return (pos, rot, vel, ang, q, qd)


def _make_flat_mdp(dev: torch.device | str = "cpu", rcfg: RewardConfig | None = None) -> MDP:
    dev = torch.device(dev)
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    hm = HeightMap(torch.zeros(40, 40, device=dev), (-4.0, -4.0), 0.2)
    hm.build_support_field()
    hm.build_edge_field()
    return MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE, device=dev),
        rcfg or RewardConfig(),
    )


def test_flat9_dataset_and_rsi_bank():
    assert DATASET_PATH.exists(), f"Missing packed 9-mode RSI dataset: {DATASET_PATH}"
    ds = AMPMotionDataset(DATASET_PATH, window=10, device=torch.device("cpu"))
    assert ds.frame_dim == AMP_FRAME_DIM == 76
    assert ds.num_modes == AMP_COND_DIM == len(AMP_MODES) == 9

    wins = ds.sample(64)
    assert wins.shape == (64, 10, 76) and torch.isfinite(wins).all()
    g_b = wins[..., 2 * NUM_JOINTS + 3 : 2 * NUM_JOINTS + 6]
    assert torch.allclose(g_b.norm(dim=-1), torch.ones(64, 10), atol=1e-2)

    mode_ids = torch.arange(AMP_COND_DIM).repeat(4)
    by_mode = ds.sample_by_mode(mode_ids)
    assert by_mode.shape == (4 * AMP_COND_DIM, 10, 76) and torch.isfinite(by_mode).all()

    rsi = ds.rsi_bank()
    n = rsi["z"].shape[0]
    assert 0 < n <= ds.frames.shape[0]
    assert rsi["z"].shape == (n,) and float(rsi["z"].min()) > 0.4 and float(rsi["z"].max()) < 1.2
    assert rsi["quat"].shape == (n, 4)
    assert torch.allclose(rsi["quat"].norm(dim=-1), torch.ones(n), atol=1e-3)
    assert rsi["lin_vel"].shape == (n, 3) and torch.isfinite(rsi["lin_vel"]).all()
    assert rsi["ang_vel"].shape == (n, 3) and torch.isfinite(rsi["ang_vel"]).all()
    assert rsi["q"].shape == (n, NUM_JOINTS) and rsi["qd"].shape == (n, NUM_JOINTS)


def test_slow_turn_clips_and_mirrors_are_in_the_correct_buckets():
    with np.load(DATASET_PATH, allow_pickle=False) as data:
        names = data["clip_names"]
        modes = data["clip_modes"]
        wz = data["root_ang_vel"][:, 2]
        frame_modes = np.repeat(modes, data["clip_lengths"])
    packed = dict(zip(names, modes, strict=True))
    for path in IDLE_CLIPS:
        for name in (path, path.replace(".csv", "_M.csv")):
            assert packed[name] == infer_amp_mode(name, mean_wz=0.01, is_idle=True) == 0

    for path in LOCOMOTION_CLIPS:
        if "step_rotate_idle" not in path and "idle_turn" not in path:
            continue
        mirror = path.replace(".csv", "_M.csv")
        assert {packed[path], packed[mirror]} == {1, 2}
        for name in (path, mirror):
            assert infer_amp_mode(name, mean_wz=0.4) == 1
            assert infer_amp_mode(name, mean_wz=-0.4) == 2

    ds = AMPMotionDataset(DATASET_PATH, window=10, device=torch.device("cpu"))
    for mode, sign in ((1, 1), (2, -1)):
        starts = ds.mode_starts_pad[mode, : ds.mode_lens[mode]].numpy()
        idx = starts[:, None] + np.arange(ds.window)
        assert (frame_modes[idx] == mode).all()
        speed = sign * wz[idx].mean(axis=1)
        assert (speed >= 0.30).all()
        assert (speed < 0.6).mean() > 0.20
        assert (speed > 1.5).any()


def test_slow_walk_a446_clips_and_dead_tail_trim():
    from tgi_genesis.rotations import mv3, quat_to_mat, yaw_mat

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        names = list(data["clip_names"])
        lengths = dict(zip(names, data["clip_lengths"], strict=True))
        modes = dict(zip(names, data["clip_modes"], strict=True))
        q_wxyz = torch.from_numpy(data["root_quat"]).float()
        lin_w = torch.from_numpy(data["root_lin_vel"]).float()
        v_yaw = mv3(yaw_mat(quat_to_mat(q_wxyz)).transpose(-1, -2), lin_w).numpy()

    for rel in (
        "230905/walk_ff_loop_180_R_very_slow_001__A446.csv",
        "230905/walk_ff_loop_180_R_slow_001__A446.csv",
    ):
        for name in (rel, rel.replace(".csv", "_M.csv")):
            assert modes[name] == infer_amp_mode(name) == 8 and lengths[name] >= 350

    # Dead stationary tail of walk_forward_loop_001__A021 must be trimmed (< 12 s at 50 Hz).
    assert modes["220713/walk_forward_loop_001__A021.csv"] == 3
    assert lengths["220713/walk_forward_loop_001__A021.csv"] < 600
    assert lengths["220713/walk_forward_loop_001__A021_M.csv"] < 600

    ds = AMPMotionDataset(DATASET_PATH, window=10, device=torch.device("cpu"))
    slow_starts = ds.mode_starts_pad[8, : ds.mode_lens[8]].numpy()
    slow_vx = v_yaw[slow_starts[:, None] + np.arange(ds.window), 0].mean(axis=1)
    assert len(slow_starts) >= 1400
    assert (slow_vx >= 0.25).all() and (slow_vx <= 0.75).all()
    assert ((slow_vx >= 0.35) & (slow_vx <= 0.60)).mean() > 0.70

    walk_starts = ds.mode_starts_pad[3, : ds.mode_lens[3]].numpy()
    walk_vx = v_yaw[walk_starts[:, None] + np.arange(ds.window), 0].mean(axis=1)
    assert len(walk_starts) >= 1000
    assert (walk_vx >= 0.65).all() and (walk_vx <= 1.35).all()
    assert (walk_vx >= 0.90).mean() > 0.50


def test_amp_frame_differentiable_and_translation_invariant():
    mdp = _make_flat_mdp()
    s = _random_state(8, requires_grad=True)
    f = mdp.amp_frame(s)
    assert f.shape == (8, 76)
    f.sum().backward()
    assert s[0].grad is None or torch.allclose(s[0].grad, torch.zeros_like(s[0]), atol=1e-5)
    assert s[3].grad.abs().sum() > 0
    assert s[4].grad.abs().sum() > 0
    assert s[5].grad.abs().sum() > 0


def test_9mode_cond_running_norm_and_wgan_step():
    cmds = torch.tensor(
        [
            [0.0, 0.0, 0.0],     # idle
            [0.0, 0.0, 0.04],    # idle (<= 0.05)
            [0.0, 0.0, 0.8],     # turn_l
            [0.0, 0.0, -0.8],    # turn_r
            [0.30, 0.0, 0.0],    # slow_walk_fwd
            [0.45, 0.0, 0.0],    # slow_walk_fwd upper boundary
            [0.60, 0.0, 0.0],    # 50/50 slow_walk_fwd / walk_fwd
            [0.75, 0.0, 0.0],    # walk_fwd lower boundary
            [1.10, 0.0, 0.0],    # walk_fwd upper boundary
            [1.275, 0.0, 0.0],   # 50/50 walk_fwd / jog_fwd
            [1.45, 0.0, 0.0],    # jog_fwd lower boundary
            [1.80, 0.0, 0.0],    # jog_fwd
            [-0.30, 0.0, 0.0],   # walk_bwd
            [-1.80, 0.0, 0.0],   # jog_bwd
            [0.0, 0.5, 0.0],     # side
            [0.30, 0.30, 0.0],   # 50/50 slow_walk_fwd / side
            [0.60, 0.60, 0.0],   # 25/25/50 slow_walk_fwd / walk_fwd / side
            [0.80, 0.80, 0.0],   # 50/50 walk_fwd / side
        ],
        dtype=torch.float32,
    )
    conds = command_to_amp_cond(cmds, jog_lo=1.10, jog_hi=1.45, walk_lo=0.45, walk_hi=0.75)
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5, 0.25],
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(conds, expected, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(conds.sum(dim=-1), torch.ones(len(cmds)), atol=1e-5, rtol=0.0)

    # Exact InstantAMP RunningObsNorm: sqrt(var + eps^2) and freeze at max_count
    rn = RunningObsNorm(4, eps=1e-2, max_count=10.0)
    assert float(rn.count) == 0.0
    x_zero_var = torch.ones(8, 4)
    rn.update(x_zero_var)
    # After 1 update on constant 1s: mean=1, var=1e-6 -> sqrt(1e-6 + 1e-4) ≈ 0.01005 (NOT sqrt(1e-2)=0.1!)
    out_step = rn(torch.full((1, 4), 1.01))
    assert float(out_step[0, 0]) > 0.9 and float(out_step[0, 0]) < 1.05
    rn.update(torch.full((4, 4), 2.0))  # count reaches 12 >= max_count(10)
    saved_mean = rn.mean.clone()
    rn.update(torch.full((8, 4), 100.0))  # must freeze
    torch.testing.assert_close(rn.mean, saved_mean)

    # WGAN-GP step + per-mode mu centering + mu_imag anti-saturation + BPTT gradient check
    cfg = AMPConfig(
        dataset_path=str(DATASET_PATH),
        frames=4,
        hidden=(64, 32),
        style_scale=5.0,
        batch_size=32,
        steps=1,
    )
    trainer = AMPTrainer(cfg, torch.device("cpu"))
    assert trainer.disc.cond_dim == 9
    assert trainer.disc.net[0].in_features == 4 * AMP_FRAME_DIM
    assert trainer.disc.net[-1].out_features == 9
    rob = torch.randn(32, 4, AMP_FRAME_DIM)
    wt = torch.ones(32)
    c_batch = torch.zeros(32, AMP_COND_DIM)
    c_batch[:10, 0] = 1.0   # idle
    c_batch[10:21, 3] = 1.0  # walk_fwd
    c_batch[21:, 8] = 1.0   # slow_walk_fwd
    m = trainer.update_step(rob, wt, c_batch)
    assert all(torch.isfinite(torch.tensor(v)) for v in m.values())
    assert m["amp_gp"] >= 0.0 and m["amp_usable"] == 1.0
    for k in ("amp_gap_turn", "amp_gap_slow_walk", "amp_gap_walk", "amp_gap_jog"):
        assert k in m
    assert bool(trainer.disc.mu_mode_init[0]) and bool(trainer.disc.mu_mode_init[3]) and bool(trainer.disc.mu_mode_init[8])
    assert not bool(trainer.disc.mu_mode_init[1])

    with torch.no_grad():
        trainer.disc.mu_mode[0, 1] = -10.0
        trainer.disc.mu_mode[3, 1] = -30.0
        trainer.disc.mu_mode_init[[0, 3]] = True
    c_test = torch.zeros(2, AMP_COND_DIM)
    c_test[0, 0] = 1.0
    c_test[1, 3] = 1.0
    torch.testing.assert_close(trainer.style_from_scores(torch.tensor([-10.0, -30.0]), c_test), torch.tensor([0.5, 0.5]))

    trainer.opt.zero_grad(set_to_none=True)
    wins = torch.randn(len(cmds), 4, AMP_FRAME_DIM, requires_grad=True)
    r = trainer.style_reward(wins, conds, update_imag_mu=True)
    assert r.shape == (len(cmds),) and (r > 0.0).all() and (r < 1.0).all()
    assert bool(trainer.disc.mu_imag_init[0]) and bool(trainer.disc.mu_imag_init[1]) and bool(trainer.disc.mu_imag_init[2])
    r.mean().backward()
    assert wins.grad is not None and wins.grad.abs().sum() > 0
    assert all(p.grad is None or torch.allclose(p.grad, torch.zeros_like(p.grad)) for p in trainer.disc.parameters())

    assert trainer.ramp(0) == 0.0
    assert trainer.ramp(400) == 0.0
    assert abs(trainer.ramp(1000) - 0.5) < 1e-6
    assert trainer.ramp(1600) == 1.0
    trainer.load_state_dict(trainer.state_dict())


def test_wrong_condition_negatives_exclude_all_active_blended_modes():
    cases = [
        ([0.30, 0.0, 0.0], {8}),         # pure slow_walk_fwd -> 8 inactive
        ([0.60, 0.0, 0.0], {3, 8}),      # slow <-> walk blend -> 7 inactive
        ([1.275, 0.0, 0.0], {3, 4}),     # walk <-> jog blend -> 7 inactive
        ([0.60, 0.60, 0.0], {3, 7, 8}),  # diagonal slow + walk + side -> 6 inactive
    ]
    all_modes = set(range(AMP_COND_DIM))
    for cmd_vals, active in cases:
        cmd = torch.tensor([cmd_vals], dtype=torch.float32).repeat(1024, 1)
        cond = command_to_amp_cond(cmd, jog_lo=1.10, jog_hi=1.45, walk_lo=0.45, walk_hi=0.75)
        wrong = set(sample_wrong_modes(cond).tolist())
        assert wrong == all_modes - active


def test_amp_style_gate_only_decouples_in_place_turns_from_tracking():
    mdp = _make_flat_mdp()
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.8],
            [0.0, 0.0, -0.8],
            [0.02, -0.02, 0.6],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.05],
            [0.05, 0.0, 0.8],
            [0.04, 0.04, -0.8],
            [0.2, 0.0, 0.0],
            [0.0, 0.3, 0.8],
        ]
    )
    pos, rot, _, _, q, qd = _random_state(len(cmd))
    vel = torch.full_like(cmd, 0.1, requires_grad=True)
    ang = torch.full_like(cmd, 0.2, requires_grad=True)
    state = (pos, rot, vel, ang, q, qd)
    gate = mdp.amp_style_gate(state, cmd, track_lo=0.3)
    tracking = 0.3 + mdp.track_lin_xy(state, cmd) * mdp.track_ang(state, cmd)
    torch.testing.assert_close(gate[:3], torch.ones(3))
    torch.testing.assert_close(gate[3:], tracking[3:])

    style = torch.full_like(gate, 0.5, requires_grad=True)
    (gate * style).sum().backward()
    torch.testing.assert_close(style.grad[:3], torch.ones(3))
    for grad in (vel.grad, ang.grad):
        torch.testing.assert_close(grad[:3], torch.zeros(3, 3))
        assert (grad[3:].norm(dim=-1) > 0).all()


def test_relaxed_tracking_only_applies_to_in_place_turns():
    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    mdp = _make_flat_mdp(rcfg=RewardConfig(**cfg.reward))
    cmd = torch.tensor(
        [
            [0.0, 0.0, 0.8],
            [0.0, 0.0, -0.8],
            [0.02, 0.02, 0.6],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.05],
            [0.05, 0.0, 0.8],
            [0.2, 0.0, 0.0],
            [0.0, 0.3, -0.8],
        ]
    )
    n = len(cmd)
    pos, rot, _, _, q, qd = _random_state(n)
    vel = torch.tensor([[0.3, 0.0, 0.1]]).repeat(n, 1).requires_grad_()
    ang = torch.tensor([[0.3, -0.4, 0.2]]).repeat(n, 1).requires_grad_()
    state = (pos, rot, vel, ang, q, qd)
    a = torch.zeros_like(q)
    ctx = {"fv": torch.zeros(n, 2, 3)}
    task, _ = mdp.reward_components(state, state, ctx, torch.zeros(n, 2), a, a, cmd, 0.02)

    lin_err = (vel[:, :2] - cmd[:, :2]).square().sum(-1) + vel[:, 2].square()
    lin_xy_err = (vel[:, :2] - cmd[:, :2]).square().sum(-1)
    yaw_err = (ang[:, 2] - cmd[:, 2]).square()
    lin = torch.exp(-lin_err / torch.tensor([0.8] * 3 + [0.5] * 5).square())
    lin_xy = torch.exp(-lin_xy_err / torch.tensor([0.8] * 3 + [0.5] * 5).square())
    yaw = torch.exp(-yaw_err / torch.tensor([1.2] * 3 + [0.75] * 5).square())
    torch.testing.assert_close(mdp.track_lin(state, cmd), lin)
    torch.testing.assert_close(mdp.track_lin_xy(state, cmd), lin_xy)
    torch.testing.assert_close(mdp.track_ang(state, cmd), yaw)
    torch.testing.assert_close(task / 0.02, lin_xy + yaw * math.exp(-0.25 / 3.14**2))
    gate = mdp.amp_style_gate(state, cmd, cfg.amp_prior["track_lo"])
    torch.testing.assert_close(gate[:3], torch.ones(3))
    torch.testing.assert_close(gate[3:], 0.25 + lin_xy[3:] * yaw[3:])
    task.sum().backward()
    for grad in (vel.grad, ang.grad):
        assert torch.isfinite(grad).all() and (grad[:3].norm(dim=-1) > 0).all()

    legacy = _make_flat_mdp(rcfg=RewardConfig())
    torch.testing.assert_close(legacy.track_lin(state, cmd), torch.exp(-lin_err / 0.5**2))
    torch.testing.assert_close(legacy.track_ang(state, cmd), torch.exp(-yaw_err / 0.75**2))


def test_instantamp_9_term_rewards_exact_formulas():
    mdp = _make_flat_mdp()
    dt = 0.02
    dq = mdp.default_q.unsqueeze(0)
    # 90-degree yaw rotation + pitch tilt to distinguish yaw frame vs body frame
    yaw = math.pi / 2.0
    R_yaw = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    s0 = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        R_yaw.unsqueeze(0),
        torch.tensor([[0.0, 1.0, 0.0]]),
        torch.zeros(1, 3),
        dq.clone(),
        torch.zeros(1, NUM_JOINTS),
    )
    # Moving along world +y = yaw-frame +x at 1.0 m/s with vz = 0.5 m/s
    qd1 = torch.full((1, NUM_JOINTS), 2.0)
    q1 = dq.clone()
    q1[0, mdp.wrist_idx] += 0.5  # 6 wrist joints displaced by 0.5 rad -> sum sq = 1.5
    w1 = torch.tensor([[0.3, -0.4, 0.8]])  # world w: wz=0.8, body w_xy norm^2 = 0.3^2 + 0.4^2 = 0.25
    s1 = (
        torch.tensor([[0.0, 0.0, 0.78]]),
        R_yaw.unsqueeze(0),
        torch.tensor([[0.0, 1.0, 0.5]]),
        w1,
        q1,
        qd1,
    )
    cmd = torch.tensor([[1.0, 0.0, 0.8]])
    ctx = mdp.context(s1)
    ctx["fv"] = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])  # sq xy norms: 1.0 and 4.0
    contact = torch.tensor([[1.0, 0.5]])  # slip = 1*1 + 0.5*4 = 3.0 (even when standing/moving, no active mask)
    a = torch.ones(1, NUM_JOINTS)
    a_prev = torch.zeros(1, NUM_JOINTS)  # action_rate = 29.0

    task, reg = mdp.reward_components(s1, s0, ctx, contact, a, a_prev, cmd, dt)

    exp_lin = 1.0  # horizontal tracking ignores vz = 0.5 m/s so jogging can grow flight phases
    exp_ang = math.exp(-(0.0 / (0.75**2) + 0.25 / (3.14**2)))
    exp_root_rot = math.exp(-0.25 / (3.14**2))
    assert abs(float(mdp.track_ang(s1, cmd)[0]) - 1.0) < 1e-6
    assert abs(float(mdp.track_ang(s1, torch.zeros_like(cmd))[0]) - math.exp(-(0.8**2) / (0.75**2))) < 1e-6
    exp_acc = NUM_JOINTS * ((2.0 / dt) ** 2)
    exp_lim = float((torch.relu(mdp.soft_lo - q1) + torch.relu(q1 - mdp.soft_hi)).sum())
    exp_task = (1.0 * exp_lin + 1.0 * exp_ang) * dt
    exp_reg = (
        0.5 * exp_root_rot
        - 2.5e-7 * exp_acc
        - 10.0 * exp_lim
        - 0.01 * NUM_JOINTS
        - 0.25 * 3.0
    ) * dt
    assert abs(float(task[0]) - exp_task) < 1e-5
    assert abs(float(reg[0]) - exp_reg) < 1e-5

    # Verify foot_slip stays active at cmd=[0, 0, 0] (no standing/moving distinction)
    _, reg_zero_cmd = mdp.reward_components(s1, s0, ctx, contact, a, a_prev, torch.zeros_like(cmd), dt)
    assert abs(float(reg_zero_cmd[0]) - exp_reg) < 1e-5


def test_shared_command_state_and_tick():
    cfg = CommandConfig(**load_config(REPO_ROOT / "config_amp.json", restore_training_config=False).command)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        cs = sample_cmd_state(2048, "cpu", cfg)
    assert cs.shape == (2048, 8)
    assert float(cs[:, 0].min()) >= -2.0 and float(cs[:, 0].max()) <= 2.0
    rot = torch.eye(3).unsqueeze(0).expand(2048, -1, -1)
    obs_cmd = eval_command(cs, rot, cfg)
    standing = cs[:, 5] > 0.5
    turning = cs[:, 6] > 0.5
    straight = (~standing) & (~turning) & (obs_cmd[:, 1] == 0.0) & (obs_cmd[:, 2] == 0.0)
    assert standing.any() and turning.any() and straight.float().mean() > 0.15
    assert not (standing & turning).any()
    assert torch.allclose(obs_cmd[standing], torch.zeros_like(obs_cmd[standing]))
    assert torch.allclose(obs_cmd[turning, :2], torch.zeros_like(obs_cmd[turning, :2]))
    turn_wz = obs_cmd[turning, 2]
    assert (turn_wz.abs() >= 0.2).all() and (turn_wz.abs() <= 1.8).all()
    assert ((turn_wz > 0) & (turn_wz < 0.6)).any()
    assert ((turn_wz < 0) & (turn_wz > -0.6)).any()
    assert (turn_wz.abs() > 1.5).any()

    # Force expiry and verify tick resamples
    cs_exp = cs.clone()
    cs_exp[:, 7] = 0.01
    cs_next = tick_cmd_state(cs_exp, 0.02, cfg)
    assert (cs_next[:, 7] >= cfg.resample_time[0] - 1e-5).all()


def test_pure_flat_trainer_end_to_end(tmp_path):
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.trainer import Trainer

    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path / "run_flat7")
    cfg.num_envs = 8
    cfg.buffer_steps = 30
    cfg.warmup_steps = 12
    cfg.iterations = 3
    cfg.ckpt_every = 2
    cfg.log_every = 1
    cfg.compile_world_model = False
    cfg.compile_policy = False
    cfg.world_model["hidden"] = [64, 64]
    cfg.world_model["window"] = 3
    cfg.world_model["batches"] = 2
    cfg.world_model["batch_size"] = 8
    cfg.policy["hidden"] = [64, 32]
    cfg.policy["critic_hidden"] = [64, 64, 32]
    cfg.policy["horizon"] = 4
    cfg.policy["batch_size"] = 8
    cfg.policy["updates"] = 2
    cfg.policy["wm_only_iters"] = 1
    cfg.policy["critic_epochs"] = 1
    cfg.policy["critic_minibatches"] = 2
    cfg.fpm["hidden"] = [32, 32]
    cfg.fpm["batch_size"] = 16
    cfg.fpm["steps"] = 1
    cfg.amp_prior["frames"] = 4
    cfg.amp_prior["hidden"] = [64, 32]
    cfg.amp_prior["batch_size"] = 16
    cfg.amp_prior["steps"] = 2
    cfg.amp_prior["delay_iters"] = 1
    cfg.amp_prior["ramp_iters"] = 1
    cfg.reward["turn_progress_window"] = 6

    sim = FakeLocoSim(cfg.num_envs, "cpu")
    sim._cmd_state.zero_()
    sim._cmd_state[:, 2] = 0.9
    sim._cmd_state[:, 6] = 1.0
    sim._cmd_state[:, 7] = 5.0
    sim._cmd = eval_command(sim._cmd_state, sim._r)
    sim._w[:, 2] = 0.9
    trainer = Trainer(cfg, sim=sim)
    # det_share=0.5 splits 8 envs into 4 clean amp_envs and 4 noisy envs
    assert trainer.amp_envs is not None and trainer.amp_envs.tolist() == [0, 2, 4, 6]
    assert int(trainer.noisy_env_mask.sum()) == 4
    trainer.run()

    ckpt = tmp_path / "run_flat7" / "last.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "amp_prior" in state and "wm_ema" in state and "gn_ema" in state
    lines = (tmp_path / "run_flat7" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    m0 = json.loads(lines[0])
    m2 = json.loads(lines[-1])
    assert m0["amp_ramp"] == 0.0 and m2["amp_ramp"] == 1.0
    sym_keys = ("sym_loss", "sym_loss_turn", "sym_loss_walk", "sym_loss_jog", "sym_loss_idle", "pi_sym_ms")
    assert all(m0[k] == 0 for k in sym_keys)
    assert all(math.isfinite(m2[k]) and m2[k] >= 0 for k in sym_keys)
    assert m2["sym_loss"] > 0 and m2["sym_loss_turn"] > 0 and m2["pi_sym_ms"] > 0
    for key in (
        "amp_loss",
        "amp_gp",
        "amp_d_demo",
        "amp_d_robot",
        "amp_usable",
        "amp_gap_turn",
        "amp_gap_slow_walk",
        "amp_gap_walk",
        "amp_gap_jog",
        "amp_r_style",
        "amp_sat",
        "wm_gated",
        "gn_gated",
    ):
        assert key in m2, f"Missing {key}"
    assert m2["turn_valid_count"] == cfg.num_envs
    assert m2["turn_progress"] > 0
    assert math.isclose(m2["turn_sim_r"], cfg.reward["w_turn_progress"] * m2["turn_progress"])
    parts = ("task_sim_r", "reg_sim_r", "style_sim_r", "turn_sim_r")
    assert abs(m2["sim_r"] - sum(m2[k] for k in parts)) < 1e-4

    # Resume test
    cfg.iterations = 4
    cfg.policy["sym_coef"] = 0.0
    cfg.reward["w_turn_progress"] = 0.0
    resumed = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    resumed.load(ckpt)
    assert resumed.iteration == 3
    resumed.run()
    assert resumed.iteration == 4
    assert "turn_frame" not in resumed.buffer.data
    last = json.loads((ckpt.parent / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert all(last[k] == 0 for k in sym_keys)


def test_imag_stats_mask_excludes_cmd_fresh_and_prefix_windows(tmp_path):
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.trainer import Trainer

    cfg = load_config(REPO_ROOT / "config_amp_flat_plank.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path / "run_clean_imag_stats")
    cfg.num_envs = 8
    cfg.buffer_steps = 30
    cfg.warmup_steps = 12
    cfg.iterations = 2
    cfg.ckpt_every = 10
    cfg.log_every = 10
    cfg.compile_world_model = False
    cfg.compile_policy = False
    cfg.world_model["type"] = "semi_implicit"
    cfg.world_model["use_foot_column_contact"] = False
    cfg.world_model["hidden"] = [64, 64]
    cfg.world_model["window"] = 3
    cfg.world_model["batches"] = 1
    cfg.world_model["batch_size"] = 8
    cfg.policy["hidden"] = [64, 32]
    cfg.policy["critic_hidden"] = [64, 32]
    cfg.policy["horizon"] = 8
    cfg.policy["batch_size"] = 16
    cfg.policy["updates"] = 1
    cfg.policy["wm_only_iters"] = 0
    cfg.policy["cmd_fresh"] = 0.5
    cfg.policy["pg_event"] = 0.0
    cfg.policy["sym_coef"] = 0.0
    cfg.policy["critic_epochs"] = 1
    cfg.policy["critic_minibatches"] = 2
    cfg.fpm["hidden"] = [32, 32]
    cfg.fpm["batch_size"] = 16
    cfg.fpm["steps"] = 1
    cfg.amp_prior["frames"] = 4
    cfg.amp_prior["hidden"] = [64, 32]
    cfg.amp_prior["batch_size"] = 16
    cfg.amp_prior["steps"] = 1
    cfg.amp_prior["delay_iters"] = 0
    cfg.amp_prior["ramp_iters"] = 0
    cfg.reward["land"]["impact"]["enabled"] = False
    cfg.reward["cross"]["swing"]["weights"]["wall_contact"] = 0.0
    cfg.reward["land"]["placement"]["weights"]["foothold"] = 0.0
    cfg.reward["w_turn_progress"] = 0.0

    class _FakeFlatPlankSim(FakeLocoSim):
        def __init__(self, num_envs: int, device: str = "cpu"):
            super().__init__(num_envs, device)
            self.plank = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

        def step(self, action_mj: torch.Tensor):
            tr = super().step(action_mj)
            tr["plank"] = self.plank.clone()
            return tr

    trainer = Trainer(cfg, sim=_FakeFlatPlankSim(cfg.num_envs, "cpu"))
    assert trainer.mdp.plank_rewards is not None
    trainer.collect(cfg.warmup_steps, use_fpm=False)

    seen: dict[str, torch.Tensor] = {}
    orig_style = trainer.amp_trainer.style_reward
    orig_blend = trainer.mdp.plank_rewards.blend_amp

    def spy_style(windows, cond, *, valid_mask=None, update_imag_mu=False):
        seen["stats_valid"] = valid_mask.detach().clone()
        return orig_style(windows, cond, valid_mask=valid_mask, update_imag_mu=update_imag_mu)

    def spy_blend(*args, amp_valid=None, **kwargs):
        seen["amp_valid"] = amp_valid.detach().transpose(0, 1).clone()
        return orig_blend(*args, amp_valid=amp_valid, **kwargs)

    trainer.amp_trainer.style_reward = spy_style
    trainer.mdp.plank_rewards.blend_amp = spy_blend

    torch.manual_seed(0)
    trainer.updates.update_policy(use_fpm=False, amp_ramp=1.0, first_pi=True)

    stats_valid = seen["stats_valid"]
    amp_valid = seen["amp_valid"]
    F = cfg.amp_prior["frames"]
    # Infer which trajectories got cmd_fresh=True from amp_valid[:, 0] == 0.
    fresh_rows = amp_valid[:, 0] == 0.0
    assert fresh_rows.any() and (~fresh_rows).any()
    # Reward mask amp_valid still rewards cmd_fresh trajectories at t >= F and non-fresh trajectories at all t.
    assert (amp_valid[fresh_rows, :F] == 0.0).all()
    assert (amp_valid[fresh_rows, F:] == 1.0).all()
    assert (amp_valid[~fresh_rows] == 1.0).all()
    # Stats mask stats_valid excludes all cmd_fresh rows AND all t < F prefix steps (even with plank_rewards active).
    assert (stats_valid[fresh_rows] == 0.0).all()
    assert (stats_valid[:, :F] == 0.0).all()
    assert (stats_valid[~fresh_rows, F:] == 1.0).any()


def test_1s_net_yaw_filter_preserves_full_gait_cycles_and_rejects_sustained_turns():
    from tgi_genesis.amp_data import _filter_mode_windows

    # Real dataset: walk_fwd, jog_bwd, and side must keep full gait cycles without knee-velocity phase bias.
    ds = AMPMotionDataset(DATASET_PATH, window=10, device=torch.device("cpu"))
    walk_n = int(ds.mode_lens[3])
    walk_st = ds.mode_starts_pad[3, :walk_n]
    walk_f = ds.frames[walk_st[:, None] + torch.arange(10)[None, :]]
    assert walk_n >= 1800
    assert abs(float(walk_f[:, :, 32].mean())) < 0.25
    assert abs(float(walk_f[:, :, 38].mean())) < 0.25
    assert int(ds.mode_lens[6]) >= 1000  # jog_bwd recovered from 588
    assert int(ds.mode_lens[7]) >= 1800  # side recovered from 1170

    # Synthetic check: 1 Hz pelvic yaw oscillation (±0.8 rad/s) passes, while sustained 0.9 rad/s turn is rejected.
    n = 150
    t = np.arange(n, dtype=np.float64) / 50.0
    v_yaw = np.zeros((n, 3), dtype=np.float64)
    v_yaw[:, 0] = 0.9
    st = np.arange(0, n - 9, dtype=np.int64)
    wz_osc = 0.8 * np.sin(2.0 * np.pi * t)
    kept_osc = _filter_mode_windows(3, st, v_yaw, wz_osc, 10, clip_start=0, clip_len=n, turn_window=50)
    assert len(kept_osc) == len(st)

    wz_turn = np.full(n, 0.9, dtype=np.float64)
    kept_turn = _filter_mode_windows(3, st, v_yaw, wz_turn, 10, clip_start=0, clip_len=n, turn_window=50)
    assert len(kept_turn) == 0


