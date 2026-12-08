"""Unit tests for InstantAMP WGAN-GP dataset, 76-dim amp_frame, WGAN-GP critic, and TGI BPTT integration."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from tgi_genesis.amp import AMPConfig, AMPTrainer
from tgi_genesis.amp_data import AMP_FRAME_DIM, AMPMotionDataset
from tgi_genesis.config import load_config
from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "amp_g1_wgan_locomotion.npz"


def _random_state(batch: int = 8, requires_grad: bool = False):
    pos = torch.randn(batch, 3).requires_grad_(requires_grad)
    rot = torch.eye(3).unsqueeze(0).repeat(batch, 1, 1).requires_grad_(requires_grad)
    vel = torch.randn(batch, 3).requires_grad_(requires_grad)
    ang = torch.randn(batch, 3).requires_grad_(requires_grad)
    q = (torch.randn(batch, NUM_JOINTS) * 0.2).requires_grad_(requires_grad)
    qd = (torch.randn(batch, NUM_JOINTS) * 0.5).requires_grad_(requires_grad)
    return (pos, rot, vel, ang, q, qd)


def test_wgan_dataset_loads_and_samples_windows():
    assert DATASET_PATH.exists(), f"Missing packed InstantAMP dataset: {DATASET_PATH}"
    ds = AMPMotionDataset(DATASET_PATH, window=10, device=torch.device("cpu"))
    assert ds.frame_dim == AMP_FRAME_DIM == 76
    wins = ds.sample(64)
    assert wins.shape == (64, 10, 76)
    assert torch.isfinite(wins).all()
    # Gravity vector norm (indices 61:64) should be ~1.0
    g_b = wins[..., 2 * NUM_JOINTS + 3 : 2 * NUM_JOINTS + 6]
    assert torch.allclose(g_b.norm(dim=-1), torch.ones(64, 10), atol=1e-2)


def test_amp_frame_differentiable_and_translation_invariant():
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    hm = HeightMap(torch.zeros(20, 20), (-2.0, -2.0), 0.2)
    hm.build_support_field()
    hm.build_edge_field()
    mdp = MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
    )

    s = _random_state(8, requires_grad=True)
    f = mdp.amp_frame(s)
    assert f.shape == (8, 76)
    f.sum().backward()
    # Global pelvis translation cancels out of key_pos - p
    assert s[0].grad is None or torch.allclose(s[0].grad, torch.zeros_like(s[0]), atol=1e-5)
    assert s[3].grad.abs().sum() > 0
    assert s[4].grad.abs().sum() > 0
    assert s[5].grad.abs().sum() > 0


def test_wgan_gp_update_and_bptt_style_reward():
    dev = torch.device("cpu")
    cfg = AMPConfig(
        enabled=True,
        dataset_path=str(DATASET_PATH),
        frames=4,
        hidden=(64, 32),
        style_scale=5.0,
        batch_size=32,
        steps=2,
    )
    trainer = AMPTrainer(cfg, dev)

    # WGAN-GP update on robot windows
    rob = torch.randn(64, 4, AMP_FRAME_DIM)
    wt = torch.ones(64)
    metrics = trainer.update(rob, wt)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert metrics["amp_gp"] >= 0.0
    assert metrics["amp_usable"] == 1.0

    # Differentiable style reward: grad flows to windows, NOT to critic weights
    trainer.opt.zero_grad(set_to_none=True)
    wins = torch.randn(16, 4, AMP_FRAME_DIM, requires_grad=True)
    r = trainer.style_reward(wins)
    assert r.shape == (16,)
    assert (r > 0.0).all() and (r < 1.0).all()
    r.mean().backward()
    assert wins.grad is not None and wins.grad.abs().sum() > 0
    assert all(p.grad is None or torch.allclose(p.grad, torch.zeros_like(p.grad)) for p in trainer.disc.parameters())

    # Ramp schedule
    assert trainer.ramp(0) == 0.0
    assert trainer.ramp(500) == 0.0
    assert abs(trainer.ramp(2500) - 0.5) < 1e-6
    assert trainer.ramp(5000) == 1.0

    # Checkpoint round-trip
    sd = trainer.state_dict()
    trainer.load_state_dict(sd)


def test_trainer_with_wgan_amp_end_to_end(tmp_path):
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.trainer import Trainer

    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path / "run_wgan")
    cfg.num_envs = 8
    cfg.buffer_steps = 30
    cfg.warmup_steps = 12
    cfg.iterations = 2
    cfg.ckpt_every = 2
    cfg.log_every = 1
    cfg.compile_world_model = False
    cfg.compile_policy = False
    cfg.world_model["hidden"] = [64, 64]
    cfg.world_model["window"] = 3
    cfg.world_model["batches"] = 1
    cfg.world_model["batch_size"] = 8
    cfg.policy["hidden"] = [64, 32]
    cfg.policy["critic_hidden"] = [64, 32]
    cfg.policy["horizon"] = 4
    cfg.policy["batch_size"] = 8
    cfg.policy["wm_only_iters"] = 0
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
    cfg.amp_prior["ramp_iters"] = 1

    sim = FakeLocoSim(cfg.num_envs, "cpu")
    trainer = Trainer(cfg, sim=sim)
    trainer.run()

    ckpt = tmp_path / "run_wgan" / "last.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "amp_prior" in state
    lines = (tmp_path / "run_wgan" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last_m = json.loads(lines[-1])
    for key in (
        "amp_loss",
        "amp_gp",
        "amp_d_demo",
        "amp_d_robot",
        "amp_ramp",
        "amp_r_style",
        "amp_tgate",
        "task_sim_r",
        "reg_sim_r",
        "style_sim_r",
        "trip_rate",
        "trip_sev",
        "edge_rate",
    ):
        assert key in last_m, f"Missing {key}"
    assert abs(last_m["sim_r"] - (last_m["task_sim_r"] + last_m["reg_sim_r"] + last_m["style_sim_r"])) < 1e-4


def test_amp_terrain_gate_flat_vs_stairs():
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    # Build a heightmap that is flat on x < 0 and 20cm stairs on x >= 0
    h = torch.zeros(100, 40)
    for ix in range(50, 100):
        step_idx = (ix - 50) // 4
        h[ix, :] = 0.20 * step_idx
    hm = HeightMap(h, (-5.0, -2.0), 0.1)
    hm.build_support_field()
    hm.build_edge_field()
    mdp = MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
    )

    s_flat = list(_random_state(2))
    s_flat[0] = torch.tensor([[-3.0, 0.0, 0.78], [-2.5, 0.0, 0.78]])
    g_flat = mdp.amp_terrain_gate(mdp.context(tuple(s_flat)), min_weight=0.25, scale=0.05)
    assert torch.allclose(g_flat, torch.ones_like(g_flat), atol=1e-5)

    s_stairs = list(_random_state(2))
    s_stairs[0] = torch.tensor([[1.0, 0.0, 1.38], [1.5, 0.0, 1.58]])
    g_stairs = mdp.amp_terrain_gate(mdp.context(tuple(s_stairs)), min_weight=0.25, scale=0.05)
    assert (g_stairs < 0.30).all() and (g_stairs >= 0.25).all()

    # Disabled mode (min_weight=1.0) is an exact no-op
    g_off = mdp.amp_terrain_gate(mdp.context(tuple(s_stairs)), min_weight=1.0, scale=0.05)
    assert torch.allclose(g_off, torch.ones_like(g_off))


def test_resume_applies_updated_reward_and_amp_prior(tmp_path):
    ckpt_path = tmp_path / "old.pt"
    old_cfg = json.loads((REPO_ROOT / "config_amp.json").read_text(encoding="utf-8"))
    old_cfg["reward"]["w_torso_roll"] = -2.0
    old_cfg["reward"]["impact_n"] = 360.0
    old_cfg["terrain"]["stones_share"] = 0.4
    old_cfg["amp_prior"]["terrain_min"] = 1.0
    torch.save({"config": old_cfg}, ckpt_path)

    cfg = load_config(REPO_ROOT / "config_amp.json", resume=str(ckpt_path), restore_training_config=True)
    assert cfg.reward["w_torso_roll"] == -5.0
    assert cfg.reward["w_torso_roll_rate"] == -0.25
    assert cfg.reward["w_dev_waist"] == -0.15
    assert cfg.reward["w_edge"] == -0.5
    assert cfg.reward["w_clearance"] == -2.0
    assert cfg.reward["clearance_target"] == 0.1
    assert cfg.reward["impact_n"] == 360.0
    assert cfg.reward["impact_n_down"] == 450.0
    assert cfg.amp_prior["stairs_down_weight"] == 1.0
    assert cfg.terrain["stones_share"] == 0.6
    assert cfg.amp_prior["style_scale"] == 15.0
    assert cfg.amp_prior["terrain_min"] == 0.35
    assert cfg.amp_prior["terrain_scale"] == 0.03


def test_stair_datasets_and_multi_expert_amp_routing():
    up_path = REPO_ROOT / "data" / "amp_g1_wgan_stairs_up.npz"
    dn_path = REPO_ROOT / "data" / "amp_g1_wgan_stairs_down.npz"
    assert up_path.exists() and dn_path.exists()

    for p in (up_path, dn_path):
        raw = np.load(p)
        assert not any("jog" in str(c).lower() for c in raw["clip_names"]), f"jog clip found in {p.name}"
        ds = AMPMotionDataset(p, window=10, device=torch.device("cpu"))
        assert ds.frame_dim == AMP_FRAME_DIM == 76
        wins = ds.sample(32)
        assert wins.shape == (32, 10, 76) and torch.isfinite(wins).all()
        g_b = wins[..., 2 * NUM_JOINTS + 3 : 2 * NUM_JOINTS + 6]
        assert torch.allclose(g_b.norm(dim=-1), torch.ones(32, 10), atol=1e-2)

    # Test routing weights: flat -> D_flat, ascending stairs -> D_stairs_up, descending stairs -> D_stairs_down,
    # and deep stepping-stone pit (-1.0 m) -> excluded from D_stairs_down!
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    # x in [-5, 19]: flat [-5, 0], up stairs [0, 5], steep down stairs [5, 10], lava pit [10.4, 14], down slope [14, 19]
    h = torch.zeros(240, 40)
    lava = torch.zeros(240, 40)
    stair = torch.zeros(240, 40)
    for ix in range(50, 100):
        h[ix, :] = 0.22 * ((ix - 50) // 3)
    peak = float(h[99, 0])
    for ix in range(100, 150):
        h[ix, :] = peak - 0.22 * ((ix - 100) // 3)
    stair[50:150, :] = 1.0
    h[150:155, :] = 0.0
    h[155:190, :] = -1.0
    lava[155:190, :] = 1.0
    for ix in range(190, 240):
        h[ix, :] = -0.04 * (ix - 190)  # steep non-stair slope (stair == 0)
    hm = HeightMap(h, (-5.0, -2.0), 0.1, lava=lava, stair=stair)
    hm.build_support_field()
    hm.build_edge_field()
    mdp = MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
    )

    s = list(_random_state(5))
    s[0] = torch.tensor(
        [[-3.0, 0.0, 0.78], [2.0, 0.0, 1.68], [7.0, 0.0, 1.68], [10.2, 0.0, 0.78], [16.5, 0.0, -0.22]]
    )
    wf, wu, wd = mdp.amp_expert_weights(mdp.context(tuple(s)))
    # update_amp uses amp_routing_context: must match full context() bit-for-bit (including stair_mask & lava!)
    wf_r, wu_r, wd_r = mdp.amp_expert_weights(mdp.amp_routing_context(tuple(s)))
    assert torch.allclose(wf, wf_r) and torch.allclose(wu, wu_r) and torch.allclose(wd, wd_r)
    # Flat: 100% flat, 0% stairs
    assert float(wf[0]) > 0.999 and float(wu[0]) < 1e-4 and float(wd[0]) < 1e-4
    # Ascending stairs (stair=1): > 90% stairs_up
    assert float(wu[1]) > 0.90 and float(wd[1]) < 0.05 and float(wf[1]) < 0.05
    # Steep descending stairs (stair=1): > 90% stairs_down
    assert float(wd[2]) > 0.90 and float(wu[2]) < 0.05 and float(wf[2]) < 0.05
    # Lava pit (stair=0, lava=1): excluded from D_stairs_down!
    assert float(wd[3]) < 1e-4 and float(wu[3]) < 1e-4
    # Non-stair descending slope (stair=0): excluded from D_stairs_up/down -> falls back to D_flat!
    assert float(wd[4]) < 1e-4 and float(wu[4]) < 1e-4 and float(wf[4]) > 0.30

    # Multi-expert update + BPTT + backward-compatible resume from single-expert checkpoint
    cfg = AMPConfig(
        enabled=True,
        dataset_path=str(DATASET_PATH),
        stairs_up_dataset_path=str(up_path),
        stairs_down_dataset_path=str(dn_path),
        frames=4,
        hidden=(64, 32),
        style_scale=15.0,
        batch_size=32,
        steps=1,
    )
    trainer = AMPTrainer(cfg, dev)
    assert trainer.has_stair_experts
    rob = torch.randn(32, 4, AMP_FRAME_DIM)
    m = trainer.update_multi(rob, torch.ones(32), torch.ones(32), torch.ones(32))
    assert "amp_up_d_robot" in m and "amp_down_d_robot" in m
    wins = torch.randn(8, 4, AMP_FRAME_DIM, requires_grad=True)
    r = trainer.style_reward_multi(wins, torch.full((8,), 0.2), torch.full((8,), 0.5), torch.full((8,), 0.3))
    r.mean().backward()
    assert wins.grad is not None and wins.grad.abs().sum() > 0

    # Loading a legacy single-expert state_dict (no stairs_up/down keys) must succeed cleanly
    legacy_sd = {"disc": trainer.disc.state_dict(), "opt": trainer.opt.state_dict()}
    trainer.load_state_dict(legacy_sd)


def test_hurdle_terrain_and_loophole_free_obs_clear():
    from tgi_genesis.mdp import RewardConfig
    from tgi_genesis.terrain_gen import generate_terrain_grid

    # 1) hurdle_only curriculum grid: 60% hurdles + 20% random_rough + 20% flat, flat 2m x 2m spawn center
    grid = generate_terrain_grid(size=(8.0, 8.0), border_width=2.0, num_rows=10, num_cols=10, hm_res=0.04, hurdle_only=True)
    assert grid.terrain_names == ("hurdles", "random_rough", "flat")
    assert float(grid.heights.max()) >= 0.11
    # Center of row 9 col 0 hurdle tile must be flat 0.0
    ox, oy = grid.origin_xy
    cx, cy, cz = grid.terrain_origins[9, 0]
    assert cz == 0.0
    icx, icy = round((cx - ox) / 0.04), round((cy - oy) / 0.04)
    assert float(grid.heights[icx - 10 : icx + 11, icy - 10 : icy + 11].abs().max() if hasattr(grid.heights, "abs") else abs(grid.heights[icx - 10 : icx + 11, icy - 10 : icy + 11]).max()) == 0.0

    # 2) Loophole-free r_obs_clear (no 1-contact shutoff on wall impact/grind, 0 on planted flat stance, pure vertical grad)
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)

    h = torch.zeros(200, 60)
    stair = torch.zeros(200, 60)
    h[55:56, :] = 0.10    # x = 1.20m (4cm thin plank)
    h[105:108, :] = 0.10  # x = 3.20m (stair)
    stair[90:125, :] = 1.0
    h[155:175, :] = -0.10  # x = 5.20m (descending drop)

    hm = HeightMap(h, (-1.0, -1.2), 0.04, stair=stair)
    hm.build_support_field()
    hm.build_edge_field()
    rcfg = RewardConfig(w_obs_clear=-10.0)
    mdp = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), rcfg)
    mdp_off = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), RewardConfig(w_obs_clear=0.0))

    def eval_obs(x_foot: float, z_foot: float, vx_foot: float, is_stair_val: float, contact_r: float = 0.0):
        fp = torch.tensor([[[x_foot, 0.1, 0.0], [x_foot, -0.1, z_foot]]], requires_grad=True)
        fv = torch.tensor([[[0.0, 0.0, 0.0], [vx_foot, 0.0, 0.0]]], requires_grad=True)
        st_m = (
            torch.tensor([[x_foot, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.tensor([[0.6, 0.0, 0.0]]),
            torch.zeros(1, 3),
            default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
        ctx_m = mdp.context(st_m)
        ctx_m["fp"] = fp
        ctx_m["fv"] = fv
        ctx_m["clear"] = torch.tensor([[0.0, z_foot]])
        ctx_m["ff"] = torch.zeros(1, 2)
        ctx_m["is_stair"] = torch.tensor([is_stair_val])
        t_on, _ = mdp.reward_components(st_m, ctx_m, torch.tensor([[1.0, contact_r]]), torch.zeros(1, NUM_JOINTS), torch.zeros(1, NUM_JOINTS), torch.tensor([[0.6, 0.0, 0.0]]), 0.02)
        t_off, _ = mdp_off.reward_components(st_m, ctx_m, torch.tensor([[1.0, contact_r]]), torch.zeros(1, NUM_JOINTS), torch.zeros(1, NUM_JOINTS), torch.tensor([[0.6, 0.0, 0.0]]), 0.02)
        r_obs = t_on - t_off
        g_fp, g_fv = torch.autograd.grad(r_obs.sum(), (fp, fv), allow_unused=True)
        return float(r_obs.detach()), g_fp, g_fv

    assert eval_obs(0.0, 0.08, 1.5, 0.0)[0] == 0.0        # flat ground
    assert eval_obs(5.05, 0.08, 1.5, 0.0)[0] == 0.0       # descending drop
    assert eval_obs(3.05, 0.08, 1.5, 1.0)[0] == 0.0       # stair tile excluded
    assert eval_obs(1.06, 0.01, 0.0, 0.0, contact_r=1.0)[0] == 0.0  # planted flat stance foot: 0!

    # Swinging foot approaching 4cm plank: pure upward vertical gradient
    r_sw, g_fp, g_fv = eval_obs(1.06, 0.06, 1.5, 0.0, contact_r=0.0)
    assert r_sw < -0.005
    assert float(g_fp[0, 1, 2]) > 0.0
    assert abs(float(g_fp[0, 1, 0])) == 0.0 and abs(float(g_fp[0, 1, 1])) == 0.0
    assert g_fv is None or torch.allclose(g_fv, torch.zeros_like(g_fv), atol=1e-7)

    # Wall impact (contact=1, z=3.6cm) & backward wall rebound (vx=-0.5): MUST STILL FIRE (no shutoff loophole!)
    r_hit, g_hit, _ = eval_obs(1.08, 0.036, 0.0, 0.0, contact_r=1.0)
    r_reb, g_reb, _ = eval_obs(1.08, 0.036, -0.5, 0.0, contact_r=1.0)
    assert r_hit < -0.01 and float(g_hit[0, 1, 2]) > 0.0
    assert r_reb < -0.01 and float(g_reb[0, 1, 2]) > 0.0


def test_corridor_scan_anti_aliasing_mirror_and_zero_init_expansion():
    from tgi_genesis.g1 import EXTRA_OBS_DIM, FOOTHOLD_SCAN_DIM, PROPRIO_DIM, mirror_scan
    from tgi_genesis.policy import Policy
    from tgi_genesis.trainer import Trainer

    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)

    # 4cm thin vertical plank (+10cm) at x = 1.20m (1 heightmap node wide)
    h = torch.zeros(120, 40)
    h[55:56, :] = 0.10  # origin (-1.0, -0.8), res=0.04 -> ix=55 is x=1.20m
    hm = HeightMap(h, (-1.0, -0.8), 0.04)
    hm.build_support_field()
    hm.build_edge_field()
    mdp = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))

    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    # Sweep foot_x every 1cm from 0.88m to 1.14m while FPM foothold is 0.50m past plank (7x7 blind!)
    fh_far = torch.tensor([[[0.60, 0.10], [0.60, -0.10]]])
    for step_cm in range(88, 115):
        fx = step_cm / 100.0
        st = (
            torch.tensor([[fx + 0.10, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.tensor([[0.6, 0.0, 0.0]]),
            torch.zeros(1, 3),
            default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
        ctx = mdp.context(st)
        ctx["fp"] = torch.tensor([[[fx, 0.10, 0.02], [fx, -0.10, 0.02]]])
        extra = mdp.perceive(st, ctx, fh_far, noise=False, command=cmd)
        assert extra.shape == (1, EXTRA_OBS_DIM)
        corr = extra[0, FOOTHOLD_SCAN_DIM:].view(2, 8)
        # Every 1cm position MUST detect the +10cm plank (h_max - sole_z = 0.10 - 0.02 = +0.08m) -> 0% aliasing!
        assert float(corr[0].max()) >= 0.079, f"Left corridor missed 4cm plank at fx={fx:.2f}m"
        assert float(corr[1].max()) >= 0.079, f"Right corridor missed 4cm plank at fx={fx:.2f}m"

    # Mirror scan swaps left/right corridor halves cleanly
    raw = torch.randn(4, EXTRA_OBS_DIM)
    mir = mirror_scan(raw)
    assert mir.shape == raw.shape
    torch.testing.assert_close(mir[:, FOOTHOLD_SCAN_DIM : FOOTHOLD_SCAN_DIM + 8], raw[:, FOOTHOLD_SCAN_DIM + 8 :])
    torch.testing.assert_close(mir[:, FOOTHOLD_SCAN_DIM + 8 :], raw[:, FOOTHOLD_SCAN_DIM : FOOTHOLD_SCAN_DIM + 8])
    torch.testing.assert_close(mirror_scan(mir), raw)

    # Zero-init policy expansion (102 -> 118): exact output parity + non-zero gradients on new 16 columns
    pi_old = Policy(PROPRIO_DIM, 1, (128, 64), extra_dim=FOOTHOLD_SCAN_DIM)
    pi_new = Policy(PROPRIO_DIM, 1, (128, 64), extra_dim=EXTRA_OBS_DIM)
    expanded = Trainer._load_policy_state(pi_new, pi_old.state_dict())
    assert expanded is True
    obs = torch.randn(5, 1, PROPRIO_DIM)
    ex_118 = torch.randn(5, EXTRA_OBS_DIM)
    torch.testing.assert_close(pi_new(obs, ex_118), pi_old(obs, ex_118[..., :FOOTHOLD_SCAN_DIM]), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pi_new.extra_norm.var[FOOTHOLD_SCAN_DIM:], torch.full((16,), 0.05**2))
    loss = pi_new(obs, ex_118).pow(2).sum()
    loss.backward()
    new_col_grad = pi_new.network[0].weight.grad[:, PROPRIO_DIM + FOOTHOLD_SCAN_DIM :]
    assert float(new_col_grad.abs().sum()) > 0.0


def test_hurdle_mask_and_early_termination():
    from tgi_genesis.mdp import RewardConfig
    from tgi_genesis.terrain_gen import generate_terrain_grid

    # 1) hurdle_mask must be active ONLY on raised bars inside hurdles columns, and 0 on random_rough & flat!
    grid = generate_terrain_grid(size=(8.0, 8.0), border_width=2.0, num_rows=4, num_cols=10, hm_res=0.04, hurdle_only=True)
    assert grid.hurdle_mask is not None
    assert float(grid.hurdle_mask.max()) == 1.0
    # Columns 6..7 are random_rough, 8..9 are flat (10 cols -> 6 hurdles, 2 rough, 2 flat)
    ox, oy = grid.origin_xy
    for col in (6, 7, 8, 9):
        cx, cy, _ = grid.terrain_origins[3, col]
        icx, icy = round((cx - ox) / 0.04), round((cy - oy) / 0.04)
        patch = grid.hurdle_mask[icx - 90 : icx + 90, icy - 90 : icy + 90]
        assert float(patch.max()) == 0.0, f"hurdle_mask must be 0 on non-hurdle col {col}"

    # 2) Verify hurdle_hit & differentiable soft_termination on a 4cm (+10cm) hurdle bar
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)

    h = torch.zeros(120, 40)
    hurdle = torch.zeros(120, 40)
    h[55:56, :] = 0.10       # x = 1.20m hurdle bar
    hurdle[55:56, :] = 1.0
    h[80:85, :] = 0.10       # x = 2.20m non-hurdle rough rock (hurdle == 0!)
    hm = HeightMap(h, (-1.0, -0.8), 0.04, hurdle=hurdle)
    hm.build_support_field()
    hm.build_edge_field()
    rcfg = RewardConfig(hurdle_clear=0.008)
    mdp = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), rcfg)

    def eval_term(foot_x: float, foot_z: float):
        st = (
            torch.tensor([[foot_x, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.tensor([[0.6, 0.0, 0.0]]),
            torch.zeros(1, 3),
            default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
        # Override foot_pos_w via patched context to test exact sole geometry cleanly
        fp = torch.tensor([[[foot_x - 0.30, 0.10, 0.0], [foot_x, -0.10, foot_z]]], requires_grad=True)
        fr = torch.eye(3).view(1, 1, 3, 3).expand(1, 2, 3, 3)
        pts = mdp.terrain._points(fp[..., :2], mdp.terrain._yaw2(fr), mdp.hurdle_sole_grid)
        sole_z = fp[..., 2:3].expand(-1, -1, pts.shape[-2])
        hm_pts = hm.query_hurdle_nearest(pts)
        h_gap = torch.where(hm_pts > 0.5, sole_z - hm.query_nearest(pts), torch.ones_like(sole_z))
        ctx = mdp.context(st)
        ctx["fp"] = fp
        ctx["hurdle_on"] = hm_pts.amax(dim=-1)
        ctx["hurdle_gap"] = h_gap.gather(-1, h_gap.detach().argmin(-1, keepdim=True)).squeeze(-1)
        hit = bool(mdp.hurdle_hit(ctx)[0])
        sterm = mdp.soft_termination(st, ctx)[0]
        g_fp = torch.autograd.grad(sterm, fp, allow_unused=True)[0]
        return hit, float(sterm.detach()), float(g_fp[0, 1, 2]) if g_fp is not None else 0.0

    # Cleanly standing 5cm before hurdle (toe at 1.15m < 1.18m): alive!
    hit, sterm, _ = eval_term(1.05, 0.00)
    assert (not hit) and sterm < 0.02
    # Cleanly stepping OVER hurdle (+3.5cm above 10cm bar): alive!
    hit, sterm, _ = eval_term(1.18, 0.135)
    assert (not hit) and sterm < 0.02
    # Kicking hurdle face (toe on 1.20m bar at z=5cm): TERMINATES + strong upward gradient (d(term)/dz < 0)!
    hit, sterm, g_z = eval_term(1.12, 0.05)
    assert hit and sterm > 0.99
    # Stepping on top of narrow hurdle (z=10cm, gap=0): TERMINATES + d(term)/dz < 0!
    hit, sterm, g_z = eval_term(1.20, 0.10)
    assert hit and sterm > 0.80 and g_z < -1.0
    # Stepping on non-hurdle +10cm rough rock (x=2.20m, hurdle_mask=0): ZERO false positive!
    hit, sterm, _ = eval_term(2.20, 0.10)
    assert (not hit) and sterm < 0.02


def test_corridor_reference_invariants_and_full_terrain_hurdles():
    from tgi_genesis.g1 import FOOTHOLD_SCAN_DIM
    from tgi_genesis.terrain_gen import generate_terrain_grid

    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    fh_far = torch.tensor([[[0.60, 0.10], [0.60, -0.10]]])

    def eval_corr(h_grid: torch.Tensor, fp_l: tuple[float, float, float], fp_r: tuple[float, float, float]):
        hm = HeightMap(h_grid, (-1.0, -0.8), 0.04)
        hm.build_support_field()
        hm.build_edge_field()
        mdp = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))
        st = (
            torch.tensor([[0.80, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.tensor([[0.6, 0.0, 0.0]]),
            torch.zeros(1, 3),
            default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
        ctx = mdp.context(st)
        fp = torch.tensor([[fp_l, fp_r]], dtype=torch.float32, requires_grad=True)
        ctx["fp"] = fp
        extra = mdp.perceive(st, ctx, fh_far, noise=False, command=cmd)
        corr = extra[0, FOOTHOLD_SCAN_DIM:].view(2, 8)
        assert not corr.requires_grad, "corridor_scan must be pure detached perception (no sole_z BPTT coupling)"
        return corr

    # 1) Pure flat ground: swing foot lifted to 8cm -> corridor MUST be identically 0.0 (zero -sole_z press-down!)
    h_flat = torch.zeros(120, 40)
    c_flat = eval_corr(h_flat, (0.80, 0.10, 0.00), (0.85, -0.10, 0.08))
    torch.testing.assert_close(c_flat, torch.zeros_like(c_flat), atol=1e-6, rtol=0.0)

    # 2) Stairs down / box step-down: low foot L on -15cm step, high foot R on 0.0 step -> ZERO false bump on R's own step!
    h_dn = torch.zeros(120, 40)
    h_dn[50:, :] = -0.15  # drop-off at x = 1.00m (ix=50)
    c_dn = eval_corr(h_dn, (1.10, 0.10, -0.15), (0.84, -0.10, 0.00))
    # High foot R bins 0..3 ([0.88..1.00]m) on upper step must read 0.0 (not +0.15m!), bins past 1.00m read -0.15m
    assert float(c_dn[1, :3].abs().max()) < 1e-6, f"Stairs-down crosstalk on high foot R: {c_dn[1]}"
    assert float(c_dn[1, 5:].max()) <= -0.149, f"Expected -0.15m drop-off ahead of R: {c_dn[1]}"

    # 3) Stepping stones (-2.0m pit): stance L on Stone A (0.0), swing R flying over -2.0m pit -> next stone (0.0) reads 0.0!
    h_stone = torch.zeros(120, 40)
    h_stone[45:52, :] = -2.0  # -2.0m pit over x in [0.80, 1.08)m, Stone B starts at x=1.08m (0.0m)
    c_stone = eval_corr(h_stone, (0.72, 0.10, 0.00), (0.92, -0.10, 0.08))
    # Swing foot R is over -2.0m pit; bins hitting Stone B (0.0m) MUST read 0.0, NOT +0.50m fake wall!
    assert float(c_stone[1, 4:].abs().max()) < 1e-6, f"Stepping-stone pit exploded corridor: {c_stone[1]}"

    # 4) 4cm thin plank (+10cm): swing foot ALREADY lifted to 10.5cm -> still sees full +0.10m (no early shutoff at 10cm!)
    h_bar = torch.zeros(120, 40)
    h_bar[55:56, :] = 0.10  # x = 1.20m
    c_bar = eval_corr(h_bar, (0.80, 0.10, 0.00), (1.02, -0.10, 0.105))
    assert float(c_bar[1].max()) >= 0.099, f"Corridor prematurely shut off above 10cm bar: {c_bar[1]}"

    # 5) Full terrain with hurdle_cols=2 preserves all 11 upstream terrain types + adds 2 hurdle columns (23 total)
    grid = generate_terrain_grid(
        size=(8.0, 8.0), border_width=2.0, num_rows=4, num_cols=20, hm_res=0.04, stones_share=0.6, pit_step=0.05, hurdle_cols=2
    )
    assert len(grid.col_type) == 23
    assert "hurdles" in grid.terrain_names
    assert "pyramid_stairs" in grid.terrain_names and "pyramid_stairs_inv" in grid.terrain_names
    assert "stepping_stones" in grid.terrain_names and "flat" in grid.terrain_names
    hurdle_idx = grid.terrain_names.index("hurdles")
    assert int((grid.col_type == hurdle_idx).sum()) == 2
    assert grid.hurdle_mask is not None and float(grid.hurdle_mask.max()) == 1.0

