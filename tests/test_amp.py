"""Unit tests for InstantAMP WGAN-GP dataset, 76-dim amp_frame, WGAN-GP critic, and TGI BPTT integration."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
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
    old_cfg["amp_prior"]["terrain_min"] = 1.0
    torch.save({"config": old_cfg}, ckpt_path)

    cfg = load_config(REPO_ROOT / "config_amp.json", resume=str(ckpt_path), restore_training_config=True)
    assert cfg.reward["w_torso_roll"] == -10.0
    assert cfg.reward["w_edge"] == -1.5
    assert cfg.reward["w_clearance"] == -4.0
    assert cfg.reward["clearance_target"] == 0.04
    assert cfg.reward["clearance_relief_gain"] == 2.5
    assert cfg.reward["clearance_max_extra"] == 0.13
    assert cfg.amp_prior["style_scale"] == 15.0
    assert cfg.amp_prior["terrain_min"] == 0.35
    assert cfg.amp_prior["terrain_scale"] == 0.03


def test_terrain_adaptive_clearance_flat_vs_rough():
    from tgi_genesis.mdp import RewardConfig

    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    # Flat on x < 0, uniform [0, 0.10] rough bumps on x >= 0
    gen = torch.Generator().manual_seed(0)
    h = torch.zeros(100, 40)
    h[50:, :] = torch.rand((50, 40), generator=gen) * 0.10
    hm = HeightMap(h, (-5.0, -2.0), 0.1)
    hm.build_support_field()
    hm.build_edge_field()

    rcfg_adapt = RewardConfig(w_clearance=-5.0, clearance_target=0.10, clearance_relief_gain=1.5, clearance_max_extra=0.08)
    rcfg_fixed = RewardConfig(w_clearance=-5.0, clearance_target=0.10, clearance_relief_gain=0.0)
    mdp_adapt = MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
        rcfg_adapt,
    )
    mdp_fixed = MDP(
        kin,
        TerrainFeatures(hm, dev),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        lo,
        hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE),
        rcfg_fixed,
    )

    # Check amp_terrain_gate attenuates on rough_10cm with scale=0.02 while staying 1.0 on flat
    s_flat = list(_random_state(2))
    s_flat[0] = torch.tensor([[-3.0, 0.0, 0.78], [-2.5, 0.0, 0.78]])
    s_rough = list(_random_state(2))
    s_rough[0] = torch.tensor([[1.5, 0.0, 0.78], [2.0, 0.0, 0.78]])
    g_flat = mdp_adapt.amp_terrain_gate(mdp_adapt.context(tuple(s_flat)), min_weight=0.15, scale=0.02)
    g_rough = mdp_adapt.amp_terrain_gate(mdp_adapt.context(tuple(s_rough)), min_weight=0.15, scale=0.02)
    assert torch.allclose(g_flat, torch.ones_like(g_flat), atol=1e-5)
    assert (g_rough < 0.35).all() and (g_rough >= 0.15).all()

    # Check adaptive clearance: identical to fixed on flat, stricter when foot gap_min=0.11m on rough
    cmd = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0]])
    contact = torch.zeros(2, 2)
    act = torch.zeros(2, NUM_JOINTS)
    for is_rough, st in ((False, tuple(s_flat)), (True, tuple(s_rough))):
        ctx_a = dict(mdp_adapt.context(st), ff=torch.zeros(2, 2))
        ctx_f = dict(mdp_fixed.context(st), ff=torch.zeros(2, 2))
        ctx_a["gap_min"] = torch.full((2, 2), 0.11)
        ctx_f["gap_min"] = torch.full((2, 2), 0.11)
        ctx_a["fv"] = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        ctx_f["fv"] = ctx_a["fv"]
        ta, _ = mdp_adapt.reward_components(st, ctx_a, contact, act, act, cmd, 0.02)
        tf, _ = mdp_fixed.reward_components(st, ctx_f, contact, act, act, cmd, 0.02)
        if not is_rough:
            assert torch.allclose(ta, tf, atol=1e-6)
        else:
            assert (ta < tf - 1e-4).all()


def test_stair_datasets_and_multi_expert_amp_routing():
    up_path = REPO_ROOT / "data" / "amp_g1_wgan_stairs_up.npz"
    dn_path = REPO_ROOT / "data" / "amp_g1_wgan_stairs_down.npz"
    assert up_path.exists() and dn_path.exists()

    for p in (up_path, dn_path):
        ds = AMPMotionDataset(p, window=10, device=torch.device("cpu"))
        assert ds.frame_dim == AMP_FRAME_DIM == 76
        wins = ds.sample(32)
        assert wins.shape == (32, 10, 76) and torch.isfinite(wins).all()
        g_b = wins[..., 2 * NUM_JOINTS + 3 : 2 * NUM_JOINTS + 6]
        assert torch.allclose(g_b.norm(dim=-1), torch.ones(32, 10), atol=1e-2)

    # Test routing weights: flat -> D_flat, ascending stairs -> D_stairs_up, descending stairs -> D_stairs_down
    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    # x in [-5, 10]: flat on [-5, 0], up stairs on [0, 5], down stairs on [5, 10]
    h = torch.zeros(150, 40)
    for ix in range(50, 100):
        h[ix, :] = 0.20 * ((ix - 50) // 4)
    peak = float(h[99, 0])
    for ix in range(100, 150):
        h[ix, :] = peak - 0.20 * ((ix - 100) // 4)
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

    s = list(_random_state(3))
    s[0] = torch.tensor([[-3.0, 0.0, 0.78], [2.0, 0.0, 1.78], [7.0, 0.0, 1.78]])
    wf, wu, wd = mdp.amp_expert_weights(mdp.context(tuple(s)))
    # Flat: 100% flat, 0% stairs
    assert float(wf[0]) > 0.999 and float(wu[0]) < 1e-4 and float(wd[0]) < 1e-4
    # Ascending stairs: > 90% stairs_up
    assert float(wu[1]) > 0.90 and float(wd[1]) < 0.05 and float(wf[1]) < 0.05
    # Descending stairs: > 90% stairs_down
    assert float(wd[2]) > 0.90 and float(wu[2]) < 0.05 and float(wf[2]) < 0.05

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
