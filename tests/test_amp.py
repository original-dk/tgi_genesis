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
    old_cfg["policy"].pop("terrain_id", None)
    torch.save({"config": old_cfg}, ckpt_path)

    cfg = load_config(REPO_ROOT / "config_amp.json", resume=str(ckpt_path), restore_training_config=True)
    assert cfg.policy["terrain_id"] is True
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
    assert cfg.terrain["thin_plank_only"] is True
    assert cfg.terrain["hurdle_cols"] == 0
    assert cfg.terrain["phys_res"] == 0.02
    assert cfg.reward["w_foot_colli"] == -40.0
    assert cfg.reward["foot_colli_dist"] == 0.45
    assert cfg.reward["minimal_reward"] is True
    assert cfg.amp_prior["style_scale"] == 15.0
    assert cfg.amp_prior["terrain_min"] == 0.35
    assert cfg.amp_prior["terrain_scale"] == 0.03
    assert cfg.amp_prior["foot_colli_scale"] == 0.05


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


def test_corridor_scan_invariants_expansion_and_hurdle_terrain():
    from tgi_genesis.g1 import EXTRA_OBS_DIM, FOOTHOLD_SCAN_DIM, PROPRIO_DIM, mirror_scan
    from tgi_genesis.policy import Policy
    from tgi_genesis.terrain_gen import generate_terrain_grid
    from tgi_genesis.trainer import Trainer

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
        ctx["fp"] = torch.tensor([[fp_l, fp_r]], dtype=torch.float32, requires_grad=True)
        extra = mdp.perceive(st, ctx, fh_far, noise=False, command=cmd)
        assert extra.shape == (1, EXTRA_OBS_DIM)
        corr = extra[0, FOOTHOLD_SCAN_DIM:].view(2, 8)
        assert not corr.requires_grad, "corridor_scan must be pure detached perception"
        return corr

    # 1) 4cm thin plank (+10cm) anti-aliasing sweep across every 1cm offset over [4..60]cm (0% Nyquist aliasing!)
    h_bar = torch.zeros(120, 40)
    h_bar[55:56, :] = 0.10  # x = 1.20m (nearest-neighbor band [1.18, 1.22]m)
    for step_cm in range(62, 115):
        fx = step_cm / 100.0
        c = eval_corr(h_bar, (fx, 0.10, 0.00), (fx, -0.10, 0.02))
        assert float(c[0].max()) >= 0.099 and float(c[1].max()) >= 0.099, f"Missed 4cm plank at fx={fx:.2f}m"
    # Verify exact foveated bin mapping: near 4cm bins [4..20], mid 8cm bins [20..36], far 12cm bins [36..60]
    c_far = eval_corr(h_bar, (0.65, 0.10, 0.00), (0.78, -0.10, 0.00))  # L d=55cm (bin 7), R d=42cm (bin 6)
    assert float(c_far[0, 7]) >= 0.099 and float(c_far[0, :7].abs().max()) < 1e-6
    assert float(c_far[1, 6]) >= 0.099 and float(c_far[1, :6].abs().max()) < 1e-6 and float(c_far[1, 7].abs()) < 1e-6
    c_mid = eval_corr(h_bar, (0.88, 0.10, 0.00), (0.96, -0.10, 0.00))  # L d=32cm (bin 5), R d=24cm (bin 4)
    assert float(c_mid[0, 5]) >= 0.099 and float(c_mid[1, 4]) >= 0.099

    # 2) Pure flat ground with swing foot lifted to 8cm -> identically 0.0 (zero -sole_z press-down!)
    c_flat = eval_corr(torch.zeros(120, 40), (0.80, 0.10, 0.00), (0.85, -0.10, 0.08))
    torch.testing.assert_close(c_flat, torch.zeros_like(c_flat), atol=1e-6, rtol=0.0)

    # 3) Stairs down: low foot L on -15cm step, high foot R on 0.0 step -> zero crosstalk on R's own step
    h_dn = torch.zeros(120, 40)
    h_dn[50:, :] = -0.15
    c_dn = eval_corr(h_dn, (1.10, 0.10, -0.15), (0.84, -0.10, 0.00))
    assert float(c_dn[1, :3].abs().max()) < 1e-6

    # 4) Stepping stones (-2.0m pit): stance L on Stone A (0.0), swing R over pit -> next stone reads 0.0 (no explosion!)
    h_stone = torch.zeros(120, 40)
    h_stone[45:52, :] = -2.0
    c_stone = eval_corr(h_stone, (0.72, 0.10, 0.00), (0.92, -0.10, 0.08))
    assert float(c_stone[1, 4:].abs().max()) < 1e-6

    # 5) Mirror symmetry + lossless zero-init 102 -> 118 policy expansion
    raw = torch.randn(4, EXTRA_OBS_DIM)
    mir = mirror_scan(raw)
    torch.testing.assert_close(mir[:, FOOTHOLD_SCAN_DIM : FOOTHOLD_SCAN_DIM + 8], raw[:, FOOTHOLD_SCAN_DIM + 8 :])
    torch.testing.assert_close(mirror_scan(mir), raw)
    pi_old = Policy(PROPRIO_DIM, 1, (128, 64), extra_dim=FOOTHOLD_SCAN_DIM)
    pi_new = Policy(PROPRIO_DIM, 1, (128, 64), extra_dim=EXTRA_OBS_DIM)
    assert Trainer._load_policy_state(pi_new, pi_old.state_dict()) is True
    obs = torch.randn(5, 1, PROPRIO_DIM)
    ex_118 = torch.randn(5, EXTRA_OBS_DIM)
    torch.testing.assert_close(pi_new(obs, ex_118), pi_old(obs, ex_118[..., :FOOTHOLD_SCAN_DIM]), atol=1e-6, rtol=1e-6)

    # 6) hurdle_only (50% hurdles + 20% rough + 30% flat), thin_plank_only (70% 4cm thin + 30% flat), and full-terrain hurdle_cols
    g_h = generate_terrain_grid(size=(8.0, 8.0), border_width=2.0, num_rows=4, num_cols=10, hm_res=0.04, hurdle_only=True)
    assert g_h.terrain_names == ("hurdles", "random_rough", "flat")
    assert list(g_h.col_type).count(0) == 5 and list(g_h.col_type).count(1) == 2 and list(g_h.col_type).count(2) == 3
    g_thin = generate_terrain_grid(
        size=(8.0, 8.0),
        border_width=2.0,
        num_rows=4,
        num_cols=6,
        hm_res=0.04,
        phys_res=0.02,
        hurdle_max_h=0.16,
        thin_plank_only=True,
        track_hurdles=True,
    )
    assert g_thin.terrain_names == ("thin_hurdles", "flat")
    assert list(g_thin.col_type).count(0) == 4 and list(g_thin.col_type).count(1) == 2
    assert torch.from_numpy(g_thin.hurdle_kind).unique().tolist() == [0, 1]
    assert g_thin.heights.max() > 0.14  # hurdle_max_h=0.16 reaches >14cm on top difficulty row
    assert g_thin.phys_res == 0.02 and g_thin.phys_heights is not None
    assert g_thin.phys_heights.shape == (2 * g_thin.heights.shape[0] - 1, 2 * g_thin.heights.shape[1] - 1)
    # Every 1-node 4cm thin plank [0, h, 0] becomes an exact 4cm flat top [0, h, h, h, 0] on the 2cm physics grid
    mid_j = 50 + 100  # center of col 0 (thin_hurdles)
    peak_i = int(g_thin.heights[:, mid_j].argmax())
    peak_h = float(g_thin.heights[peak_i, mid_j])
    assert g_thin.phys_heights[2 * peak_i - 2, 2 * mid_j] == 0.0
    assert g_thin.phys_heights[2 * peak_i - 1, 2 * mid_j] == peak_h
    assert g_thin.phys_heights[2 * peak_i, 2 * mid_j] == peak_h
    assert g_thin.phys_heights[2 * peak_i + 1, 2 * mid_j] == peak_h
    assert g_thin.phys_heights[2 * peak_i + 2, 2 * mid_j] == 0.0
    g_full = generate_terrain_grid(size=(8.0, 8.0), border_width=2.0, num_rows=2, num_cols=20, hm_res=0.04, hurdle_cols=2)
    assert len(g_full.col_type) == 23 and "hurdles" in g_full.terrain_names


def test_bptt_foot_collision_penalty_invariants_and_gradients():
    from tgi_genesis.mdp import RewardConfig

    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)

    def eval_fc(h_grid: torch.Tensor, fp_l, fp_r, fv_l, fv_r, cmd_xy=(0.6, 0.0), clear_lr=(0.0, 0.05), pitch_r_deg=0.0):
        hm = HeightMap(h_grid, (-1.0, -0.8), 0.04)
        hm.build_support_field()
        hm.build_edge_field()
        rcfg = RewardConfig(w_foot_colli=-15.0, foot_colli_dist=0.30, foot_colli_margin=0.03, foot_colli_slope=0.8)
        mdp_on = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), rcfg)
        rcfg_off = RewardConfig(w_foot_colli=0.0)
        mdp_off = MDP(kin, TerrainFeatures(hm, dev), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), rcfg_off)
        st = (
            torch.tensor([[0.90, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.tensor([[cmd_xy[0], cmd_xy[1], 0.0]]),
            torch.zeros(1, 3),
            default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
        cmd = torch.tensor([[cmd_xy[0], cmd_xy[1], 0.0]])
        a = torch.zeros(1, NUM_JOINTS)
        c = torch.tensor([[1.0, 0.0]])
        ctx = mdp_on.context(st)
        fp = torch.tensor([[fp_l, fp_r]], dtype=torch.float32, requires_grad=True)
        fv = torch.tensor([[fv_l, fv_r]], dtype=torch.float32, requires_grad=True)
        pitch = torch.tensor([0.0, pitch_r_deg * (3.141592653589793 / 180.0)], dtype=torch.float32, requires_grad=True)
        # Positive pitch = nose-down (toe dips by -g_x * sin(pitch))
        g_x = mdp_on.terrain.foot_grid[:, 0].view(1, 1, -1)
        sole_z = fp[..., 2:3] - torch.sin(pitch).view(1, 2, 1) * g_x
        sole_min_z = sole_z.gather(-1, sole_z.detach().argmin(-1, keepdim=True)).squeeze(-1)
        ctx["fp"] = fp
        ctx["fv"] = fv
        ctx["sole_min_z"] = sole_min_z
        ctx["clear"] = torch.tensor([list(clear_lr)], dtype=torch.float32)
        ctx["ff"] = torch.zeros(1, 2, dtype=torch.float32)
        t_on, _ = mdp_on.reward_components(st, ctx, c, a, a, cmd, dt=1.0)
        t_off, _ = mdp_off.reward_components(st, ctx, c, a, a, cmd, dt=1.0)
        diff = t_on - t_off  # exact w_foot_colli * r_foot_colli (<= 0)
        g_fp, g_fv, g_p = torch.autograd.grad(diff.sum(), (fp, fv, pitch), allow_unused=True)
        gz = float(g_fp[0, 1, 2]) if g_fp is not None else 0.0
        gv = float(g_fv.abs().sum()) if g_fv is not None else 0.0
        gp = float(g_p[1]) if g_p is not None else 0.0
        return float(diff.detach()), gz, gv, gp

    # 1) Pure flat ground at high swing velocity -> strictly 0.0
    d_flat, _, _, _ = eval_fc(torch.zeros(120, 40), (0.80, 0.10, 0.0), (1.00, -0.10, 0.04), (0, 0, 0), (1.5, 0, 0))
    assert d_flat == 0.0

    # 2) Steep smooth ramp (slope = 0.55 <= 0.8) -> strictly 0.0
    xs = torch.arange(120, dtype=torch.float32) * 0.04
    h_ramp = (xs.unsqueeze(1) * 0.55).expand(120, 40).clone()
    z_r = float(h_ramp[50, 20]) + 0.04
    d_ramp, _, _, _ = eval_fc(h_ramp, (0.80, 0.10, float(h_ramp[45, 20])), (1.00, -0.10, z_r), (0, 0, 0), (1.5, 0, 0))
    assert d_ramp == 0.0, f"Smooth 0.55 ramp triggered foot_colli: {d_ramp}"

    # 3) Small pebbles (+2cm, slope = 0.50 <= 0.8) -> strictly 0.0
    h_peb = torch.zeros(120, 40)
    h_peb[55:56, :] = 0.02
    d_peb, _, _, _ = eval_fc(h_peb, (0.80, 0.10, 0.0), (1.00, -0.10, 0.01), (0, 0, 0), (1.5, 0, 0))
    assert d_peb == 0.0

    # 4) Stairs down / stepping-stone pit -> strictly 0.0
    h_dn = torch.zeros(120, 40)
    h_dn[52:, :] = -0.15
    d_dn, _, _, _ = eval_fc(h_dn, (0.80, 0.10, 0.0), (1.00, -0.10, 0.04), (0, 0, 0), (1.5, 0, 0))
    assert d_dn == 0.0

    # 5) 4cm thin plank (+10cm at x=1.20m): planted stance foot -> 0.0; swinging foot -> strong penalty + pure upward sole_z grad + ZERO v_xy braking grad!
    h_bar = torch.zeros(120, 40)
    h_bar[55:56, :] = 0.10
    d_stance, _, _, _ = eval_fc(h_bar, (0.80, 0.10, 0.0), (1.00, -0.10, 0.0), (0, 0, 0), (0.0, 0, 0), clear_lr=(0.0, 0.0))
    assert d_stance == 0.0, f"Planted stance foot triggered foot_colli: {d_stance}"
    d_swing, gz, gv, _ = eval_fc(h_bar, (0.80, 0.10, 0.0), (1.00, -0.10, 0.05), (0, 0, 0), (1.2, 0, 0), clear_lr=(0.0, 0.05))
    assert d_swing < -0.5, f"Expected strong penalty approaching 4cm plank, got {d_swing}"
    assert gz > 5.0, f"Expected strong upward d(reward)/d(sole_z) > 0, got {gz}"
    assert gv == 0.0, f"BPTT braking shortcut leak: d(reward)/d(v_xy) must be 0, got {gv}"

    # 6) Once flat foot clears above h_obs + margin (10 + 3 = 13cm) -> strictly 0.0!
    d_clear, gz_c, _, _ = eval_fc(h_bar, (0.80, 0.10, 0.0), (1.00, -0.10, 0.135), (0, 0, 0), (1.2, 0, 0), clear_lr=(0.0, 0.135))
    assert d_clear == 0.0 and gz_c == 0.0

    # 7) Omnidirectional: sideways swing (v_y = +1.2 m/s) toward lateral 4cm plank at y=+0.20m -> fires!
    h_lat = torch.zeros(120, 40)
    h_lat[:, 25:26] = 0.10  # y = -0.8 + 25*0.04 = +0.20m
    d_lat, gz_l, gv_l, _ = eval_fc(h_lat, (0.80, -0.20, 0.0), (0.80, 0.00, 0.05), (0, 0, 0), (0.0, 1.2, 0), cmd_xy=(0.0, 0.6))
    assert d_lat < -0.5 and gz_l > 5.0 and gv_l == 0.0

    # 8) v0.5.1 sole_min_z: nose-down toe droop (40 deg) with ankle fp_z=15.2cm > 12+3cm still has toe_z~8.8cm < 12cm ->
    #    must fire strongly AND push pitch toward flat (gp < 0, dorsiflexion), then vanish once leveled flat (pitch=0)!
    h_bar12 = torch.zeros(120, 40)
    h_bar12[55:56, :] = 0.12
    d_droop, gz_d, gv_d, gp_d = eval_fc(
        h_bar12, (0.80, 0.10, 0.0), (1.04, -0.10, 0.152), (0, 0, 0), (1.2, 0, 0), clear_lr=(0.0, 0.152), pitch_r_deg=40.0
    )
    assert d_droop < -0.5, f"Nose-down toe droop over 12cm plank missed by sole_min_z: {d_droop}"
    assert gz_d > 5.0 and gv_d == 0.0 and gp_d < -0.5, f"Expected dorsiflexion grad gp<0, got gz={gz_d}, gv={gv_d}, gp={gp_d}"
    d_level, gz_lv, _, gp_lv = eval_fc(
        h_bar12, (0.80, 0.10, 0.0), (1.04, -0.10, 0.152), (0, 0, 0), (1.2, 0, 0), clear_lr=(0.0, 0.152), pitch_r_deg=0.0
    )
    assert d_level == 0.0 and gz_lv == 0.0 and gp_lv == 0.0


def test_terrain_id_conditioning_for_wm_actor_critic_and_lossless_resume():
    from tgi_genesis.g1 import (
        CONTACT_BODIES,
        EXTRA_OBS_DIM,
        NUM_TERRAIN_IDS,
        PROPRIO_DIM,
        SOLE_HALF,
        TERRAIN_EXTRA_OBS_DIM,
        TERRAIN_NAME_TO_ID,
        XI_NORM_DIM,
        mirror_scan,
    )
    from tgi_genesis.mdp import INV_DIM
    from tgi_genesis.policy import Critic, Policy
    from tgi_genesis.terrain_gen import generate_terrain_grid
    from tgi_genesis.trainer import Trainer
    from tgi_genesis.world_model import ImpulseWorldModel

    dev = torch.device("cpu")
    # 1) Full terrain grid stamps exact canonical terrain IDs per tile (and thin_hurdles maps to hurdles)
    grid = generate_terrain_grid(
        size=(4.0, 4.0), border_width=1.0, num_rows=2, num_cols=14, hm_res=0.04, stones_share=0.3, hurdle_cols=4, seed=0
    )
    hm = grid.to_heightmap(dev)
    for col, t_idx in enumerate(grid.col_type):
        t_name = grid.terrain_names[int(t_idx)]
        cx, cy = float(grid.terrain_origins[0, col, 0]), float(grid.terrain_origins[0, col, 1])
        got_id = int(hm.query_terrain_id(torch.tensor([[cx, cy]]))[0])
        assert got_id == TERRAIN_NAME_TO_ID[t_name], f"col {col} ({t_name}): expected {TERRAIN_NAME_TO_ID[t_name]}, got {got_id}"
    g_thin = generate_terrain_grid(size=(4.0, 4.0), border_width=1.0, num_rows=1, num_cols=2, hm_res=0.04, thin_plank_only=True)
    hm_thin = g_thin.to_heightmap(dev)
    c0 = torch.from_numpy(g_thin.terrain_origins[0:1, 0, :2])
    assert int(hm_thin.query_terrain_id(c0)[0]) == TERRAIN_NAME_TO_ID["hurdles"]

    # 2) WM, Critic, and Policy all receive the 12-dim one-hot terrain ID
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)
    tf_off = TerrainFeatures(hm, dev, use_terrain_id=False)
    tf_on = TerrainFeatures(hm, dev, use_terrain_id=True)
    assert tf_on.wm_dim == tf_off.wm_dim + NUM_TERRAIN_IDS

    mdp_off = MDP(kin, tf_off, default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))
    mdp_on = MDP(kin, tf_on, default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))
    assert mdp_on.critic_dim == mdp_off.critic_dim + NUM_TERRAIN_IDS
    assert mdp_on.extra_dim == TERRAIN_EXTRA_OBS_DIM == EXTRA_OBS_DIM + NUM_TERRAIN_IDS

    hurdle_col = int((grid.col_type == grid.terrain_names.index("hurdles")).nonzero()[0][0])
    hx, hy = float(grid.terrain_origins[0, hurdle_col, 0]), float(grid.terrain_origins[0, hurdle_col, 1])
    st = (
        torch.tensor([[hx, hy, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.6, 0.0, 0.0]]),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    fh = torch.tensor([[[0.2, 0.1], [0.2, -0.1]]])
    ctx_off = mdp_off.context(st)
    ctx_on = mdp_on.context(st)
    ex_off = mdp_off.perceive(st, ctx_off, fh, noise=False, command=cmd)
    ex_on = mdp_on.perceive(st, ctx_on, fh, noise=False, command=cmd)
    assert ex_on.shape == (1, TERRAIN_EXTRA_OBS_DIM)
    torch.testing.assert_close(ex_on[:, :EXTRA_OBS_DIM], ex_off)
    assert int(ex_on[0, EXTRA_OBS_DIM:].argmax()) == TERRAIN_NAME_TO_ID["hurdles"]
    assert int(ctx_on["tf"][0, tf_off.wm_dim :].argmax()) == TERRAIN_NAME_TO_ID["hurdles"]

    # 3) mirror_scan preserves the 12-dim terrain ID symmetrically and is an exact involution
    raw = torch.randn(4, TERRAIN_EXTRA_OBS_DIM)
    mir = mirror_scan(raw)
    torch.testing.assert_close(mir[:, EXTRA_OBS_DIM:], raw[:, EXTRA_OBS_DIM:])
    torch.testing.assert_close(mirror_scan(mir), raw)

    # 4) Lossless zero-init resume expansion from terrain_id=False -> True on WM, Policy, and Critic
    mask = kin.joint_mask(CONTACT_BODIES)
    wm_old = ImpulseWorldModel(tf_off.wm_dim, (64, 64), mask, SOLE_HALF)
    wm_new = ImpulseWorldModel(tf_on.wm_dim, (64, 64), mask, SOLE_HALF)
    assert Trainer._load_expanded_input_state(wm_new, wm_old.state_dict(), "input_normalizer", INV_DIM + tf_off.wm_dim)
    q_tgt = default_q.unsqueeze(0)
    xi_n = torch.zeros(1, XI_NORM_DIM)
    s_old, l_old, f_old, _ = wm_old.step_full(st, ctx_off["tf"], q_tgt, q_tgt, xi_n, ctx_off["geo"])
    s_new, l_new, f_new, _ = wm_new.step_full(st, ctx_on["tf"], q_tgt, q_tgt, xi_n, ctx_on["geo"])
    torch.testing.assert_close(s_new[0], s_old[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(l_new, l_old, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f_new, f_old, atol=1e-6, rtol=1e-6)

    pi_old = Policy(PROPRIO_DIM, 1, (64, 32), extra_dim=EXTRA_OBS_DIM)
    pi_new = Policy(PROPRIO_DIM, 1, (64, 32), extra_dim=TERRAIN_EXTRA_OBS_DIM)
    assert Trainer._load_policy_state(pi_new, pi_old.state_dict())
    obs = torch.randn(1, 1, PROPRIO_DIM)
    torch.testing.assert_close(pi_new(obs, ex_on), pi_old(obs, ex_off), atol=1e-6, rtol=1e-6)

    c_old = Critic(mdp_off.critic_dim, (64, 32))
    c_new = Critic(mdp_on.critic_dim, (64, 32))
    assert Trainer._load_expanded_input_state(c_new, c_old.state_dict(), "norm", INV_DIM + tf_off.wm_dim)
    ct = torch.tensor([[1.0, 0.0]])
    cf_old = mdp_off.critic_features(st, ctx_off, ct, cmd, xi_n)
    cf_new = mdp_on.critic_features(st, ctx_on, ct, cmd, xi_n)
    torch.testing.assert_close(c_new(cf_new), c_old(cf_old), atol=1e-6, rtol=1e-6)


def test_hurdle_minimal_reward_standing_amp_and_base_jam_fix():
    from tgi_genesis.g1 import TERRAIN_NAME_TO_ID
    from tgi_genesis.mdp import RewardConfig

    # 1) Standing clip A026 is packed into amp_g1_wgan_locomotion.npz
    raw = np.load(DATASET_PATH)
    clip_names = [str(c) for c in raw["clip_names"]]
    assert any("step_rotate_idle_000_002__A026.csv" in c for c in clip_names)

    dev = torch.device("cpu")
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), dev)
    lo, hi = kin.soft_joint_limits(0.9)
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=dev)
    action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=dev)

    # Build a heightmap with flat ground on x < 0 (tid=flat) and a 10cm thin plank at x=1.20 (tid=hurdles)
    h_grid = torch.zeros(120, 40)
    h_grid[55:56, :] = 0.10  # x = 1.20m
    tid_grid = torch.zeros(120, 40, dtype=torch.long)
    tid_grid[40:, :] = TERRAIN_NAME_TO_ID["hurdles"]  # x >= 0.60m is hurdles
    hm = HeightMap(h_grid, (-1.0, -0.8), 0.04, stair=torch.zeros_like(h_grid), terrain_id=tid_grid)
    hm.build_support_field()
    hm.build_edge_field()

    rcfg = RewardConfig(
        w_foot_colli=-40.0,
        foot_colli_dist=0.45,
        foot_colli_margin=0.05,
        foot_colli_slope=0.8,
        minimal_reward=True,
    )
    mdp = MDP(kin, TerrainFeatures(hm, dev, use_terrain_id=True), default_q, G1_JOINT_NAMES, lo, hi, action_scale, rcfg)

    # 2) amp_expert_weights coupled with r_foot_colli: stays 1.0 between planks (r_fc=0) and decays smoothly toward
    #    terrain_min=0.35 ONLY when r_foot_colli is active during a crossing!
    st_hurdle = (
        torch.tensor([[0.90, 0.0, 0.78]]),  # base_scan [0.60, 1.20] sees plank (relief>0), yet w_flat stays 1.0 when r_fc=0
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.6, 0.0, 0.0]]),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    ctx_far = mdp.context(st_hurdle)
    ctx_far["fp"] = torch.tensor([[[0.70, 0.10, 0.0], [0.70, -0.10, 0.0]]])  # 50cm away -> r_fc=0
    ctx_far["fv"] = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]])
    r_fc_far = mdp.foot_collision_penalty(st_hurdle, ctx_far, cmd)
    assert float(r_fc_far[0]) == 0.0
    wf_far, _, _ = mdp.amp_expert_weights(ctx_far, terrain_min=0.35, r_foot_colli=r_fc_far, foot_colli_scale=0.05)
    assert float(wf_far[0]) > 0.99

    ctx_cross = mdp.context(st_hurdle)
    ctx_cross["fp"] = torch.tensor([[[0.70, 0.10, 0.0], [1.02, -0.10, 0.03]]])  # 18cm before x=1.20 plank
    ctx_cross["sole_min_z"] = torch.tensor([[0.0, 0.03]])
    ctx_cross["fv"] = torch.tensor([[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]])
    r_fc_cross = mdp.foot_collision_penalty(st_hurdle, ctx_cross, cmd)
    assert float(r_fc_cross[0]) > 0.10
    wf_cross, _, _ = mdp.amp_expert_weights(ctx_cross, terrain_min=0.35, r_foot_colli=r_fc_cross, foot_colli_scale=0.05)
    assert 0.35 <= float(wf_cross[0]) < 0.50

    # 3) minimal_reward masks out r_clearance/r_foothold/r_flat/r_overspeed and r_upright/r_gait/r_torso_roll/r_pose
    #    everywhere, leaving ONLY (r_lin+r_ang+r_foot_colli+r_edge) & (r_impact+r_action_rate+r_slip+r_limits)
    ctx_h = mdp.context(st_hurdle)
    ctx_h["ff"] = torch.zeros(1, 2)
    ctx_h["edge"] = torch.zeros(1, 2)
    ctx_h["flat"] = torch.ones(1, 2)
    ctx_h["unsup"] = torch.ones(1, 2, 2)
    ctx_h["gap_min"] = torch.zeros(1, 2)
    ctx_h["fp"] = torch.tensor([[[0.70, 0.10, 0.0], [0.70, -0.10, 0.0]]])  # 50cm away -> r_foot_colli = 0
    ctx_h["fv"] = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    a = torch.zeros(1, NUM_JOINTS)
    c = torch.tensor([[1.0, 0.0]])
    task_h, reg_h = mdp.reward_components(st_hurdle, ctx_h, c, a, a, cmd, dt=1.0)
    # Exact match: r_lin=1 (+2.0), r_ang=1 (+2.0), r_foot_colli=0, r_edge=0 -> task = +4.0; reg = 0.0
    assert abs(float(task_h[0]) - 4.0) < 1e-4, f"Expected minimal hurdle task=4.0, got {float(task_h[0])}"
    assert abs(float(reg_h[0])) < 1e-4, f"Expected minimal hurdle reg=0.0, got {float(reg_h[0])}"

    # 3b) minimal_reward applies on flat tiles too (no terrain_id gating)
    st_flat = (torch.tensor([[-0.50, 0.0, 0.78]]), *st_hurdle[1:])
    ctx_f = mdp.context(st_flat)
    assert int(ctx_f["tid"][0]) == TERRAIN_NAME_TO_ID["flat"]
    for k in ("ff", "edge", "flat", "unsup", "gap_min", "fv"):
        ctx_f[k] = ctx_h[k]
    ctx_f["fp"] = torch.tensor([[[-0.70, 0.10, 0.0], [-0.70, -0.10, 0.0]]])
    task_f, reg_f = mdp.reward_components(st_flat, ctx_f, c, a, a, cmd, dt=1.0)
    assert abs(float(task_f[0]) - 4.0) < 1e-4 and abs(float(reg_f[0])) < 1e-4

    # 4) Zero horizontal foot velocity -> r_foot_colli is strictly 0 (stalled_air removed)
    ctx_still = mdp.context(st_hurdle)
    ctx_still["fp"] = torch.tensor([[[0.70, 0.10, 0.0], [1.08, -0.10, 0.03]]])
    ctx_still["sole_min_z"] = torch.tensor([[0.0, 0.03]])
    ctx_still["fv"] = torch.zeros(1, 2, 3)
    assert float(mdp.foot_collision_penalty(st_hurdle, ctx_still, cmd)[0]) == 0.0




