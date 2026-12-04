"""Unit tests for AMP dataset, differentiable amp_obs, R1-GP discriminator, and TGI integration."""

from __future__ import annotations

from pathlib import Path

import torch

from tgi_genesis.amp import AMPConfig, AMPTrainer
from tgi_genesis.amp_data import AMP_OBS_DIM, AMPMotionDataset
from tgi_genesis.config import load_config
from tgi_genesis.g1 import NUM_JOINTS
from tgi_genesis.mdp import amp_obs

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "amp_g1_locomotion.npz"


def _random_state(batch: int = 8, requires_grad: bool = False):
    pos = torch.randn(batch, 3).requires_grad_(requires_grad)
    rot = torch.eye(3).unsqueeze(0).repeat(batch, 1, 1).requires_grad_(requires_grad)
    vel = torch.randn(batch, 3).requires_grad_(requires_grad)
    ang = torch.randn(batch, 3).requires_grad_(requires_grad)
    q = (torch.randn(batch, NUM_JOINTS) * 0.2).requires_grad_(requires_grad)
    qd = (torch.randn(batch, NUM_JOINTS) * 0.5).requires_grad_(requires_grad)
    return (pos, rot, vel, ang, q, qd)


def test_amp_dataset_loads_and_valid():
    assert DATASET_PATH.exists(), f"Missing packed AMP dataset: {DATASET_PATH}"
    ds = AMPMotionDataset(DATASET_PATH, torch.device("cpu"))
    assert ds.obs_dim == AMP_OBS_DIM == 66
    assert ds.num_transitions > 5000
    ot, on = ds.sample(256)
    assert ot.shape == (256, 66) and on.shape == (256, 66)
    assert torch.isfinite(ot).all() and torch.isfinite(on).all()
    # Gravity vector norm should be ~1.0
    g_b = ot[:, 2 * NUM_JOINTS : 2 * NUM_JOINTS + 3]
    assert torch.allclose(g_b.norm(dim=-1), torch.ones(256), atol=1e-2)


def test_amp_obs_invariance_and_differentiability():
    s = _random_state(16, requires_grad=True)
    o = amp_obs(s)
    assert o.shape == (16, 66)
    o.sum().backward()
    # Position (x, y, z) and vertical velocity vz must NOT affect o_amp
    assert s[0].grad is None or torch.allclose(s[0].grad, torch.zeros_like(s[0]))
    assert torch.allclose(s[2].grad[:, 2], torch.zeros(16))
    # Horizontal velocity, angular velocity, q, qd must have non-zero gradients
    assert s[2].grad[:, :2].abs().sum() > 0
    assert s[3].grad.abs().sum() > 0
    assert s[4].grad.abs().sum() > 0
    assert s[5].grad.abs().sum() > 0


def test_amp_trainer_grad_flow_and_r1_update():
    dev = torch.device("cpu")
    cfg = AMPConfig(
        enabled=True,
        dataset_path=str(DATASET_PATH),
        hidden=(64, 64),
        w_style=1.5,
        batch_size=64,
        steps=2,
        grad_through_disc=True,
    )
    trainer = AMPTrainer(cfg, dev)

    # Differentiable style reward: grad flows to inputs, NOT to discriminator weights
    ot = torch.randn(32, AMP_OBS_DIM, requires_grad=True)
    on = torch.randn(32, AMP_OBS_DIM, requires_grad=True)
    r = trainer.style_reward(ot, on)
    assert r.shape == (32,)
    assert (r >= 0).all() and (r <= cfg.w_style).all()
    r.mean().backward()
    assert ot.grad is not None and ot.grad.abs().sum() > 0
    assert on.grad is not None and on.grad.abs().sum() > 0
    assert all(p.grad is None for p in trainer.disc.parameters())

    # Discriminator update with R1 GP
    fake_t = torch.randn(128, AMP_OBS_DIM)
    fake_n = torch.randn(128, AMP_OBS_DIM)
    metrics = trainer.update(fake_t, fake_n)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert metrics["amp_gp"] >= 0.0

    # Checkpoint round-trip
    sd = trainer.state_dict()
    trainer.load_state_dict(sd)

    # Detached mode
    trainer.cfg.grad_through_disc = False
    r_det = trainer.style_reward(ot.detach().requires_grad_(True), on.detach().requires_grad_(True))
    assert not r_det.requires_grad


def test_config_amp_loads_cleanly():
    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    assert cfg.amp_prior["enabled"] is True
    assert Path(cfg.amp_prior["dataset_path"]).exists()
    assert cfg.reward["w_gait"] == 0.25
    assert cfg.reward["w_dev_arms"] == 0.0
    assert cfg.reward["w_foothold"] == -3.0


def test_trainer_with_amp_end_to_end(tmp_path):
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.trainer import Trainer

    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path / "run_amp")
    cfg.num_envs = 8
    cfg.buffer_steps = 20
    cfg.warmup_steps = 8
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
    cfg.amp_prior["hidden"] = [64, 32]
    cfg.amp_prior["batch_size"] = 16
    cfg.amp_prior["steps"] = 1
    cfg.amp_prior["warmup_iters"] = 0

    sim = FakeLocoSim(cfg.num_envs, "cpu")
    trainer = Trainer(cfg, sim=sim)
    trainer.run()

    ckpt = tmp_path / "run_amp" / "last.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "amp_prior" in state
    assert "disc" in state["amp_prior"]
    metrics_lines = (tmp_path / "run_amp" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    import json

    last_m = json.loads(metrics_lines[-1])
    for key in ("amp_loss", "amp_r_style", "sim_r", "task_sim_r", "reg_sim_r", "style_sim_r"):
        assert key in last_m, f"Missing {key} in metrics"
    assert abs(last_m["sim_r"] - (last_m["task_sim_r"] + last_m["reg_sim_r"] + last_m["style_sim_r"])) < 1e-4
