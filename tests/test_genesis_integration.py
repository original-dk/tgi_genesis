"""Real Genesis CPU integration test: terrain physics, foot contact forces, TGI training, and evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

gs = pytest.importorskip("genesis")

from tgi_genesis.mdp import RewardConfig
from tgi_genesis.sim_genesis import GenesisLocoSim
from tgi_genesis.trainer import Trainer


def test_real_genesis_tgi_sim_and_training_step(tmp_path):
    cfg = SimpleNamespace(
        device="cpu",
        seed=0,
        num_threads=2,
        log_dir=str(tmp_path / "genesis_run"),
        resume=None,
        iterations=2,
        max_hours=None,
        ckpt_every=2,
        log_every=1,
        profile_speed=True,
        allow_tf32=False,
        amp="none",
        compile_world_model=False,
        compile_policy=False,
        num_envs=4,
        utd=0.5,
        buffer_steps=20,
        warmup_steps=10,
        action_noise=0.05,
        episode_seconds=2.0,
        simulation={
            "control_dt": 0.02,
            "decimation": 4,
            "iterations": 10,
            "ls_iterations": 10,
            "tolerance": 1e-5,
            "nconmax": 64,
        },
        genesis={
            "enable_self_collision": False,
            "enable_adjacent_collision": False,
            "enable_mujoco_compatibility": True,
            "use_hibernation": False,
        },
        terrain={
            "size": [4.0, 4.0],
            "border_width": 1.0,
            "num_rows": 2,
            "num_cols": 2,
            "hm_res": 0.1,
            "stones_share": 0.5,
            "pit_step": 0.0,
            "field_window": 0.4,
            "field_hole": 0.25,
            "sgs_spawns": 1,
            "sgs_dirs": 2,
            "sgs_window": 8,
            "sgs_neighbor": 0.25,
            "sgs_target": 0.8,
        },
        world_model={
            "use_foot_column_contact": True,
            "hidden": [64, 64],
            "window": 3,
            "batches": 1,
            "batch_size": 8,
            "contact_weight": 0.5,
            "force_weight": 0.5,
            "lr": 2e-4,
            "muon_min_dim": 1,
            "muon_lr_mult": 1.0,
        },
        policy={
            "hidden": [64, 32],
            "critic_hidden": [64, 32],
            "horizon": 4,
            "batch_size": 4,
            "lr": 2e-4,
            "muon_lr_mult": 2.0,
            "mult_decay_iters": 10,
            "ema": 0.99,
            "lr_decay_iters": 100,
            "gamma": 0.99,
            "lam": 0.95,
            "pg_event": 0.3,
            "lr_coef": 0.1,
            "imag_noise": 0.2,
            "imag_stand": 0.1,
            "sym_coef": 1.0,
            "critic_epochs": 1,
            "critic_minibatches": 2,
            "wm_only_iters": 0,
        },
        fpm={
            "hidden": [32, 32],
            "bootstrap_iters": 1,
            "label_every": 1,
            "steps": 1,
            "batch_size": 8,
            "lr": 1e-3,
            "huber_delta": 0.01,
        },
        reward=RewardConfig().__dict__,
    )

    try:
        trainer = Trainer(cfg)
        assert isinstance(trainer.sim, GenesisLocoSim)
        # Step a few times and verify finite state and contact force tensor shapes
        tr = trainer.sim.step(torch.zeros(cfg.num_envs, 29))
        assert tr["s"].shape == (cfg.num_envs, 71)
        assert tr["f1"].shape == (cfg.num_envs, 2, 3)
        assert torch.isfinite(tr["s1"]).all()
        assert torch.isfinite(tr["f1"]).all()

        trainer.run()
        assert trainer.iteration == 2
        assert (tmp_path / "genesis_run" / "last.pt").exists()
    finally:
        gs.destroy()
