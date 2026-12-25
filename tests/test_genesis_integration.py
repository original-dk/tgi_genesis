"""Real Genesis CPU integration test: terrain physics, foot contact forces, TGI training, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

gs = pytest.importorskip("genesis")

from tgi_genesis.config import load_config
from tgi_genesis.optimizers import MuonAdam, cosine_lr
from tgi_genesis.sim_genesis import GenesisLocoSim
from tgi_genesis.trainer import Trainer


@pytest.mark.parametrize("impulse,flat", [(True, False), (False, False), pytest.param(True, True, id="flat27")])
def test_real_genesis_tgi_sim_and_training_step(tmp_path, impulse, flat):
    name = "config_amp_flat_plank.json" if flat else "config_amp_plank.json"
    cfg = load_config(Path(__file__).resolve().parents[1] / name)
    if not impulse:
        cfg.world_model = load_config(Path(__file__).resolve().parents[1] / "config_amp.json").world_model
        cfg.world_model.update(use_foot_column_contact=True, wm_gate=0.0)
        cfg.reward["land"].pop("impact")
        cfg.reward["cross"].pop("motion")
        cfg.reward["cross"]["swing"]["weights"]["wall_contact"] = 0.0
        cfg.reward["land"]["placement"]["weights"]["foothold"] = 0.0
    cfg.device = "cpu"
    cfg.num_threads = 2
    cfg.log_dir = str(tmp_path / "genesis_run")
    cfg.iterations = cfg.ckpt_every = 2
    cfg.log_every = 1
    cfg.compile_policy = cfg.compile_world_model = False
    cfg.num_envs = 4
    cfg.buffer_steps, cfg.warmup_steps = 24, 16
    cfg.terrain.update(size=[4.0, 4.0], border_width=1.0, num_rows=2)
    cfg.world_model.update(hidden=[64, 64], window=3, batches=1, batch_size=8)
    cfg.policy.update(
        hidden=[64, 32],
        critic_hidden=[64, 32],
        batch_size=4,
        horizon=4,
        critic_epochs=1,
        critic_minibatches=2,
        updates=1,
        wm_only_iters=0,
    )
    if impulse:
        # Keep the actual terrain cadence and unroll, shortening only the frozen interval.
        cfg.world_model["batches"] = 4
        cfg.policy.update(hidden=[512, 256, 128], critic_hidden=[512, 256], horizon=32, wm_only_iters=1)
    cfg.fpm.update(hidden=[32, 32], batch_size=8, steps=1, bootstrap_iters=1)
    cfg.amp_prior.update(hidden=[64, 32], steps=1, batch_size=16)
    if not impulse or flat:
        cfg.amp_prior.update(delay_iters=0, ramp_iters=1)
    try:
        trainer = Trainer(cfg)
        assert isinstance(trainer.sim, GenesisLocoSim)
        assert trainer.sim.has_terrain == (not flat)
        assert trainer.mixed and trainer.mdp.terrain.hm.is_flat == flat
        if flat:
            assert trainer.sim.sgs is None and not trainer.sim.plank.any()
        else:
            assert trainer.sim.terrain_grid.phys_res == 0.02 and trainer.sim.sgs is not None
        if impulse:
            assert trainer.mdp.columns is not None and trainer.updates.collect_plank_forces
            assert trainer.updates.collect_plank_top
            assert (
                trainer.world_model.column_dim == 128
                and trainer.world_model.peak_dim == 2
                and trainer.world_model.wall_dim == 8
                and trainer.world_model.top_dim == 2
            )
        else:
            assert trainer.mdp.columns is not None and trainer.world_model.column_dim == 130
        assert (trainer.sim.state()[0][:, :2] - trainer.sim.env_origins[:, :2]).abs().max() <= 0.501
        trainer.sim.ep_len[:] = trainer.sim.max_episode_steps - 1
        # Step a few times and verify finite state and contact force tensor shapes
        tr = trainer.sim.step(torch.zeros(cfg.num_envs, 29))
        if not flat:
            assert trainer.sim.sgs.count.sum() == cfg.num_envs
        assert tr["s"].shape == (cfg.num_envs, 71)
        assert tr["g1"].shape == (cfg.num_envs, 2)
        assert tr["f1"].shape == (cfg.num_envs, 2, 3)
        assert tr["f1_peak"].shape == (cfg.num_envs, 2)
        assert torch.isfinite(tr["s1"]).all()
        assert torch.isfinite(tr["f1"]).all()
        assert torch.isfinite(tr["f1_peak"]).all()
        assert (tr["f1_peak"] >= tr["f1"].norm(dim=-1) - 1e-4).all()

        updates = trainer.updates
        if impulse:
            # A large loss relative to the historical EMA must not extend the frozen interval.
            trainer.wm_ema = 1e-12
            if not flat:
                assert trainer.amp_trainer.ramp(500) == 0
                assert trainer.amp_trainer.ramp(501) == pytest.approx(1 / 1200)
                assert trainer.amp_trainer.ramp(1700) == 1
            assert isinstance(trainer.opt_pi, MuonAdam) and len(trainer.opt_pi.matrices) == 3
            assert isinstance(trainer.opt_v, torch.optim.Adam)
            assert [m.out_features for m in trainer.critic.network if isinstance(m, torch.nn.Linear)] == [512, 256, 1]
            for it, mult in ((0, 2.0), (850, 1.5), (1700, 1.0), (25000, 1.0), (50000, 1.0)):
                trainer.set_learning_rates(it)
                pi_lr = cosine_lr(3.5e-4, it, 50000)
                wm_lr = cosine_lr(2e-4, it, 50000)
                assert trainer.opt_pi.muon.param_groups[0]["lr"] == pytest.approx(mult * pi_lr)
                assert trainer.opt_pi.adam.param_groups[0]["lr"] == pytest.approx(pi_lr)
                for opt in (trainer.opt_v, trainer.opt_wm.muon, trainer.opt_wm.adam):
                    assert opt.param_groups[0]["lr"] == pytest.approx(wm_lr)
                assert trainer.amp_trainer.opt.param_groups[0]["lr"] == pytest.approx(cosine_lr(1e-4, it, 50000))
        with (
            patch.object(updates, "update_world_model", wraps=updates.update_world_model) as wm_step,
            patch.object(updates, "update_amp", wraps=updates.update_amp) as amp_step,
            patch.object(updates, "update_policy", wraps=updates.update_policy) as pi_step,
        ):
            trainer.run()
        assert amp_step.call_count == (1 if impulse else 2)
        assert wm_step.call_count == (8 if impulse else 2)
        assert pi_step.call_count == (1 if impulse else 2)
        assert trainer.iteration == 2
        assert trainer.updates.nonfinite_pi == 0
        assert 0.0 <= trainer.updates.last_event_share <= 1.0
        data = trainer.buffer.data
        assert "g1" in data and "plank_top" in data
        assert ("f1_peak" in data) == impulse
        assert not data["amp_ok"][data["plank"]].any()
        assert (data["cmd"][..., 0][data["plank"]].abs() <= cfg.terrain["plank_vx"] + 1e-6).all()
        saved = tmp_path / "genesis_run" / "last.pt"
        assert saved.exists()
        if impulse:
            metrics = [json.loads(line) for line in saved.with_name("metrics.jsonl").read_text().splitlines()]
            assert metrics[0]["amp_ramp"] == 0 and "amp_loss" not in metrics[0] and "amp_loss" in metrics[1]
            assert metrics[0]["amp_lr"] == pytest.approx(1e-4)
            assert metrics[0]["pi_muon_lr"] == pytest.approx(7e-4) and "pi_loss" not in metrics[0]
            assert metrics[1]["pi_updates_window"] == 1
            assert trainer.opt_pi.muon.state and trainer.opt_pi.adam.state
            assert trainer.sim_steps == (cfg.warmup_steps + 2) * cfg.num_envs
            assert trainer.collection_remainder == 0.5
            trainer.collection_remainder = 0.0
            if flat:
                assert metrics[1]["amp_ramp"] == 1 and metrics[1]["style_sim_r"] > 0
                for row in metrics:
                    assert row["gate/amp"] == 1
                    for key in ("plank_share", "gate/cross", "gate/land", "gate/impact", "gate/lin_z", "terrain_sim_r",
                                "reward/cross", "reward/land", "reward/amp_transfer"):
                        assert row[key] == 0
            else:
                counts = trainer.sim.sgs.count.clone()
                trainer.sim.sgs.count.zero_()
            cfg.iterations = 3
            trainer.load(saved)
            assert [trainer.next_collection_steps() for _ in range(6)] == [1, 2, 1, 1, 1, 2]
            if not flat:
                torch.testing.assert_close(trainer.sim.sgs.count, counts)
            assert trainer.adapt_until == 0
    finally:
        gs.destroy()
