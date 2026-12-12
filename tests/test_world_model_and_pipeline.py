"""End-to-end CPU tests for ImpulseWorldModel, MDP, FPM, ReplayBuffer, and Trainer (save/resume)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mujoco
import torch

from tgi_genesis.g1 import (
    ACTION_SCALE,
    CONTACT_BODIES,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    NUM_JOINTS,
    SOLE_HALF,
    XI_DIM,
    default_joint_pos_list,
)
from tgi_genesis.heightmap import TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP, RewardConfig, flatten_state, normalize_xi
from tgi_genesis.terrain_gen import generate_terrain_grid
from tgi_genesis.trainer import Trainer
from tgi_genesis.world_model import ImpulseWorldModel


class FakeLocoSim:
    """Fast deterministic stand-in for GenesisLocoSim for unit testing the full TGI pipeline."""

    def __init__(self, num_envs: int, device: str = "cpu"):
        self.N = num_envs
        self.device = torch.device(device)
        self.dt = 0.02
        self.kin_model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
        self.joint_names = list(G1_JOINT_NAMES)
        self.default_q = torch.tensor(default_joint_pos_list(self.joint_names), device=self.device)
        self.action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=self.device)
        kin = G1Kinematics(self.kin_model, self.joint_names, self.device)
        self.soft_limits = kin.soft_joint_limits(0.9)
        self.terrain_grid = generate_terrain_grid(
            size=(4.0, 4.0), border_width=1.0, num_rows=2, num_cols=4, hm_res=0.05, seed=0, flat_only=True
        )
        self.terrain_levels = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_len = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.a_prev = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self.extra_termination = None
        self.term_angle = 0.7
        self._step_idx = 0
        self._p = torch.tensor([0.0, 0.0, 0.78], device=self.device).repeat(num_envs, 1)
        self._r = torch.eye(3, device=self.device).unsqueeze(0).repeat(num_envs, 1, 1)
        self._v = torch.zeros(num_envs, 3, device=self.device)
        self._w = torch.zeros(num_envs, 3, device=self.device)
        self._q = self.default_q.unsqueeze(0).repeat(num_envs, 1)
        self._qd = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self._cmd = torch.tensor([0.5, 0.0, 0.0], device=self.device).repeat(num_envs, 1)
        self._xi = torch.zeros(num_envs, XI_DIM, device=self.device)
        self._xi[:, 0] = 0.8

    def heightmap(self, device, field_window=0.5, field_hole=0.25):
        return self.terrain_grid.to_heightmap(device, field_window=field_window, field_hole=field_hole)

    def state(self):
        return (self._p.clone(), self._r.clone(), self._v.clone(), self._w.clone(), self._q.clone(), self._qd.clone())

    def command(self):
        return self._cmd.clone()

    def xi(self):
        return self._xi.clone()

    def sgs_stats(self):
        return {"sgs_eff_configs": 1.0, "sgs_mean_success": 0.5, "sgs_visited": 1.0, "sgs_target_band": 0.5}

    def step(self, action_mj: torch.Tensor):
        s = flatten_state(self.state())
        a_prev = self.a_prev.clone()
        ep_step = self.ep_len.clone()
        self._step_idx += 1
        self._p[:, 0] += 0.01
        self._v[:, 0] = 0.5
        self._q = self.default_q + 0.05 * action_mj.clamp(-1.0, 1.0)
        s1 = flatten_state(self.state())

        # Alternating foot contacts so FPM label extractor finds valid stance/swing transitions
        phase = (self._step_idx // 3) % 2
        c1 = torch.zeros(self.N, 2, device=self.device)
        c1[:, phase] = 1.0
        f1 = torch.zeros(self.N, 2, 3, device=self.device)
        f1[:, phase, 2] = 350.0

        self.ep_len += 1
        done = self.ep_len >= 40
        term = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        out = {
            "s": s,
            "a": action_mj.clone(),
            "a_prev": a_prev,
            "s1": s1,
            "c1": c1,
            "f1": f1,
            "cmd": self._cmd.clone(),
            "xi": self._xi.clone(),
            "term": term,
            "done": done,
            "ep_step": ep_step,
        }
        self.a_prev = action_mj.clone()
        if done.any():
            done_ids = done.nonzero(as_tuple=False).squeeze(-1)
            out["ep_len"] = self.ep_len[done_ids].float()
            out["ep_ids"] = done_ids
            self.ep_len[done_ids] = 0
            self.a_prev[done_ids] = 0.0
            self._p[done_ids, 0] = 0.0
        return out


def test_impulse_world_model_gap_gate_and_gradients():
    model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
    kin = G1Kinematics(model, G1_JOINT_NAMES, "cpu")
    grid = generate_terrain_grid(
        size=(4.0, 4.0), border_width=1.0, num_rows=1, num_cols=1, hm_res=0.05, seed=0, flat_only=True
    )
    hm = grid.to_heightmap("cpu")
    tf = TerrainFeatures(hm, "cpu")
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES))
    lo, hi = kin.soft_joint_limits(0.9)
    mdp = MDP(kin, tf, default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE), RewardConfig())
    wm = ImpulseWorldModel(tf.wm_dim, (64, 64), kin.joint_mask(CONTACT_BODIES), SOLE_HALF)

    # High in the air: gap gate should zero out contact forces
    air_state = (
        torch.tensor([[0.0, 0.0, 2.5]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    terrain_f, geo = mdp.wm_inputs(air_state)
    xi_n = normalize_xi(torch.zeros(1, XI_DIM))
    _, _, forces_air, p_load_air = wm.step_full(air_state, terrain_f, default_q.unsqueeze(0), default_q.unsqueeze(0), xi_n, geo)
    assert forces_air.abs().max() < 1e-4
    assert p_load_air.max() < 1e-4

    # Near ground with requires_grad on action target
    ground_state = (
        torch.tensor([[0.0, 0.0, 0.78]], requires_grad=True),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        default_q.unsqueeze(0).clone().requires_grad_(True),
        torch.zeros(1, NUM_JOINTS),
    )
    target = default_q.unsqueeze(0).clone().requires_grad_(True)
    terrain_f, geo = mdp.wm_inputs(ground_state)
    next_s, logits, forces, _ = wm.step_full(ground_state, terrain_f, target, default_q.unsqueeze(0), xi_n, geo)
    loss = next_s[0].sum() + logits.sum() + forces.sum()
    loss.backward()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert ground_state[0].grad is not None and torch.isfinite(ground_state[0].grad).all()


def test_trainer_full_loop_and_resume(tmp_path):
    cfg = SimpleNamespace(
        device="cpu",
        seed=0,
        num_threads=2,
        log_dir=str(tmp_path / "run"),
        resume=None,
        iterations=3,
        max_hours=None,
        ckpt_every=2,
        log_every=1,
        profile_speed=True,
        allow_tf32=False,
        amp="none",
        compile_world_model=False,
        compile_policy=False,
        num_envs=8,
        utd=0.5,
        buffer_steps=32,
        warmup_steps=16,
        action_noise=0.1,
        episode_seconds=2.0,
        simulation={"control_dt": 0.02, "decimation": 4, "iterations": 10, "ls_iterations": 10, "tolerance": 1e-5, "nconmax": 64},
        genesis={},
        terrain={"field_window": 0.4, "field_hole": 0.25},
        world_model={"hidden": [64, 64], "window": 3, "batches": 2, "batch_size": 16, "contact_weight": 0.5, "force_weight": 0.5, "lr": 2e-4, "muon_min_dim": 1, "muon_lr_mult": 1.0},
        policy={"hidden": [64, 32], "critic_hidden": [64, 32], "horizon": 4, "batch_size": 8, "lr": 2e-4, "muon_lr_mult": 2.0, "mult_decay_iters": 10, "ema": 0.99, "lr_decay_iters": 100, "gamma": 0.99, "lam": 0.95, "pg_event": 0.3, "lr_coef": 0.1, "imag_noise": 0.2, "imag_stand": 0.1, "sym_coef": 1.0, "critic_epochs": 2, "critic_minibatches": 2, "wm_only_iters": 1},
        fpm={"hidden": [32, 32], "bootstrap_iters": 2, "label_every": 1, "steps": 2, "batch_size": 16, "lr": 1e-3, "huber_delta": 0.01},
        reward=RewardConfig().__dict__,
    )

    trainer = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    trainer.run()
    assert trainer.iteration == 3
    last_ckpt = tmp_path / "run" / "last.pt"
    assert last_ckpt.exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()
    assert trainer.fpm_trainer.num_candidates > 0

    # Upgrade a legacy checkpoint. The WM optimizer must restart after expansion.
    cfg.iterations = 5
    cfg.reward["w_stance_riser"] = -1.5
    cfg.world_model["use_foot_column_contact"] = True
    resumed = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    resumed.load(last_ckpt)
    assert resumed.iteration == 3
    resumed.run()
    assert resumed.iteration == 5
    rows = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert "stance_riser_sim_r" not in json.loads(rows[0])
    assert json.loads(rows[-1])["stance_riser_sim_r"] <= 0.0
    cfg.iterations = 6
    same = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    same.load(last_ckpt)
    same.run()
    assert same.iteration == 6
