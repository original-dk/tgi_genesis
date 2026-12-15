"""End-to-end CPU tests for ImpulseWorldModel, MDP, FPM, ReplayBuffer, and pure flat Trainer."""

from __future__ import annotations

from pathlib import Path

import mujoco
import torch

from tgi_genesis.config import load_config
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
from tgi_genesis.mdp import (
    MDP,
    CommandConfig,
    RewardConfig,
    eval_command,
    flatten_state,
    normalize_xi,
    sample_cmd_state,
)
from tgi_genesis.terrain_gen import generate_terrain_grid
from tgi_genesis.trainer import Trainer
from tgi_genesis.world_model import ImpulseWorldModel

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeLocoSim:
    """Fast deterministic stand-in for GenesisLocoSim for unit testing the pure flat InstantAMP pipeline."""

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
            size=(4.0, 4.0), border_width=1.0, num_rows=2, num_cols=2, hm_res=0.05, seed=0, flat_only=True
        )
        self.ep_len = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.a_prev = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self.term_angle = 0.7
        self.term_height = 0.3
        self._step_idx = 0
        self._p = torch.tensor([0.0, 0.0, 0.78], device=self.device).repeat(num_envs, 1)
        self._r = torch.eye(3, device=self.device).unsqueeze(0).repeat(num_envs, 1, 1)
        self._v = torch.zeros(num_envs, 3, device=self.device)
        self._w = torch.zeros(num_envs, 3, device=self.device)
        self._q = self.default_q.unsqueeze(0).repeat(num_envs, 1)
        self._qd = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self._cmd_cfg = CommandConfig()
        self._cmd_state = sample_cmd_state(num_envs, self.device, self._cmd_cfg)
        self._cmd = eval_command(self._cmd_state, self._r, self._cmd_cfg)
        self._xi = torch.zeros(num_envs, XI_DIM, device=self.device)
        self._xi[:, 0] = 0.8

    def heightmap(self, device, field_window=0.5, field_hole=0.25):
        return self.terrain_grid.to_heightmap(device, field_window=field_window, field_hole=field_hole)

    def state(self):
        return (self._p.clone(), self._r.clone(), self._v.clone(), self._w.clone(), self._q.clone(), self._qd.clone())

    def command(self):
        return self._cmd.clone()

    def cmd_state(self):
        return self._cmd_state.clone()

    def xi(self):
        return self._xi.clone()

    def step(self, action_mj: torch.Tensor):
        s = flatten_state(self.state())
        a_prev = self.a_prev.clone()
        ep_step = self.ep_len.clone()
        self._step_idx += 1
        self._p[:, 0] += 0.01
        self._v[:, 0] = 0.5
        self._q = self.default_q + 0.05 * action_mj.clamp(-1.0, 1.0)
        s1 = flatten_state(self.state())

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
            "cmd_state": self._cmd_state.clone(),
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
    cfg = load_config(REPO_ROOT / "config_amp.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.log_dir = str(tmp_path / "run")
    cfg.num_envs = 8
    cfg.buffer_steps = 32
    cfg.warmup_steps = 16
    cfg.iterations = 3
    cfg.ckpt_every = 2
    cfg.log_every = 1
    cfg.compile_world_model = False
    cfg.compile_policy = False
    cfg.world_model["hidden"] = [64, 64]
    cfg.world_model["window"] = 3
    cfg.world_model["batches"] = 2
    cfg.world_model["batch_size"] = 16
    cfg.policy["hidden"] = [64, 32]
    cfg.policy["critic_hidden"] = [64, 64, 32]
    cfg.policy["horizon"] = 4
    cfg.policy["batch_size"] = 8
    cfg.policy["updates"] = 1
    cfg.policy["wm_only_iters"] = 1
    cfg.policy["critic_epochs"] = 2
    cfg.policy["critic_minibatches"] = 2
    cfg.fpm["hidden"] = [32, 32]
    cfg.fpm["bootstrap_iters"] = 2
    cfg.fpm["label_every"] = 1
    cfg.fpm["steps"] = 2
    cfg.fpm["batch_size"] = 16
    cfg.amp_prior["frames"] = 4
    cfg.amp_prior["hidden"] = [64, 32]
    cfg.amp_prior["batch_size"] = 16
    cfg.amp_prior["steps"] = 1
    cfg.amp_prior["delay_iters"] = 0
    cfg.amp_prior["ramp_iters"] = 1

    trainer = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    trainer.run()
    assert trainer.iteration == 3
    last_ckpt = tmp_path / "run" / "last.pt"
    assert last_ckpt.exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()
    assert trainer.fpm_trainer.num_candidates > 0

    cfg.iterations = 5
    resumed = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    resumed.load(last_ckpt)
    assert resumed.iteration == 3
    resumed.run()
    assert resumed.iteration == 5
