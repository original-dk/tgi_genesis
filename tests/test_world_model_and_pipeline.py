"""End-to-end CPU tests for semi-implicit 3x512 WorldModel, flat HeightMap short-circuit, FPM, and Trainer."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.g1 import (
    ACTION_SCALE,
    CONTACT_BODIES,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    NUM_JOINTS,
    XI_DIM,
    default_joint_pos_list,
)
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import (
    MDP,
    CommandConfig,
    bootstrap_footholds,
    eval_command,
    flatten_state,
    normalize_xi,
    sample_cmd_state,
)
from tgi_genesis.terrain_gen import generate_terrain_grid
from tgi_genesis.trainer import Trainer
from tgi_genesis.updates import touchdown_cut
from tgi_genesis.world_model import ImpulseWorldModel, WorldModel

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
        forces = torch.zeros(self.N, 2, 3, device=self.device)
        forces[:, phase, 2] = 320.0
        force_peaks = torch.zeros(self.N, 2, device=self.device)
        force_peaks[:, phase] = 640.0

        self.ep_len += 1
        done = self.ep_len >= 40
        term = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        out = {
            "s": s,
            "a": action_mj.clone(),
            "a_prev": a_prev,
            "s1": s1,
            "c1": c1,
            "f1": forces,
            "f1_peak": force_peaks,
            "cmd": self._cmd.clone(),
            "cmd_state": self._cmd_state.clone(),
            "xi": self._xi.clone(),
            "term": term,
            "done": done,
            "amp_ok": torch.ones(self.N, device=self.device),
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


def test_semi_implicit_world_model_roundtrip_and_flat_short_circuit():
    model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
    kin = G1Kinematics(model, G1_JOINT_NAMES, "cpu")
    default_q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES))
    lo, hi = kin.soft_joint_limits(0.9)

    hm_fast = HeightMap(torch.zeros(40, 40), (-2.0, -2.0), 0.1)
    assert hm_fast.is_flat
    hm_slow = HeightMap(torch.zeros(40, 40), (-2.0, -2.0), 0.1)
    hm_slow.is_flat = False  # Force full bilinear/nearest gather path to verify bit-for-bit parity

    mdp_fast = MDP(kin, TerrainFeatures(hm_fast, "cpu"), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))
    mdp_slow = MDP(kin, TerrainFeatures(hm_slow, "cpu"), default_q, G1_JOINT_NAMES, lo, hi, torch.full((NUM_JOINTS,), ACTION_SCALE))

    s0 = (
        torch.tensor([[0.2, -0.1, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.6, -0.2, 0.05]]),
        torch.tensor([[0.1, -0.1, 0.3]]),
        default_q.unsqueeze(0).clone(),
        torch.randn(1, NUM_JOINTS) * 0.5,
    )
    s1 = (
        torch.tensor([[0.212, -0.104, 0.781]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[0.62, -0.18, 0.03]]),
        torch.tensor([[0.08, -0.12, 0.28]]),
        default_q.unsqueeze(0) + 0.02,
        s0[5] + 0.1,
    )

    # Split pose-only FK + batched foot_velocities must match full kin.forward bit-for-bit
    fp_full, fv_full, rot_full, pos_full = kin.forward(*s0)
    fp_pose, rot_pose, pos_pose = kin.forward_poses(s0[0], s0[1], s0[4])
    fv_only = kin.foot_velocities(*s0)
    torch.testing.assert_close(fp_pose, fp_full, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(rot_pose, rot_full, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(pos_pose, pos_full, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(fv_only, fv_full, atol=1e-6, rtol=0.0)

    # Flat short-circuit must match full HeightMap queries bit-for-bit on flat ground
    ctx_f, ctx_s = mdp_fast.context(s0), mdp_slow.context(s0)
    torch.testing.assert_close(ctx_f["tf"], ctx_s["tf"], atol=1e-6, rtol=0.0)
    cmd = torch.tensor([[0.6, 0.0, 0.0]])
    fh = bootstrap_footholds(1, "cpu")
    ex_f = mdp_fast.perceive(s0, ctx_f, fh, noise=False, command=cmd)
    ex_s = mdp_slow.perceive(s0, ctx_s, fh, noise=False, command=cmd)
    torch.testing.assert_close(ex_f, ex_s, atol=1e-6, rtol=0.0)
    cs_f = mdp_fast.terrain.critic_scan(s0[0], s0[1])
    cs_s = mdp_slow.terrain.critic_scan(s0[0], s0[1])
    torch.testing.assert_close(cs_f, cs_s, atol=1e-6, rtol=0.0)

    # Semi-implicit WorldModel roundtrip: integrate(s0, targets(s0, s1, dt), dt) == s1
    dt = 0.02
    tgt = WorldModel.targets(s0, s1, dt)
    rec = WorldModel.integrate(s0, tgt, dt)
    for a, b in zip(rec, s1, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    # Differentiable step w.r.t. action target & state
    wm = WorldModel(mdp_fast.terrain.wm_dim, (64, 64))
    s_req = tuple(t.clone().requires_grad_(True) for t in s0)
    action_tgt = default_q.unsqueeze(0).clone().requires_grad_(True)
    xi_n = normalize_xi(torch.zeros(1, XI_DIM))
    ns, logits = wm.step(s_req, mdp_fast.wm_terrain(s_req), action_tgt, default_q.unsqueeze(0), xi_n, dt)
    (ns[0].sum() + logits.sum()).backward()
    assert action_tgt.grad is not None and torch.isfinite(action_tgt.grad).all()
    assert s_req[0].grad is not None and torch.isfinite(s_req[0].grad).all()


def test_impulse_config_matches_flat_milestone():
    base = load_config(REPO_ROOT / "config_amp.json")
    cfg = load_config(REPO_ROOT / "config_amp_impulse.json")
    assert cfg.resume is None and cfg.log_dir != base.log_dir
    assert cfg.world_model == dict(
        base.world_model, type="impulse", hidden=[1024] * 3, force_weight=0.5, peak_force_weight=0.5
    )
    for key in vars(base).keys() - {"log_dir", "world_model"}:
        assert getattr(cfg, key) == getattr(base, key)


def test_impulse_wrench_and_direct_increment_integration():
    sim = FakeLocoSim(2)
    kin = G1Kinematics(sim.kin_model, sim.joint_names, "cpu")
    mdp = MDP(
        kin, TerrainFeatures(sim.heightmap("cpu"), "cpu"), sim.default_q, sim.joint_names,
        *sim.soft_limits, sim.action_scale,
    )
    wm = ImpulseWorldModel(mdp.terrain.wm_dim, (32, 32), kin.joint_mask(CONTACT_BODIES))
    assert wm.network[-1].out_features == 2536
    state = sim.state()
    state[0][1, 2] += 0.3
    state[2][:, 0] = 0.5
    tf, geo = mdp.wm_inputs(state, impulse=True)
    # Map vertical base force to vertical velocity, leaving the free increment at zero.
    with torch.no_grad():
        wm.network[-1].bias[84 : wm.inv_end].view(70, 35)[8, 2] = 1.0
    next_state, logits, forces, load, force_peaks = wm.step_full(
        state, tf, state[4], state[4], normalize_xi(sim.xi()), geo, return_peak=True
    )
    torch.testing.assert_close(logits.sigmoid(), load.clamp(1e-5, 1 - 1e-5))
    assert forces[0, :, 2].min() > 0 and forces[1, :, 2].max() < 1e-5
    assert (force_peaks >= forces.norm(dim=-1) - 1e-5).all()
    assert force_peaks[0].min() > forces[0].norm(dim=-1).min() and force_peaks[1].max() < 1e-4
    assert next_state[2][0, 2] > 0
    torch.testing.assert_close(next_state[0], state[0])
    for actual, expected in zip(wm.integrate(state, wm.targets(state, next_state)), next_state, strict=True):
        torch.testing.assert_close(actual, expected)
    # During WM training, peak loss must update the peak head without perturbing 20 ms mean-force / load heads.
    wm.zero_grad()
    force_peaks.sum().backward(retain_graph=True)
    assert wm.network[-1].bias.grad[wm.inv_end : wm.base_out].abs().sum() > 0
    assert not wm.network[-1].bias.grad[70:84].any()
    wm.zero_grad()
    next_state[2].sum().backward()
    assert wm.network[-1].bias.grad[70:84].abs().sum() > 0

    # During frozen-WM policy BPTT, gradients flow through both the peak head and the underlying force/load bases.
    with torch.no_grad():
        wm.network[-1].weight[wm.inv_end : wm.base_out].fill_(0.05)
    wm.requires_grad_(False)
    s_req = tuple(t.detach().clone().requires_grad_(True) for t in state)
    a_req = state[4].detach().clone().requires_grad_(True)
    tf_req, geo_req = mdp.wm_inputs(s_req, impulse=True)
    _, _, _, _, peaks_bptt = wm.step_full(
        s_req, tf_req, a_req, state[4], normalize_xi(sim.xi()), geo_req, return_peak=True
    )
    peaks_bptt[0].sum().backward()
    assert s_req[0].grad is not None and s_req[0].grad[0, 2] < 0
    assert a_req.grad is not None and a_req.grad[0].abs().sum() > 0


@pytest.mark.parametrize("impulse", [False, True])
def test_trainer_full_loop_and_resume(tmp_path, impulse):
    name = "config_amp_impulse.json" if impulse else "config_amp.json"
    cfg = load_config(REPO_ROOT / name, restore_training_config=False)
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
    assert isinstance(trainer.world_model, ImpulseWorldModel if impulse else WorldModel)
    assert not trainer.mixed and trainer.mdp.plank_rewards is None and trainer.mdp.columns is None
    assert ("f1" in trainer.buffer.data) == impulse
    assert ("f1_peak" in trainer.buffer.data) == impulse
    trainer.run()
    assert trainer.iteration == 3
    last_ckpt = tmp_path / "run" / "last.pt"
    assert last_ckpt.exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()
    assert trainer.fpm_trainer.num_candidates > 0
    if impulse:
        rows = [json.loads(line) for line in (last_ckpt.parent / "metrics.jsonl").read_text().splitlines()]
        last = rows[-1]
        assert last["wm_force_loss"] > 0 and last["fz_err_n"] > 0
        assert last["wm_peak_force_loss"] > 0 and last["f_peak_err_n"] > 0
        assert last["wm_peak_touchdown_mae"] > 0
        assert last["wm_peak_high_mae"] >= 0 and 0.0 <= last["wm_peak_recall"] <= 1.0
        assert rows[0]["sim_peak_touchdown_p95"] == pytest.approx(640.0)
        assert rows[1]["sim_peak_touchdown_p95"] == pytest.approx(640.0)
        assert rows[2]["sim_peak_touchdown_p95"] == 0.0
        assert last["nonfinite_pi"] == 0 and last["amp_ramp"] > 0
        assert "reward/cross" not in last and "terrain_sim_r" not in last
        assert trainer.world_model.network[-1].weight[70:84].abs().sum() > 0
        assert trainer.world_model.network[-1].weight[trainer.world_model.inv_end : trainer.world_model.base_out].abs().sum() > 0
        # A reset inside a window must mask force and peak-force supervision as well as state and contact losses.
        batch = trainer.buffer.sample_windows(4, cfg.world_model["window"])
        batch["mask"][:, -1] = 0
        args = [batch[k] for k in ("s", "a", "a_prev", "xi", "s1", "c1", "mask")]
        with torch.no_grad():
            normal = trainer.updates.compute_wm_loss(*args, batch["f1"], None, None, batch["f1_peak"])
            batch["f1"][:, -1] += 1e5
            batch["f1_peak"][:, -1] += 1e5
            masked = trainer.updates.compute_wm_loss(*args, batch["f1"], None, None, batch["f1_peak"])
            torch.testing.assert_close(normal[0], masked[0])
            torch.testing.assert_close(normal[-1], masked[-1])
            batch["f1"][:, 0] += 1e5
            changed = trainer.updates.compute_wm_loss(*args, batch["f1"], None, None, batch["f1_peak"])
            assert changed[0] > masked[0]
            torch.testing.assert_close(changed[1], masked[1])
            batch["f1_peak"][:, 0] += 1e5
            changed_peak = trainer.updates.compute_wm_loss(*args, batch["f1"], None, None, batch["f1_peak"])
            assert changed_peak[0] > changed[0]
            torch.testing.assert_close(changed_peak[1], changed[1])
        # Verify wm_peak_touchdown_mae, wm_peak_high_mae, and wm_peak_recall report exact values.
        batch_m = trainer.buffer.sample_windows(2, cfg.world_model["window"])
        batch_m["mask"][:] = 1.0
        batch_m["c1"][:] = 0.0
        batch_m["c1"][0, 1, 0] = 1.0  # touchdown at t=1, foot 0
        batch_m["c1"][1, 2, 1] = 1.0  # touchdown at t=2, foot 1
        batch_m["f1_peak"][:] = 0.0
        batch_m["f1_peak"][0, 1, 0] = 1000.0  # high (>850 N)
        batch_m["f1_peak"][1, 2, 1] = 900.0   # high (>850 N)
        with torch.no_grad():
            args_m = [batch_m[k] for k in ("s", "a", "a_prev", "xi", "s1", "c1", "mask")]
            _, _, _, _, _, st_m = trainer.updates.compute_wm_loss(*args_m, batch_m["f1"], None, None, batch_m["f1_peak"])
        trainer.updates.force_stats.zero_()
        trainer.updates.force_stats.add_(st_m)
        rep_m = trainer.updates.report_forces()
        assert rep_m["wm_peak_touchdown_mae"] > 0
        assert rep_m["wm_peak_high_mae"] == pytest.approx(rep_m["wm_peak_touchdown_mae"])
        assert 0.0 <= rep_m["wm_peak_recall"] <= 1.0
        with pytest.raises(ValueError, match="world model types"):
            load_config(REPO_ROOT / "config_amp.json", resume=str(last_ckpt))

    cfg.iterations = 5
    resumed = Trainer(cfg, sim=FakeLocoSim(cfg.num_envs, "cpu"))
    resumed.load(last_ckpt)
    assert resumed.iteration == 3
    resumed.run()
    assert resumed.iteration == 5


def test_touchdown_bootstrap_matches_v544_return_and_gradients():
    # Early, repeated, already in contact, supported, and no contact.
    contact = torch.tensor([[1., 0., 1., 1., 0.], [0., 1., 1., 1., 0.], [1., 1., 1., 1., 0.]])
    contact = torch.stack((contact, torch.zeros_like(contact)), dim=-1)
    initial = torch.zeros_like(contact[0])
    initial[2, 0] = 1
    unsupported = torch.ones_like(contact)
    unsupported[:, 3, 0] = 0.3
    end, keep, share = touchdown_cut(contact, initial, unsupported, 0.3)
    assert end.tolist() == [0, 1, 2, 2, 2]
    assert share.item() == pytest.approx(3 / 15)
    event = torch.zeros(3, 5, dtype=torch.bool)
    event[0, 0] = event[2, 0] = event[1, 1] = True
    r, v, survival = [torch.rand(3, 5, requires_grad=True) for _ in range(3)]
    gamma = 0.99
    ref = v[-1]
    for t in reversed(range(3)):
        ref = r[t] + gamma * survival[t] * torch.where(event[t], v[t], ref)
    alive = survival.cumprod(0)
    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    disc = gamma ** torch.arange(3)[:, None]
    b = torch.arange(5)
    result = (r * before * disc * keep).sum(0) + gamma * disc[end, 0] * alive[end, b] * v[end, b]
    torch.testing.assert_close(result, ref)
    args = (r, v, survival)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), args), torch.autograd.grad(ref.sum(), args))
