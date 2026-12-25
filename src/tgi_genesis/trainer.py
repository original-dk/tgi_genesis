"""Flat and thin-plank InstantAMP training loop on Genesis with deployable perception.

Each iteration collects transitions, then updates AMP, WM, FPM and policy/critic at configured rates.
"""

from __future__ import annotations

import copy
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import common
from .amp import AMPConfig, AMPTrainer, command_to_amp_cond
from .amp_data import AMP_FRAME_DIM
from .buffer import ReplayBuffer
from .foot_pred import FootholdPredictor, FPMTrainer
from .g1 import CONTACT_BODIES, EXTRA_OBS_DIM, PROPRIO_DIM, XY_DRIFT, Z_DRIFT
from .heightmap import TerrainFeatures
from .kinematics import G1Kinematics
from .mdp import (
    MDP,
    CommandConfig,
    RewardConfig,
    normalize_xi,
    turn_frame,
    turn_progress_reward,
    unflatten_state,
)
from .optimizers import MuonAdam, cosine_lr, make_optimizer, set_lr
from .plank_monitor import PlankMonitor
from .policy import Critic, Policy
from .sim_genesis import GenesisLocoSim
from .updates import TrainingUpdates
from .world_model import ImpulseWorldModel, WorldModel


class Trainer:
    def __init__(self, config, *, sim=None):
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
            torch.backends.cudnn.allow_tf32 = config.allow_tf32
            if config.amp == "bf16" and torch.cuda.get_device_capability(self.device)[0] < 8:
                print("GPU lacks native bf16; falling back to fp32.", flush=True)
                common.AMP_DTYPE = None
            else:
                common.AMP_DTYPE = torch.bfloat16 if config.amp == "bf16" else None
        else:
            common.AMP_DTYPE = None

        torch.set_num_threads(config.num_threads)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        random.seed(config.seed)

        self.cmd_cfg = CommandConfig(**config.command)
        self.amp_trainer = AMPTrainer(AMPConfig(**config.amp_prior), self.device)
        self.sim = sim if sim is not None else self._create_sim(self.amp_trainer.dataset.rsi_bank())

        terrain_cfg = config.terrain
        hm = self.sim.heightmap(
            self.device,
            field_window=float(terrain_cfg["field_window"]),
            field_hole=float(terrain_cfg["field_hole"]),
        )
        kin = G1Kinematics(self.sim.kin_model, self.sim.joint_names, self.device)
        terrain_features = TerrainFeatures(hm, self.device)
        lo, hi = self.sim.soft_limits
        reward_cfg = RewardConfig(**config.reward)
        wm_cfg = config.world_model
        pi_cfg = config.policy
        fpm_cfg = config.fpm
        self.mdp = MDP(
            kin,
            terrain_features,
            self.sim.default_q,
            self.sim.joint_names,
            lo,
            hi,
            self.sim.action_scale,
            reward_cfg,
            use_foot_column_contact=bool(wm_cfg.get("use_foot_column_contact", False)),
        )
        self.sim.term_angle = reward_cfg.term_angle
        self.sim.term_height = reward_cfg.term_height

        self.impulse = wm_cfg.get("type") == "impulse"
        if self.impulse:
            self.world_model = ImpulseWorldModel(
                self.mdp.terrain.wm_dim, tuple(wm_cfg["hidden"]), kin.joint_mask(CONTACT_BODIES),
                column_dim=self.mdp.columns.feature_dim if self.mdp.columns is not None else 0,
            ).to(self.device)
        else:
            self.world_model = WorldModel(
                self.mdp.terrain.wm_dim, tuple(wm_cfg["hidden"]), column_dim=self.mdp.column_dim
            ).to(self.device)
        self.policy = Policy(
            obs_dim=PROPRIO_DIM,
            history_length=1,
            hidden_dims=tuple(pi_cfg["hidden"]),
            extra_dim=EXTRA_OBS_DIM,
        ).to(self.device)
        self.policy_ema = copy.deepcopy(self.policy).requires_grad_(False)
        self.critic = Critic(self.mdp.critic_dim, hidden_dims=tuple(pi_cfg["critic_hidden"])).to(self.device)
        self.fpm = FootholdPredictor(hidden_dims=tuple(fpm_cfg["hidden"])).to(self.device)
        self.fpm_trainer = FPMTrainer(self.fpm, lr=float(fpm_cfg["lr"]), huber_delta=float(fpm_cfg["huber_delta"]))

        self.opt_wm = make_optimizer(
            "muon",
            self.world_model,
            float(wm_cfg["lr"]),
            muon_lr_mult=float(wm_cfg["muon_lr_mult"]),
            muon_min_dim=int(wm_cfg["muon_min_dim"]),
        )
        self.opt_pi = make_optimizer(
            pi_cfg.get("optimizer", "adam"),
            self.policy,
            float(pi_cfg["lr"]),
            betas=(0.9, 0.95),
            muon_lr_mult=float(pi_cfg.get("muon_lr_mult", 1.0)),
            muon_min_dim=int(pi_cfg.get("muon_min_dim", 128)),
        )
        # The corridor schedule shares the WM rate with the critic. Flat AMP sets its own rate.
        self.opt_v = make_optimizer("adam", self.critic, float(pi_cfg.get("critic_lr", wm_cfg["lr"])))

        # InstantAMP det_share: noise-free envs feed the AMP discriminator; noisy envs explore
        det_share = float(config.det_share)
        idx_f = torch.arange(config.num_envs, device=self.device, dtype=torch.float32)
        if det_share > 0.0:
            self.noisy_env_mask = ((idx_f * det_share) % 1.0) >= det_share
            self.amp_envs = (~self.noisy_env_mask).nonzero(as_tuple=False).squeeze(-1)
        else:
            self.noisy_env_mask = torch.ones(config.num_envs, dtype=torch.bool, device=self.device)
            self.amp_envs = None

        turn_window = reward_cfg.turn_progress_window if reward_cfg.w_turn_progress else 0
        # Grouped rewards also drive replay, AMP filtering and timing on the flat control.
        self.mixed = self.mdp.plank_rewards is not None
        if config.terrain.get("thin_plank_only") and (not self.mixed or hm.is_flat):
            raise ValueError("Mixed training requires grouped rewards and a non-flat terrain")
        self.buffer = ReplayBuffer(
            config.buffer_steps, config.num_envs, self.device, turn_window=turn_window, terrain=self.mixed,
            foot_forces=self.impulse,
        )
        self.recovery = torch.zeros(config.num_envs, 2, device=self.device)
        self.previous_contact = torch.zeros_like(self.recovery)
        self.previous_ground = torch.zeros_like(self.recovery)
        self.terrain_metrics = {}
        self.plank_monitor = PlankMonitor()
        self.adapt_until = 0
        self.turn_history = torch.zeros(turn_window, config.num_envs, 4, device=self.device)
        self.updates = TrainingUpdates(
            config=config,
            mdp=self.mdp,
            cmd_cfg=self.cmd_cfg,
            world_model=self.world_model,
            policy=self.policy,
            policy_ema=self.policy_ema,
            critic=self.critic,
            fpm=self.fpm,
            buffer=self.buffer,
            amp_trainer=self.amp_trainer,
            amp_envs=self.amp_envs,
            opt_wm=self.opt_wm,
            opt_pi=self.opt_pi,
            opt_v=self.opt_v,
            dt=self.sim.dt,
        )

        # Perception drift per environment (resampled at episode start)
        self.xy_drift = torch.zeros(config.num_envs, 2, device=self.device)
        self.z_drift = torch.zeros(config.num_envs, device=self.device)
        self.amp_frame_hist = torch.zeros(
            config.num_envs, int(self.amp_trainer.cfg.frames), AMP_FRAME_DIM, device=self.device
        )

        self.iteration = 0
        self.sim_steps = 0
        self.collection_remainder = 0.0
        self.wall_offset = 0.0
        self.wm_ema = 0.0
        self.sim_reward_sum = torch.zeros((), device=self.device)
        self.sim_task_sum = torch.zeros((), device=self.device)
        self.sim_reg_sum = torch.zeros((), device=self.device)
        self.sim_style_sum = torch.zeros((), device=self.device)
        self.turn_score_sum = torch.zeros((), device=self.device)
        self.turn_valid_count = torch.zeros((), device=self.device)
        self.sim_ground_gt_contact_sum = torch.zeros((), device=self.device)
        self.sim_wall_only_sum = torch.zeros((), device=self.device)
        self.sim_plank_top_contact_sum = torch.zeros((), device=self.device)
        self.sim_plank_overlap_stance_sum = torch.zeros((), device=self.device)
        self.sim_contact_count = 0
        self.sim_peak_td_samples: list[torch.Tensor] = []
        self._sim_sole_grid = self.mdp.terrain._rect((-0.10, 0.10, 11), (-0.04, 0.04, 5), self.device)
        self.sim_reward_count = 0
        self.ep_return_window: list[float] = []
        self.ep_len_window: list[float] = []
        self.term_count_window = 0
        self.step_count_window = 0

    def _create_sim(self, rsi_bank: dict[str, torch.Tensor]) -> GenesisLocoSim:
        config = self.config
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return GenesisLocoSim(
            config.num_envs,
            self.device,
            config.terrain,
            config.simulation,
            config.genesis,
            command_cfg=self.cmd_cfg,
            rsi_bank=rsi_bank,
            seed=config.seed,
            episode_seconds=float(config.episode_seconds),
        )

    def fpm_active(self, iteration: int) -> bool:
        return iteration >= int(self.config.fpm["bootstrap_iters"])

    @torch.no_grad()
    def observe_sim(self, use_fpm: bool) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.sim.state()
        cmd = self.sim.command()
        reset_mask = self.sim.ep_len == 0
        self.xy_drift = torch.where(
            reset_mask.unsqueeze(-1), (2.0 * torch.rand_like(self.xy_drift) - 1.0) * XY_DRIFT, self.xy_drift
        )
        self.z_drift = torch.where(
            reset_mask, (2.0 * torch.rand_like(self.z_drift) - 1.0) * Z_DRIFT, self.z_drift
        )
        obs = self.mdp.proprio(state, self.sim.a_prev, cmd, self.sim.xi(), noise=True)
        if use_fpm:
            footholds = self.fpm(self.mdp.system_state(state, cmd))
        else:
            footholds = self.mdp.bootstrap_footholds(self.sim.N)
        ctx = self.mdp.context_pose(state)
        extra = self.mdp.perceive(state, ctx, footholds, self.xy_drift, self.z_drift, noise=True, command=cmd)
        return obs, extra

    @torch.no_grad()
    def collect(self, num_steps: int, use_fpm: bool) -> None:
        wm = self.world_model
        acfg = self.amp_trainer.cfg
        lerp = float(acfg.lerp)
        noise_scale = torch.where(self.noisy_env_mask, float(self.config.action_noise), 0.0).unsqueeze(-1)

        for _ in range(num_steps):
            obs, extra = self.observe_sim(use_fpm)
            action_isaac = self.policy(obs.unsqueeze(1), extra)
            action_mj = self.mdp.jmap.to_mj(action_isaac)
            action_mj = torch.nan_to_num(action_mj, nan=0.0, posinf=0.0, neginf=0.0)
            action_mj = (action_mj + noise_scale * torch.randn_like(action_mj)).clamp(-10.0, 10.0)
            self.updates.timer.record("collect_policy")

            transition = self.sim.step(action_mj)
            self.updates.timer.record("collect_physics")

            self.policy.update_norms(obs, extra)
            s0 = unflatten_state(transition["s"])
            s1 = unflatten_state(transition["s1"])

            ctx1 = self.mdp.context(s1)
            g1 = transition.get("g1", transition["c1"])
            c1_pos = transition["c1"] > 0.5
            g1_pos = g1 > 0.5
            self.sim_ground_gt_contact_sum.add_((g1_pos & ~c1_pos).float().sum())
            self.sim_wall_only_sum.add_((c1_pos & ~g1_pos).float().sum())
            plank_top = transition.get("plank_top")
            if plank_top is not None:
                self.sim_plank_top_contact_sum.add_((plank_top > 0.5).float().sum())
            if not self.mdp.terrain.hm.is_flat:
                sole_xy = self.mdp.terrain._points(
                    ctx1["fp"][..., :2], self.mdp.terrain._yaw2(ctx1["rot"][:, 1:3]), self._sim_sole_grid
                )
                sole_overlap = self.mdp.terrain.hm.query_nearest(sole_xy).amax(-1) > 0.025
                self.sim_plank_overlap_stance_sum.add_((g1_pos & sole_overlap).float().sum())
            self.sim_contact_count += g1.numel()
            task_r, reg_r = self.mdp.reward_components(
                s1, s0, ctx1, g1, transition["a"], transition["a_prev"], transition["cmd"], self.sim.dt
            )
            f1 = self.mdp.amp_frame(s1)
            ep_first = transition["ep_step"] == 0
            if ep_first.any():
                self.amp_frame_hist[ep_first] = f1[ep_first].unsqueeze(1)
            self.amp_frame_hist = torch.roll(self.amp_frame_hist, shifts=-1, dims=1)
            self.amp_frame_hist[:, -1] = f1

            ramp = self.amp_trainer.ramp(self.iteration)
            task_r = self.mdp.base_scale(lerp) * task_r
            reg_r = self.mdp.base_scale(lerp) * reg_r
            if self.impulse:
                td_mask = (g1 > 0.5) & (self.previous_ground <= 0.5) & (transition["ep_step"] > 0).unsqueeze(-1)
                self.sim_peak_td_samples.append(torch.where(td_mask, transition["f1_peak"], -1.0))
            if self.mixed:
                transition["recovery"] = self.recovery
                transition["c0"] = self.previous_contact
                transition["g0"] = self.previous_ground
                if self.mdp.plank_rewards.requires_forces:
                    ctx1["foot_force_peaks"] = transition["f1_peak"]
                if self.mdp.plank_rewards.requires_wall_prob:
                    ctx1["wall_prob"] = (c1_pos & ~g1_pos).float()
                if self.mdp.plank_rewards.requires_plank_top:
                    ctx1["plank_top_prob"] = (
                        (plank_top > 0.5).float() if plank_top is not None else torch.zeros_like(g1)
                    )
                pre_vz = self.mdp.kin.foot_velocities(*s0)[..., 2]
                terrain_r, terrain_gate, recovery, metrics = self.mdp.plank_rewards.compute(
                    self.mdp, s1, ctx1, g1, self.previous_ground, pre_vz,
                    transition["cmd"], self.recovery, self.sim.dt,
                )
                transition["amp_ok"] = self.mdp.plank_rewards.clean_sim_amp_ok(
                    transition["amp_ok"], transition["plank"], transition["done"], metrics["gate/cross"]
                )
                self.plank_monitor.observe_gait(transition["cmd"], transition["amp_ok"], self.noisy_env_mask, ctx1)
                done = transition["done"][:, None]
                self.recovery = recovery.masked_fill(done, 0)
                self.previous_contact = transition["c1"].masked_fill(done, 0)
                self.previous_ground = g1.masked_fill(done, 0)
                metrics["terrain_sim_r"] = terrain_r / self.sim.dt
                metrics["plank_share"] = transition["plank"].float()
                stalled = transition.get("stalled", torch.zeros_like(transition["done"]))
                metrics["plank_stalls"] = (transition["plank"] & stalled).float()
                for name, mask in (("plank", transition["plank"]), ("flat", ~transition["plank"])):
                    metrics[name + "_falls"] = (mask & transition["term"]).float()
                    metrics[name + "_episodes"] = (mask & transition["done"]).float()
                for name, values in metrics.items():
                    self.terrain_metrics[name] = self.terrain_metrics.get(name, 0) + values.sum()
            else:
                self.previous_ground = g1.masked_fill(transition["done"][:, None], 0)
            if ramp > 0.0 and lerp > 0.0:
                cmd_t = transition["cmd"]
                cond = command_to_amp_cond(
                    cmd_t, float(acfg.jog_lo), float(acfg.jog_hi), float(acfg.walk_lo), float(acfg.walk_hi)
                )
                style = self.amp_trainer.style_reward(self.amp_frame_hist, cond)
                gate = self.mdp.amp_style_gate(s1, cmd_t, float(acfg.track_lo))
                if self.mixed:
                    style_r, transfer_r = self.mdp.plank_rewards.blend_amp(
                        self.mdp, s1, cmd_t, style, gate, terrain_gate, lerp, ramp, self.sim.dt
                    )
                    self.terrain_metrics["reward/amp_transfer"] = (
                        self.terrain_metrics.get("reward/amp_transfer", 0) + (transfer_r / self.sim.dt).sum()
                    )
                else:
                    style_r = lerp * self.sim.dt * ramp * gate * style
            else:
                style_r = torch.zeros_like(task_r)
                if self.mixed:
                    self.terrain_metrics["reward/amp_transfer"] = self.terrain_metrics.get("reward/amp_transfer", 0)

            sim_r = task_r + reg_r + style_r
            if self.mixed:
                sim_r = sim_r + terrain_r
            if self.mdp.cfg.w_turn_progress:
                frame = turn_frame(ctx1["rot"], s1[3][..., 2], transition["cmd"])
                transition["turn_frame"] = frame
                self.turn_history = self.turn_history.roll(-1, dims=0)
                self.turn_history.masked_fill_(ep_first[None, :, None], 0.0)
                self.turn_history[-1] = frame
                score, valid = turn_progress_reward(self.turn_history, self.mdp.cfg)
                self.turn_score_sum.add_(score.sum())
                self.turn_valid_count.add_(valid.sum())
                sim_r = sim_r + self.sim.dt * self.mdp.cfg.w_turn_progress * score[0]
            self.buffer.add(transition)
            self.sim_reward_sum.add_(sim_r.sum())
            self.sim_task_sum.add_(task_r.sum())
            self.sim_reg_sum.add_(reg_r.sum())
            self.sim_style_sum.add_(style_r.sum())
            self.sim_reward_count += sim_r.numel()
            self.sim.ep_ret.add_(sim_r)

            if wm.input_normalizer.count < wm.input_normalizer.max_count:
                wm.input_normalizer.update(
                    wm.inputs(
                        s0,
                        self.mdp.wm_terrain(s0),
                        self.mdp.joint_target(transition["a"]),
                        self.mdp.joint_target(transition["a_prev"]),
                        normalize_xi(transition["xi"]),
                    )
                )
            if wm.output_normalizer.count < wm.output_normalizer.max_count:
                wm.output_normalizer.update(wm.targets(s0, s1, self.sim.dt))
            if not self.impulse and wm.increment_normalizer.count < wm.increment_normalizer.max_count:
                wm.increment_normalizer.update(wm.increments(s0, s1))

            self.sim_steps += self.sim.N
            self.step_count_window += self.sim.N
            self.term_count_window += int(transition["term"].sum())
            if "ep_ids" in transition:
                done_ids = transition["ep_ids"]
                self.ep_len_window.append(float(transition["ep_len"].mean()))
                self.ep_return_window.append(float(self.sim.ep_ret[done_ids].mean()))
                self.sim.ep_ret[done_ids] = 0.0
            self.updates.timer.record("collect_buffer")

    def next_collection_steps(self) -> int:
        """Accumulate fractional simulator steps, e.g. 1, 1, 1, 2 at UTD 0.8."""
        if not hasattr(self.config, "utd"):
            return int(self.config.env_steps)
        self.collection_remainder += 1.0 / self.config.utd
        steps = int(self.collection_remainder)
        self.collection_remainder -= steps
        return steps

    def set_learning_rates(self, iteration: int) -> dict[str, float]:
        """Schedule from the absolute iteration, including the initial WM-only phase."""
        pi_cfg = self.config.policy
        decay_iters = int(pi_cfg.get("lr_decay_iters", 0))
        if not decay_iters:
            return {}
        wm_lr = cosine_lr(float(self.config.world_model["lr"]), iteration, decay_iters)
        pi_lr = cosine_lr(float(pi_cfg["lr"]), iteration, decay_iters)
        amp_lr = cosine_lr(float(self.amp_trainer.cfg.lr), iteration, decay_iters)
        mult_decay = int(pi_cfg.get("mult_decay_iters", 0))
        if mult_decay > 0 and isinstance(self.opt_pi, MuonAdam):
            start = float(pi_cfg["muon_lr_mult"])
            self.opt_pi.muon_lr_mult = start + (1.0 - start) * min(1.0, iteration / mult_decay)
        set_lr(self.opt_wm, wm_lr)
        set_lr(self.opt_pi, pi_lr)
        set_lr(self.opt_v, wm_lr)
        set_lr(self.amp_trainer.opt, amp_lr)
        rates = {"wm_lr": wm_lr, "pi_lr": pi_lr, "critic_lr": wm_lr, "amp_lr": amp_lr}
        if isinstance(self.opt_pi, MuonAdam):
            rates["pi_muon_lr"] = pi_lr * self.opt_pi.muon_lr_mult
        return rates

    def run(self) -> None:
        config = self.config
        output_dir = Path(config.log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(json.dumps(vars(config), indent=2), encoding="utf-8")

        warmup = max(int(config.warmup_steps), int(config.world_model["window"]) + 1, int(self.amp_trainer.cfg.frames) + 1)
        self.collect(warmup, self.fpm_active(self.iteration))
        self.terrain_metrics.clear()
        self.plank_monitor = PlankMonitor()
        self.sim_reward_sum.zero_()
        self.sim_task_sum.zero_()
        self.sim_reg_sum.zero_()
        self.sim_style_sum.zero_()
        self.turn_score_sum.zero_()
        self.turn_valid_count.zero_()
        self.sim_ground_gt_contact_sum.zero_()
        self.sim_wall_only_sum.zero_()
        self.sim_plank_top_contact_sum.zero_()
        self.sim_plank_overlap_stance_sum.zero_()
        self.sim_contact_count = 0
        self.sim_reward_count = 0
        self.ep_return_window.clear()
        self.ep_len_window.clear()
        self.term_count_window = 0
        self.step_count_window = 0

        start_wall = time.monotonic()
        last_log_wall = start_wall
        last_log_iter = self.iteration
        last_saved_iter: int | None = None

        wm_cfg = config.world_model
        pi_cfg = config.policy
        fpm_cfg = config.fpm
        wm_batches = int(wm_cfg["batches"])
        wm_gate = float(wm_cfg["wm_gate"])
        pi_updates = int(pi_cfg["updates"])
        wm_only_iters = max(self.adapt_until, int(pi_cfg["wm_only_iters"]))

        for it in range(self.iteration, int(config.iterations)):
            self.updates.timer.start_iteration()

            # 1. Collect simulator steps
            rates = self.set_learning_rates(it)
            env_steps = self.next_collection_steps()
            self.collect(env_steps, self.fpm_active(it))

            # 2. AMP discriminator updates start together with the policy after WM-only warmup.
            amp_ramp = self.amp_trainer.ramp(it)
            train_amp = bool(self.amp_trainer.cfg.lerp) and it >= wm_only_iters
            amp_metrics = self.updates.update_amp() if train_amp else {}

            # 3. World model updates + InstantAMP wm_gate health check
            wm_losses: list[float] = []
            wm_last_err = torch.zeros((), device=self.device)
            wm_contact_acc = torch.zeros((), device=self.device)
            for _ in range(wm_batches):
                l_wm, wm_last_err, wm_contact_acc = self.updates.update_world_model()
                wm_losses.append(float(l_wm))
            wm_now = sum(wm_losses) / max(len(wm_losses), 1)
            first_wm = self.wm_ema <= 0.0
            wm_ok = first_wm or (wm_gate <= 0.0) or (wm_now < wm_gate * self.wm_ema)
            if wm_ok:
                self.wm_ema = wm_now if first_wm else 0.98 * self.wm_ema + 0.02 * wm_now
            else:
                self.wm_ema *= 1.005

            # 4. Foothold predictor (perception)
            fpm_loss = torch.zeros((), device=self.device)
            if self.buffer.size > max(10, int(wm_cfg["window"]) + 2):
                if self.fpm_trainer.labels is None or it % int(fpm_cfg["label_every"]) == 0:
                    self.fpm_trainer.refresh_labels(self.buffer, self.mdp.kin)
                fpm_loss = self.fpm_trainer.update(
                    self.buffer, self.mdp, int(fpm_cfg["batch_size"]), steps=int(fpm_cfg["steps"])
                )
            self.updates.timer.record("fpm")

            metrics: dict[str, float | int] = {
                "iteration": it + 1,
                **rates,
                "sim_steps": self.sim_steps,
                "wm_loss": wm_now,
                "wm_last_err": float(wm_last_err),
                "wm_contact_acc": float(wm_contact_acc),
                "wm_gated": float(it >= wm_only_iters and not wm_ok),
                "fpm_loss": float(fpm_loss),
                "amp_ramp": amp_ramp,
            }
            metrics.update(amp_metrics)

            # 5. Policy & Critic updates (gated by wm_only_iters and wm_ok)
            if it >= wm_only_iters and wm_ok:
                pi_loss_acc = v_loss_acc = imag_r_acc = gn_acc = surv_acc = r_style_acc = sat_acc = gn_gated_acc = 0.0
                for u in range(pi_updates):
                    pl, vl, ir, gn, sv = self.updates.update_policy(
                        self.fpm_active(it), amp_ramp=amp_ramp, first_pi=(it == wm_only_iters and u == 0 and not self.adapt_until)
                    )
                    pi_loss_acc += float(pl)
                    v_loss_acc += float(vl)
                    imag_r_acc += float(ir)
                    grad_norm = float(gn)
                    gn_acc += grad_norm
                    if self.mixed:
                        self.plank_monitor.observe_update(grad_norm, self.updates.last_gn_gated)
                    surv_acc += float(sv)
                    r_style_acc += float(self.updates.last_amp_r_style)
                    sat_acc += float(self.amp_trainer.last_imag_sat)
                    gn_gated_acc += float(self.updates.last_gn_gated)
                inv_u = 1.0 / float(pi_updates)
                metrics.update(
                    pi_loss=pi_loss_acc * inv_u,
                    v_loss=v_loss_acc * inv_u,
                    imag_reward=imag_r_acc * inv_u,
                    grad_norm=gn_acc * inv_u,
                    survival=surv_acc * inv_u,
                    amp_r_style=r_style_acc * inv_u,
                    amp_sat=sat_acc * inv_u,
                    gn_gated=gn_gated_acc * inv_u,
                    nonfinite_pi=self.updates.nonfinite_pi,
                )

            self.iteration = it + 1
            self.updates.timer.end_iteration()

            if self.iteration % int(config.log_every) == 0:
                if self.impulse:
                    metrics.update(self.updates.report_forces())
                    metrics.update(self.updates.report_ground_contact())
                    if self.sim_peak_td_samples:
                        td_all = torch.cat(self.sim_peak_td_samples).reshape(-1)
                        td_vals = td_all[td_all >= 0.0]
                        metrics["sim_peak_touchdown_p95"] = float(td_vals.quantile(0.95)) if td_vals.numel() else 0.0
                        self.sim_peak_td_samples.clear()
                    else:
                        metrics["sim_peak_touchdown_p95"] = 0.0
                    if self.device.type == "cuda" and config.profile_speed:
                        metrics["torch_peak_allocated_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
                c_denom = max(self.sim_contact_count, 1)
                metrics["sim_ground_gt_contact"] = float(self.sim_ground_gt_contact_sum) / c_denom
                metrics["sim_wall_only_rate"] = float(self.sim_wall_only_sum) / c_denom
                metrics["sim_plank_top_contact_rate"] = float(self.sim_plank_top_contact_sum) / c_denom
                metrics["sim_plank_overlap_stance_rate"] = float(self.sim_plank_overlap_stance_sum) / c_denom
                self.sim_ground_gt_contact_sum.zero_()
                self.sim_wall_only_sum.zero_()
                self.sim_plank_top_contact_sum.zero_()
                self.sim_plank_overlap_stance_sum.zero_()
                self.sim_contact_count = 0
                now = time.monotonic()
                denom = max(self.sim_reward_count, 1) * self.sim.dt
                if self.mixed:
                    metrics["adapt_remaining"] = max(0, wm_only_iters - self.iteration)
                    if self.updates.pg_event and "pi_loss" in metrics:
                        metrics["pg_event_share"] = float(self.updates.last_event_share)
                    if getattr(self.sim, "sgs", None) is not None:
                        metrics.update(self.sim.sgs.stats())
                        metrics["mean_level"] = float(self.sim.level.float().mean())
                    metrics.update(self.plank_monitor.report())
                    metrics["nonfinite_pi"] = self.updates.nonfinite_pi
                    self.plank_monitor = PlankMonitor()
                    for name in ("plank", "flat"):
                        count = self.terrain_metrics.pop(name + "_episodes")
                        falls = self.terrain_metrics.pop(name + "_falls")
                        metrics[name + "_episodes"] = int(count)
                        metrics[name + "_fall_rate"] = float(falls / count.clamp_min(1))
                        if name == "plank" and "plank_stalls" in self.terrain_metrics:
                            stalls = self.terrain_metrics.pop("plank_stalls")
                            metrics["plank_stalls"] = int(stalls)
                            metrics["plank_stall_rate"] = float(stalls / count.clamp_min(1))
                    metrics.update({k: float(v) / self.sim_reward_count for k, v in self.terrain_metrics.items()})
                    self.terrain_metrics.clear()
                metrics["sim_r"] = float(self.sim_reward_sum) / denom
                metrics["task_sim_r"] = float(self.sim_task_sum) / denom
                metrics["reg_sim_r"] = float(self.sim_reg_sum) / denom
                metrics["style_sim_r"] = float(self.sim_style_sum) / denom
                metrics["turn_progress"] = float(self.turn_score_sum / self.turn_valid_count.clamp_min(1))
                metrics["turn_valid_count"] = int(self.turn_valid_count)
                metrics["turn_sim_r"] = (
                    self.mdp.cfg.w_turn_progress * float(self.turn_score_sum) / max(self.sim_reward_count, 1)
                )
                if self.mixed:
                    metrics["reward/base"] = metrics["task_sim_r"] + metrics["reg_sim_r"] + metrics["turn_sim_r"]
                    metrics["reward/amp"] = metrics["style_sim_r"]
                metrics["episode_return"] = (
                    sum(self.ep_return_window) / len(self.ep_return_window) if self.ep_return_window else 0.0
                )
                metrics["mean_ep_len"] = (
                    sum(self.ep_len_window) / len(self.ep_len_window) if self.ep_len_window else 0.0
                )
                metrics["term_rate"] = self.term_count_window / max(self.step_count_window, 1)
                self.sim_reward_sum.zero_()
                self.sim_task_sum.zero_()
                self.sim_reg_sum.zero_()
                self.sim_style_sum.zero_()
                self.turn_score_sum.zero_()
                self.turn_valid_count.zero_()
                self.sim_reward_count = 0
                self.ep_return_window.clear()
                self.ep_len_window.clear()
                self.term_count_window = 0
                self.step_count_window = 0
                metrics["it_per_sec"] = (self.iteration - last_log_iter) / max(now - last_log_wall, 1e-9)
                metrics["hours"] = (self.wall_offset + (now - start_wall)) / 3600.0
                last_log_wall = now
                last_log_iter = self.iteration
                metrics.update(self.updates.timer.report())
                metrics.update(self.updates.report_symmetry())
                if config.profile_speed:
                    metrics.setdefault("pi_sym_ms", 0.0)
                formatted = ", ".join(
                    f'"{k}": {v:.8f}' if k.endswith("_lr") else
                    f'"{k}": {v:.6f}' if k == "pg_event_share" else
                    f'"{k}": {v:.{4 if ("loss" in k or "rate" in k or "bce" in k or "conflict" in k or "gt_contact" in k or "ground_prob" in k) else 3}f}' if isinstance(v, float) else f'"{k}": {v}'
                    for k, v in metrics.items()
                )
                print(f"{{{formatted}}}", flush=True)
                with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metrics) + "\n")

            if self.iteration % int(config.ckpt_every) == 0:
                self.save_training_checkpoint(output_dir, wall_time=self.wall_offset + (time.monotonic() - start_wall))
                last_saved_iter = self.iteration

            if config.max_hours is not None and (time.monotonic() - start_wall) >= float(config.max_hours) * 3600.0:
                break

        if self.iteration != last_saved_iter:
            self.save_training_checkpoint(output_dir, wall_time=self.wall_offset + (time.monotonic() - start_wall))

    def save(self, path: str | Path, *, wall_time: float = 0.0) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for b_ema, b_pi in zip(self.policy_ema.buffers(), self.policy.buffers()):
            b_ema.copy_(b_pi)
        state = {
            "world_model": self.world_model.state_dict(),
            "policy": self.policy.state_dict(),
            "policy_ema": self.policy_ema.state_dict(),
            "critic": self.critic.state_dict(),
            "fpm": self.fpm.state_dict(),
            "fpm_active": self.fpm_active(self.iteration),
            "amp_prior": self.amp_trainer.state_dict(),
            "opt_wm": self.opt_wm.state_dict(),
            "opt_pi": self.opt_pi.state_dict(),
            "opt_v": self.opt_v.state_dict(),
            "config": vars(self.config),
            "iteration": self.iteration,
            "collection_remainder": self.collection_remainder,
            "sim_steps": self.sim_steps,
            "wall_time": wall_time,
            "wm_ema": self.wm_ema,
            "adapt_until": self.adapt_until,
            "gn_ema": self.updates.gn_ema,
            "nonfinite_pi": self.updates.nonfinite_pi,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        sgs = getattr(self.sim, "sgs", None)
        if sgs is not None:
            state["sgs"] = {"outcomes": sgs.outcomes, "count": sgs.count}
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def save_training_checkpoint(self, output_dir: Path, *, wall_time: float = 0.0) -> None:
        ckpt_path = output_dir / "checkpoints" / f"iteration_{self.iteration:06d}.pt"
        self.save(ckpt_path, wall_time=wall_time)
        tmp_last = output_dir / "last.pt.tmp"
        shutil.copyfile(ckpt_path, tmp_last)
        tmp_last.replace(output_dir / "last.pt")
        print(f"Saved checkpoint: {ckpt_path}", flush=True)

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["iteration"] >= int(self.config.iterations):
            raise ValueError(
                f"Checkpoint is at iteration {state['iteration']}; increase config.iterations to resume."
            )
        wm_expanded = self.world_model.load_compatible_state_dict(state["world_model"])
        self.policy.load_state_dict(state["policy"])
        self.policy_ema.load_state_dict(state["policy_ema"])
        self.critic.load_state_dict(state["critic"])
        self.fpm.load_state_dict(state["fpm"])
        self.amp_trainer.load_state_dict(state["amp_prior"])
        if not wm_expanded:
            self.opt_wm.load_state_dict(state["opt_wm"])
        self.opt_pi.load_state_dict(state["opt_pi"])
        self.opt_v.load_state_dict(state["opt_v"])
        self.iteration = int(state["iteration"])
        self.collection_remainder = float(state.get("collection_remainder", 0.0))
        self.sim_steps = int(state.get("sim_steps", 0))
        self.wall_offset = float(state.get("wall_time", 0.0))
        self.wm_ema = float(state.get("wm_ema", 0.0))
        self.updates.gn_ema = float(state.get("gn_ema", 0.0))
        self.updates.nonfinite_pi = int(state.get("nonfinite_pi", 0))
        if self.mixed:
            sgs = getattr(self.sim, "sgs", None)
            if sgs is not None and "sgs" in state and state["config"]["terrain"] == self.config.terrain:
                sgs.outcomes.copy_(state["sgs"]["outcomes"])
                sgs.count.copy_(state["sgs"]["count"])
            self.adapt_until = int(state.get("adapt_until", 0))
            entering_plank = bool(self.config.terrain.get("thin_plank_only")) and not bool(
                state["config"]["terrain"].get("thin_plank_only")
            )
            adapt_iters = int(self.config.terrain.get("adapt_iters", 500))
            if not state["config"]["reward"].get("cross") or entering_plank:
                self.adapt_until = self.iteration + adapt_iters
                self.wm_ema = 0.0
                self.mdp.plank_rewards.adapt_normalizers(self.mdp, self.world_model, self.critic)
            elif wm_expanded:
                self.adapt_until = max(self.adapt_until, self.iteration + adapt_iters)
                self.wm_ema = 0.0
        print(f"Resumed iteration {self.iteration} from {path}", flush=True)
