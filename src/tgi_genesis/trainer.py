"""Terrain-Grounded Imagination training loop on Genesis.

Each iteration collects simulator steps, updates the contact-impulse world model (with differentiable
terrain lookups at every step) and the foothold prediction model (FPM), then trains the policy by
backpropagating the imagined return through the world model and terrain lookups with a critic bootstrap
and event-gated gradient cut at unsupported touchdowns.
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
from .amp import AMPConfig, AMPTrainer
from .amp_data import AMP_FRAME_DIM
from .buffer import ReplayBuffer
from .foot_pred import FootholdPredictor, FPMTrainer
from .g1 import CONTACT_BODIES, EXTRA_OBS_DIM, FOOTHOLD_SCAN_DIM, PROPRIO_DIM, SOLE_HALF, XY_DRIFT, Z_DRIFT
from .heightmap import TerrainFeatures
from .kinematics import G1Kinematics
from .mdp import MDP, RewardConfig, bootstrap_footholds, normalize_xi, unflatten_state
from .optimizers import MuonAdam, cosine_lr, make_optimizer, set_lr
from .policy import Critic, Policy
from .rotations import mv3
from .sim_genesis import GenesisLocoSim
from .updates import TrainingUpdates
from .world_model import ImpulseWorldModel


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

        self.sim = sim if sim is not None else self._create_sim()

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
        self.mdp = MDP(
            kin,
            terrain_features,
            self.sim.default_q,
            self.sim.joint_names,
            lo,
            hi,
            self.sim.action_scale,
            reward_cfg,
            use_foot_column_contact=config.world_model.get("use_foot_column_contact", False),
        )
        self.sim.term_angle = reward_cfg.term_angle

        def extra_termination(state):
            out = torch.zeros(state[0].shape[0], dtype=torch.bool, device=self.device)
            if reward_cfg.term_hole > 0:
                out = out | (self.mdp.terrain.hole_margin(state[0], state[1]) < reward_cfg.term_hole)
            ctx = self.mdp.context(state, include_geo=False)
            return out | self.mdp.lava_hit(ctx["fp"], ctx["clear"])

        self.sim.extra_termination = extra_termination

        wm_cfg = config.world_model
        pi_cfg = config.policy
        fpm_cfg = config.fpm

        self.world_model = ImpulseWorldModel(
            self.mdp.terrain.wm_dim,
            tuple(wm_cfg["hidden"]),
            kin.joint_mask(CONTACT_BODIES),
            SOLE_HALF,
            column_dim=self.mdp.columns.feature_dim if self.mdp.columns is not None else 0,
        ).to(self.device)
        policy_extra_dim = EXTRA_OBS_DIM if pi_cfg.get("corridor_scan", False) else FOOTHOLD_SCAN_DIM
        self.policy = Policy(
            obs_dim=PROPRIO_DIM,
            history_length=1,
            hidden_dims=tuple(pi_cfg["hidden"]),
            extra_dim=policy_extra_dim,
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
            "muon",
            self.policy,
            float(pi_cfg["lr"]),
            betas=(0.9, 0.95),
            muon_lr_mult=float(pi_cfg["muon_lr_mult"]),
        )
        self.opt_v = make_optimizer("adam", self.critic, float(wm_cfg["lr"]))

        hurdle_replay = config.terrain.get("hurdle_replay", "off")
        kind = self.sim.terrain_grid.hurdle_kind
        self.hurdle_kind = torch.from_numpy(kind).to(self.device) if kind is not None else None
        self.buffer = ReplayBuffer(
            config.buffer_steps,
            config.num_envs,
            self.device,
            hurdle_replay=hurdle_replay if self.hurdle_kind is not None else "off",
            seed=config.seed,
        )
        amp_prior_cfg = getattr(config, "amp_prior", {"enabled": False})
        self.amp_trainer = (
            AMPTrainer(AMPConfig(**amp_prior_cfg), self.device) if amp_prior_cfg.get("enabled", False) else None
        )
        self.updates = TrainingUpdates(
            config=config,
            mdp=self.mdp,
            world_model=self.world_model,
            policy=self.policy,
            policy_ema=self.policy_ema,
            critic=self.critic,
            fpm=self.fpm,
            buffer=self.buffer,
            opt_wm=self.opt_wm,
            opt_pi=self.opt_pi,
            opt_v=self.opt_v,
            dt=self.sim.dt,
            amp_trainer=self.amp_trainer,
        )

        # Perception drift per environment (resampled at episode start)
        self.xy_drift = torch.zeros(config.num_envs, 2, device=self.device)
        self.z_drift = torch.zeros(config.num_envs, device=self.device)
        self.amp_frame_hist = (
            torch.zeros(config.num_envs, int(self.amp_trainer.cfg.frames), AMP_FRAME_DIM, device=self.device)
            if self.amp_trainer is not None
            else None
        )

        self.iteration = 0
        self.sim_steps = 0
        self.wall_offset = 0.0
        self.collection_remainder = 0.0
        self.sim_reward_sum = torch.zeros((), device=self.device)
        self.sim_task_sum = torch.zeros((), device=self.device)
        self.sim_riser_sum = torch.zeros((), device=self.device)
        self.sim_reg_sum = torch.zeros((), device=self.device)
        self.sim_style_sum = torch.zeros((), device=self.device)
        self.sim_reward_count = 0
        self.trip_count_sum = torch.zeros((), device=self.device)
        self.trip_sev_sum = torch.zeros((), device=self.device)
        self.edge_count_sum = torch.zeros((), device=self.device)
        self.trip_moving_sum = torch.zeros((), device=self.device)
        self.ep_return_window: list[float] = []
        self.ep_len_window: list[float] = []
        self.term_count_window = 0
        self.step_count_window = 0

    def _create_sim(self) -> GenesisLocoSim:
        config = self.config
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return GenesisLocoSim(
            config.num_envs,
            self.device,
            config.terrain,
            config.simulation,
            config.genesis,
            seed=config.seed,
            episode_seconds=float(config.episode_seconds),
        )

    def fpm_active(self, iteration: int) -> bool:
        return iteration >= int(self.config.fpm["bootstrap_iters"])

    def amp_ramp(self, iteration: int) -> float:
        return self.amp_trainer.ramp(iteration) if self.amp_trainer is not None else 0.0

    def hurdle_oversample_schedule(self, iteration: int) -> tuple[float, bool]:
        """Dynamic oversampling: 0 during warmup, high ratio on approach frames mid-run, decaying on root-risk frames late."""
        if self.buffer.hurdle_replay != "oversample":
            return 0.0, False
        tcfg = self.config.terrain
        warmup = int(tcfg.get("hurdle_os_warmup", 2000))
        decay_start = int(tcfg.get("hurdle_os_decay_start", 15000))
        decay_end = int(tcfg.get("hurdle_os_decay_end", 35000))
        start_ratio = float(tcfg.get("hurdle_os_start", 0.35))
        end_ratio = float(tcfg.get("hurdle_os_end", 0.10))
        if iteration < warmup:
            return 0.0, False
        if iteration < decay_start:
            return start_ratio, False
        span = max(decay_end - decay_start, 1)
        progress = min(1.0, (iteration - decay_start) / span)
        return start_ratio + (end_ratio - start_ratio) * progress, True

    @torch.no_grad()
    def observe_sim(self, use_fpm: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
            footholds = bootstrap_footholds(self.sim.N, self.device)
        ctx = self.mdp.context(state, include_geo=False)
        extra = self.mdp.perceive(state, ctx, footholds, self.xy_drift, self.z_drift, noise=True, command=cmd)
        if self.hurdle_kind is None:
            bucket = None
        elif self.buffer.hurdle_replay == "oversample":
            bucket = self.mdp.hurdle_oversample_label(state, ctx, cmd, self.hurdle_kind)
        else:
            bucket = self.mdp.hurdle_replay_bucket(state, ctx, cmd, self.hurdle_kind)
        return obs, extra, bucket

    @torch.no_grad()
    def collect(self, num_steps: int, use_fpm: bool) -> None:
        wm = self.world_model
        for _ in range(num_steps):
            obs, extra, bucket = self.observe_sim(use_fpm)
            action_isaac = self.policy(obs.unsqueeze(1), extra)
            action_mj = self.mdp.jmap.to_mj(action_isaac)
            action_mj = torch.nan_to_num(action_mj, nan=0.0, posinf=0.0, neginf=0.0)
            action_mj = (action_mj + self.config.action_noise * torch.randn_like(action_mj)).clamp(-10.0, 10.0)
            self.updates.timer.record("collect_policy")

            transition = self.sim.step(action_mj)
            self.updates.timer.record("collect_physics")

            self.policy.update_norms(obs, extra)
            if bucket is not None:
                transition["hurdle_bucket"] = bucket
            self.buffer.add(transition)
            s0 = unflatten_state(transition["s"])
            s1 = unflatten_state(transition["s1"])

            ctx1 = self.mdp.context(s1, include_geo=False)
            ctx1["ff"] = transition["f1"].norm(dim=-1)
            task_r, reg_r = self.mdp.reward_components(
                s1, ctx1, transition["c1"], transition["a"], transition["a_prev"], transition["cmd"], self.sim.dt
            )
            ramp = self.amp_ramp(self.iteration)
            if self.amp_trainer is not None and self.amp_frame_hist is not None:
                f1 = self.mdp.amp_frame(s1)
                ep_first = transition["ep_step"] == 0
                if ep_first.any():
                    self.amp_frame_hist[ep_first] = f1[ep_first].unsqueeze(1)
                self.amp_frame_hist = torch.roll(self.amp_frame_hist, shifts=-1, dims=1)
                self.amp_frame_hist[:, -1] = f1
                if ramp > 0.0:
                    acfg = self.amp_trainer.cfg
                    cmd_t = transition["cmd"]
                    moving = ((cmd_t[..., :2].norm(dim=-1) + cmd_t[..., 2].abs()) > 0.05).float()
                    if acfg.gate == "track_shift":
                        gate = moving * (float(acfg.track_lo) + self.mdp.track_lin(s1, cmd_t))
                    elif acfg.gate == "track":
                        gate = moving * self.mdp.track_lin(s1, cmd_t)
                    elif acfg.gate == "moving":
                        gate = moving
                    else:
                        gate = torch.ones_like(moving)
                    if self.amp_trainer.has_stair_experts:
                        w_flat, w_up, w_down = self.mdp.amp_expert_weights(
                            ctx1,
                            float(acfg.terrain_min),
                            float(acfg.terrain_scale),
                            float(acfg.slope_threshold),
                            float(acfg.slope_width),
                        )
                        routed_style = self.amp_trainer.style_reward_multi(self.amp_frame_hist, w_flat, w_up, w_down)
                        styled = ramp * gate * routed_style
                    else:
                        style = self.amp_trainer.style_reward(self.amp_frame_hist)
                        tgate = self.mdp.amp_terrain_gate(ctx1, float(acfg.terrain_min), float(acfg.terrain_scale))
                        styled = ramp * gate * tgate * style
                    if float(acfg.lerp) > 0.0:
                        lerp = float(acfg.lerp)
                        task_r = (1.0 - lerp) * task_r
                        reg_r = (1.0 - lerp) * reg_r
                        style_r = lerp * self.sim.dt * styled
                    else:
                        style_r = float(acfg.w_style) * self.sim.dt * styled
                else:
                    style_r = torch.zeros_like(task_r)
            else:
                style_r = torch.zeros_like(task_r)
            sim_r = task_r + reg_r + style_r
            self.sim_reward_sum.add_(sim_r.sum())
            self.sim_task_sum.add_(task_r.sum())
            if self.mdp.riser is not None:
                penalty = self.mdp.stance_riser_penalty(ctx1, transition["c1"])
                self.sim_riser_sum.add_(self.mdp.cfg.w_stance_riser * penalty.sum() * self.sim.dt)
            self.sim_reg_sum.add_(reg_r.sum())
            self.sim_style_sum.add_(style_r.sum())
            self.sim_reward_count += sim_r.numel()
            self.sim.ep_ret.add_(sim_r)

            cmd_xy = transition["cmd"][..., :2]
            cmd_spd = cmd_xy.norm(dim=-1)
            trip_valid = (cmd_spd > 0.2) & (transition["ep_step"] > 1) & (~transition["term"])
            v0_b = mv3(s0[1].transpose(-1, -2), s0[2])
            v1_b = mv3(s1[1].transpose(-1, -2), s1[2])
            a_xy = (v1_b[..., :2] - v0_b[..., :2]) / self.sim.dt
            a_ang = ((s1[3] - s0[3]) / self.sim.dt).norm(dim=-1)
            u_cmd = cmd_xy / cmd_spd.clamp(min=1e-6).unsqueeze(-1)
            a_decel = -(a_xy * u_cmd).sum(dim=-1)
            tripped = (a_decel > 10.0) | ((a_xy.norm(dim=-1) > 12.0) & (a_ang > 80.0))
            edge_hit = (transition["c1"] * ctx1["edge"]).sum(dim=-1) > 0.3
            tv_f = trip_valid.float()
            self.trip_count_sum.add_((tripped & trip_valid).float().sum())
            self.trip_sev_sum.add_((torch.relu(a_decel - 8.0) * tv_f).sum())
            self.edge_count_sum.add_((edge_hit & trip_valid).float().sum())
            self.trip_moving_sum.add_(tv_f.sum())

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
                wm.output_normalizer.update(wm.targets(s0, s1))

            self.sim_steps += self.sim.N
            self.step_count_window += self.sim.N
            self.term_count_window += int(transition["term"].sum())
            if "ep_ids" in transition:
                done_ids = transition["ep_ids"]
                self.ep_len_window.append(float(transition["ep_len"].mean()))
                self.ep_return_window.append(float(self.sim.ep_ret[done_ids].mean()))
                self.sim.ep_ret[done_ids] = 0.0
            self.updates.timer.record("collect_buffer")

    def set_learning_rates(self, iteration: int) -> float:
        wm_cfg = self.config.world_model
        pi_cfg = self.config.policy
        decay_iters = int(pi_cfg["lr_decay_iters"])
        wm_lr = cosine_lr(float(wm_cfg["lr"]), iteration, decay_iters)
        pi_lr = cosine_lr(float(pi_cfg["lr"]), iteration, decay_iters)
        mult_decay = int(pi_cfg["mult_decay_iters"])
        if mult_decay > 0 and isinstance(self.opt_pi, MuonAdam):
            progress = min(1.0, iteration / mult_decay)
            start_mult = float(pi_cfg["muon_lr_mult"])
            self.opt_pi.muon_lr_mult = start_mult + (1.0 - start_mult) * progress
        set_lr(self.opt_wm, wm_lr)
        set_lr(self.opt_pi, pi_lr)
        set_lr(self.opt_v, wm_lr)
        return pi_lr

    def run(self) -> None:
        config = self.config
        output_dir = Path(config.log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(json.dumps(vars(config), indent=2), encoding="utf-8")

        warmup = max(int(config.warmup_steps), int(config.world_model["window"]) + 1)
        self.collect(warmup, self.fpm_active(self.iteration))
        self.sim_reward_sum.zero_()
        self.sim_task_sum.zero_()
        self.sim_riser_sum.zero_()
        self.sim_reg_sum.zero_()
        self.sim_style_sum.zero_()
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

        for it in range(self.iteration, int(config.iterations)):
            self.updates.timer.start_iteration()
            current_lr = self.set_learning_rates(it)

            self.collection_remainder += 1.0 / float(config.utd)
            n_steps = int(self.collection_remainder)
            self.collection_remainder -= n_steps

            if n_steps > 0:
                self.collect(n_steps, self.fpm_active(it))

            wm_dyn_loss = torch.zeros((), device=self.device)
            wm_last_err = torch.zeros((), device=self.device)
            wm_contact_acc = torch.zeros((), device=self.device)
            for _ in range(int(wm_cfg["batches"])):
                wm_dyn_loss, wm_last_err, wm_contact_acc = self.updates.update_world_model()

            fpm_loss = torch.zeros((), device=self.device)
            if self.buffer.size > max(10, int(wm_cfg["window"]) + 2):
                if self.fpm_trainer.labels is None or it % int(fpm_cfg["label_every"]) == 0:
                    self.fpm_trainer.refresh_labels(self.buffer, self.mdp.kin)
                fpm_loss = self.fpm_trainer.update(
                    self.buffer, self.mdp, int(fpm_cfg["batch_size"]), steps=int(fpm_cfg["steps"])
                )
            self.updates.timer.record("fpm")
            amp_ramp = self.amp_ramp(it)
            amp_metrics = self.updates.update_amp() if self.amp_trainer is not None else {}

            metrics: dict[str, float | int] = {
                "iteration": it + 1,
                "sim_steps": self.sim_steps,
                "lr": current_lr,
                "wm_loss": float(wm_dyn_loss),
                "wm_last_err": float(wm_last_err),
                "wm_contact_acc": float(wm_contact_acc),
                "fpm_loss": float(fpm_loss),
            }
            if amp_metrics:
                metrics.update(amp_metrics)
                metrics["amp_ramp"] = amp_ramp

            if it >= int(pi_cfg["wm_only_iters"]):
                os_ratio, os_root_only = self.hurdle_oversample_schedule(it)
                pi_loss, v_loss, imag_r, grad_norm, survival = self.updates.update_policy(
                    self.fpm_active(it),
                    amp_ramp=amp_ramp,
                    hurdle_oversample=os_ratio,
                    hurdle_root_only=os_root_only,
                )
                metrics.update(
                    pi_loss=float(pi_loss),
                    v_loss=float(v_loss),
                    imag_reward=float(imag_r),
                    grad_norm=float(grad_norm),
                    survival=float(survival),
                    sym_loss=float(self.updates.last_sym_loss),
                    pg_event_share=float(self.updates.last_event_share),
                )
                if self.buffer.hurdle_replay == "oversample":
                    metrics["hurdle_os_ratio"] = os_ratio
                if self.amp_trainer is not None:
                    metrics["amp_r_style"] = float(self.updates.last_amp_r_style)
                    metrics["amp_tgate"] = float(self.updates.last_amp_tgate)

            f_err, fz_err, imp_sim, imp_wm = self.updates.last_force_stats.tolist()
            metrics.update(f_err_n=f_err, fz_err_n=fz_err, impact_sim=imp_sim, impact_wm=imp_wm)
            self.iteration = it + 1
            self.updates.timer.end_iteration()

            if self.iteration % int(config.log_every) == 0:
                now = time.monotonic()
                denom = max(self.sim_reward_count, 1) * self.sim.dt
                metrics["sim_r"] = float(self.sim_reward_sum) / denom
                metrics["task_sim_r"] = float(self.sim_task_sum) / denom
                if self.mdp.riser is not None:
                    metrics["stance_riser_sim_r"] = float(self.sim_riser_sum) / denom
                metrics["reg_sim_r"] = float(self.sim_reg_sum) / denom
                metrics["style_sim_r"] = float(self.sim_style_sum) / denom
                metrics["episode_return"] = (
                    sum(self.ep_return_window) / len(self.ep_return_window) if self.ep_return_window else 0.0
                )
                metrics["mean_ep_len"] = (
                    sum(self.ep_len_window) / len(self.ep_len_window) if self.ep_len_window else 0.0
                )
                metrics["term_rate"] = self.term_count_window / max(self.step_count_window, 1)
                trip_denom = max(float(self.trip_moving_sum), 1.0)
                metrics["trip_rate"] = float(self.trip_count_sum) / trip_denom
                metrics["trip_sev"] = float(self.trip_sev_sum) / trip_denom
                metrics["edge_rate"] = float(self.edge_count_sum) / trip_denom
                metrics["mean_level"] = float(self.sim.terrain_levels.float().mean())
                self.sim_reward_sum.zero_()
                self.sim_task_sum.zero_()
                self.sim_riser_sum.zero_()
                self.sim_reg_sum.zero_()
                self.sim_style_sum.zero_()
                self.sim_reward_count = 0
                self.trip_count_sum.zero_()
                self.trip_sev_sum.zero_()
                self.edge_count_sum.zero_()
                self.trip_moving_sum.zero_()
                self.ep_return_window.clear()
                self.ep_len_window.clear()
                self.term_count_window = 0
                self.step_count_window = 0
                metrics["it_per_sec"] = (self.iteration - last_log_iter) / max(now - last_log_wall, 1e-9)
                metrics["hours"] = (self.wall_offset + (now - start_wall)) / 3600.0
                last_log_wall = now
                last_log_iter = self.iteration
                metrics.update(self.sim.sgs_stats())
                metrics.update(self.buffer.take_hurdle_metrics())
                metrics.update(self.updates.timer.report())
                formatted = ", ".join(
                    f'"{k}": {v:.{4 if ("loss" in k or "rate" in k) else 3}f}' if isinstance(v, float) else f'"{k}": {v}'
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
            "opt_wm": self.opt_wm.state_dict(),
            "opt_pi": self.opt_pi.state_dict(),
            "opt_v": self.opt_v.state_dict(),
            "config": vars(self.config),
            "iteration": self.iteration,
            "sim_steps": self.sim_steps,
            "wall_time": wall_time,
            "collection_remainder": self.collection_remainder,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.amp_trainer is not None:
            state["amp_prior"] = self.amp_trainer.state_dict()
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

    @staticmethod
    def _load_policy_state(module: Policy, saved_sd: dict[str, torch.Tensor]) -> bool:
        """Load policy weights; if expanding foothold-only -> corridor_encoder, zero-init new MLP input columns."""
        cur_w = module.network[0].weight
        old_w = saved_sd["network.0.weight"]
        if old_w.shape == cur_w.shape:
            module.load_state_dict(saved_sd)
            return False
        old_in = old_w.shape[1]
        old_ex = saved_sd["extra_norm.mean"].shape[0]
        if old_w.shape[0] != cur_w.shape[0] or old_in > cur_w.shape[1] or old_ex != module.extra_norm.mean.shape[0]:
            raise ValueError(
                f"Incompatible policy input shape {tuple(old_w.shape)} -> {tuple(cur_w.shape)} "
                f"(extra_norm {old_ex} -> {module.extra_norm.mean.shape[0]})."
            )
        expanded = dict(module.state_dict())
        expanded.update(saved_sd)
        new_w = torch.zeros_like(cur_w)
        new_w[:, :old_in] = old_w.to(device=cur_w.device, dtype=cur_w.dtype)
        expanded["network.0.weight"] = new_w
        module.load_state_dict(expanded)
        return True

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["iteration"] >= int(self.config.iterations):
            raise ValueError(
                f"Checkpoint is at iteration {state['iteration']}; increase config.iterations to resume."
            )
        expanded_wm = self.world_model.load_checkpoint(state["world_model"])
        expanded_pi = self._load_policy_state(self.policy, state["policy"])
        self._load_policy_state(self.policy_ema, state.get("policy_ema") or state["policy"])
        self.critic.load_state_dict(state["critic"])
        self.fpm.load_state_dict(state["fpm"])
        for key, opt in (("opt_wm", self.opt_wm), ("opt_pi", self.opt_pi), ("opt_v", self.opt_v)):
            if key == "opt_wm" and expanded_wm:
                print("Expanded WM for foot columns (fresh opt_wm).", flush=True)
                continue
            if key == "opt_pi" and expanded_pi:
                print(
                    f"Expanded policy extra_dim -> {self.policy.extra_dim} (zero-init new weights; fresh opt_pi).",
                    flush=True,
                )
                continue
            if key in state:
                opt.load_state_dict(state[key])
        if self.amp_trainer is not None and "amp_prior" in state:
            self.amp_trainer.load_state_dict(state["amp_prior"])
        self.iteration = int(state["iteration"])
        self.sim_steps = int(state.get("sim_steps", 0))
        self.wall_offset = float(state.get("wall_time", 0.0))
        self.collection_remainder = float(state.get("collection_remainder", 0.0))
        print(f"Resumed iteration {self.iteration} from {path}", flush=True)
