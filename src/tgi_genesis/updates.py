"""World-model, imagined-policy (with event-gated gradient cut), and critic update equations."""

from __future__ import annotations

import torch
from torch import nn

from .amp import command_to_amp_cond
from .g1 import NUM_JOINTS, XY_DRIFT, Z_DRIFT, mirror_joints, mirror_proprio, mirror_scan
from .mdp import MDP, bootstrap_footholds, normalize_xi, unflatten_state
from .optimizers import skip_if_nonfinite
from .timing import TrainingTimer

# Floor of the per-dimension state error scale: pos(3), rot(3), lin_vel(3), ang_vel(3), q(29), qd(29)
ERR_FLOOR = (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * NUM_JOINTS + (5e-2,) * NUM_JOINTS


def set_requires_grad(*modules: nn.Module | None, enabled: bool) -> None:
    for module in modules:
        if module is not None:
            module.requires_grad_(enabled)


class TrainingUpdates:
    def __init__(
        self,
        *,
        config,
        mdp: MDP,
        world_model,
        policy,
        policy_ema,
        critic,
        fpm,
        buffer,
        opt_wm,
        opt_pi,
        opt_v,
        dt: float,
        amp_trainer=None,
    ):
        self.config = config
        self.mdp = mdp
        self.wm = world_model
        self.pi = policy
        self.pi_ema = policy_ema
        self.critic = critic
        self.fpm = fpm
        self.amp_trainer = amp_trainer
        self.buffer = buffer
        self.opt_wm = opt_wm
        self.opt_pi = opt_pi
        self.opt_v = opt_v
        self.dt = dt
        self.device = torch.device(config.device)
        self.timer = TrainingTimer(config.profile_speed, self.device)
        self.err_floor = torch.tensor(ERR_FLOOR, device=self.device)

        self.last_force_stats = torch.zeros(4, device=self.device)
        self.last_sym_loss = torch.zeros((), device=self.device)
        self.last_event_share = torch.zeros((), device=self.device)
        self.last_amp_r_style = torch.zeros((), device=self.device)
        self.last_amp_tgate = torch.ones((), device=self.device)

        if self.device.type == "cuda":
            if config.compile_world_model:
                self.compute_wm_loss = torch.compile(self.compute_wm_loss, options={"triton.cudagraphs": False})
            if config.compile_policy:
                self.imagine_step = torch.compile(self.imagine_step, options={"triton.cudagraphs": False})
                self.reward_and_termination = torch.compile(
                    self.reward_and_termination, options={"triton.cudagraphs": False}
                )
                self.critic_features = torch.compile(self.critic_features, options={"triton.cudagraphs": False})

    def compute_wm_loss(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi: torch.Tensor,
        s1: torch.Tensor,
        c1: torch.Tensor,
        mask: torch.Tensor,
        f1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wm_cfg = self.config.world_model
        reward_cfg = self.config.reward
        state = unflatten_state(s[:, 0])
        preds, logits_list, forces_list = [], [], []
        for step_idx in range(wm_cfg["window"]):
            tf, geo = self.mdp.wm_inputs(state)
            state, logits, forces, _ = self.wm.step_full(
                state,
                tf,
                self.mdp.joint_target(a[:, step_idx]),
                self.mdp.joint_target(a_prev[:, step_idx]),
                normalize_xi(xi[:, step_idx]),
                geo,
            )
            preds.append(state)
            logits_list.append(logits)
            forces_list.append(forces)

        s_hat = tuple(torch.stack([pred[i] for pred in preds], dim=1) for i in range(6))
        logits_all = torch.stack(logits_list, dim=1)
        forces_all = torch.stack(forces_list, dim=1)

        std = torch.maximum(self.wm.output_normalizer.std(), self.err_floor)
        err = ((self.wm.state_error(s_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
        bce = nn.functional.binary_cross_entropy_with_logits(logits_all, c1, reduction="none").mean(-1)
        batch_size = s1.shape[0]
        l_dyn = (err * mask).sum() / batch_size
        l_contact = (bce * mask).sum() / batch_size
        acc = ((((logits_all > 0).float() == c1).float().mean(-1)) * mask).sum() / mask.sum().clamp(min=1.0)

        l_force = nn.functional.smooth_l1_loss(
            forces_all / self.wm.F0, f1 / self.wm.F0, reduction="none"
        ).sum(-1).mean(-1)
        l_force = (l_force * mask).sum() / batch_size

        with torch.no_grad():
            denom = mask.sum().clamp(min=1.0)
            f_err = ((forces_all - f1).norm(dim=-1).mean(-1) * mask).sum() / denom
            fz_err = ((forces_all[..., 2] - f1[..., 2]).abs().mean(-1) * mask).sum() / denom
            impact_n = float(reward_cfg["impact_n"])
            imp_sim = ((torch.relu(f1.norm(dim=-1) - impact_n) / 100.0).mean(-1) * mask).sum() / denom
            imp_wm = ((torch.relu(forces_all.norm(dim=-1) - impact_n) / 100.0).mean(-1) * mask).sum() / denom
            fstats = torch.stack((f_err, fz_err, imp_sim, imp_wm))

        total_loss = l_dyn + wm_cfg["contact_weight"] * l_contact + wm_cfg["force_weight"] * l_force
        return total_loss, l_dyn, err[:, -1], acc, fstats

    def update_world_model(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wm_cfg = self.config.world_model
        windows = self.buffer.sample_windows(wm_cfg["batch_size"], wm_cfg["window"])
        self.timer.record("wm_sample")
        loss, l_dyn, e_last, acc, fstats = self.compute_wm_loss(
            windows["s"],
            windows["a"],
            windows["a_prev"],
            windows["xi"],
            windows["s1"],
            windows["c1"],
            windows["mask"],
            windows["f1"],
        )
        self.last_force_stats = fstats.detach().clone()
        self.timer.record("wm_forward")
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        self.timer.record("wm_backward")
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt_wm.step()
        self.timer.record("wm_opt")
        last_mask = windows["mask"][:, -1]
        return (
            l_dyn.detach() / wm_cfg["window"],
            (e_last.detach() * last_mask).sum() / last_mask.sum().clamp(min=1.0),
            acc.detach().clone(),
        )

    def imagine_step(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        obs: torch.Tensor,
        extra: torch.Tensor,
        a_prev: torch.Tensor,
        cmd: torch.Tensor,
        xi: torch.Tensor,
        xi_n: torch.Tensor,
        xy_d: torch.Tensor,
        z_d: torch.Tensor,
        use_fpm: bool,
        eps: torch.Tensor,
    ):
        mu = self.pi(obs.unsqueeze(1), extra)
        action_isaac = mu + eps
        action_mj = self.mdp.jmap.to_mj(action_isaac)
        next_state, logits, forces, _ = self.wm.step_full(
            state,
            ctx["tf"],
            self.mdp.joint_target(action_mj),
            self.mdp.joint_target(a_prev),
            xi_n,
            ctx["geo"],
        )
        next_ctx = dict(self.mdp.context(next_state), ff=torch.sqrt((forces**2).sum(-1) + 1e-6))
        next_obs = self.mdp.proprio(next_state, action_mj, cmd, xi)
        with torch.no_grad():
            footholds = (
                self.fpm(self.mdp.system_state(next_state, cmd).detach())
                if use_fpm
                else bootstrap_footholds(obs.shape[0], self.device)
            )
        next_extra = self.mdp.perceive(next_state, next_ctx, footholds, xy_d, z_d, command=cmd)
        imag_noise = max(float(self.config.policy["imag_noise"]), 1e-6)
        logp = -((action_isaac.detach() - mu) ** 2).sum(-1) / (2.0 * imag_noise**2)
        return next_state, next_ctx, torch.sigmoid(logits), action_mj, next_obs, next_extra, logp

    def reward_and_termination(self, state, ctx, contact, action, last_action, cmd):
        return (
            self.mdp.reward(state, ctx, contact, action, last_action, cmd, self.dt),
            self.mdp.soft_termination(state, ctx),
        )

    def critic_features(self, state, contact, cmd, xi_n, ctx=None):
        return self.mdp.critic_features(state, self.mdp.context(state) if ctx is None else ctx, contact, cmd, xi_n)

    def update_amp(self) -> dict[str, float]:
        """Update InstantAMP WGAN-GP critic on recent F-frame windows from the replay buffer."""
        if self.amp_trainer is None:
            return {}
        cfg = self.amp_trainer.cfg
        F = int(cfg.frames)
        if self.buffer.size < F + 1:
            return {}
        bs = max(int(cfg.batch_size), 1024)
        windows = self.buffer.sample_windows(bs, F, keys=("s", "s1", "cmd", "done"), recent=int(cfg.recent))
        cmd_last = windows["cmd"][:, -1]
        moving = (cmd_last[..., :2].norm(dim=-1) + cmd_last[..., 2].abs()) > 0.05
        wt = ((windows["mask"][:, -1] > 0.5) & moving).float()
        with torch.no_grad():
            s_last = unflatten_state(windows["s1"][:, -1])
            tf_last = self.mdp.amp_routing_context(s_last)
            feats = self.mdp.amp_frame(unflatten_state(windows["s1"]))  # (bs, F, 76)
            if self.amp_trainer.has_stair_experts:
                w_flat, w_up, w_down = self.mdp.amp_expert_weights(
                    tf_last,
                    float(cfg.terrain_min),
                    float(cfg.terrain_scale),
                    float(cfg.slope_threshold),
                    float(cfg.slope_width),
                )
            else:
                tgate = self.mdp.amp_terrain_gate(tf_last, float(cfg.terrain_min), float(cfg.terrain_scale))
        flat_cond = (
            command_to_amp_cond(cmd_last, float(cfg.jog_lo), float(cfg.jog_hi))
            if self.amp_trainer.is_conditional
            else None
        )
        flat_min = float(cfg.flat_update_min)
        if self.amp_trainer.has_stair_experts:
            w_flat_upd = (w_flat >= flat_min).float() if flat_min > 0.0 else w_flat
            out = self.amp_trainer.update_multi(feats, wt * w_flat_upd, wt * w_up, wt * w_down, flat_cond=flat_cond)
        else:
            tgate_upd = (tgate >= flat_min).float() if flat_min > 0.0 else tgate
            out = self.amp_trainer.update(feats, wt * tgate_upd, cond=flat_cond)
        if self.amp_trainer.has_idle_expert:
            cmd_win = windows["cmd"]
            stand_win = ((cmd_win[..., :2].norm(dim=-1) + cmd_win[..., 2].abs()) <= 0.05).all(dim=-1)
            wt_idle = ((windows["mask"][:, -1] > 0.5) & stand_win).float()
            out.update(self.amp_trainer.update_idle(feats, wt_idle))
        self.timer.record("amp")
        return out

    def update_policy(
        self, use_fpm: bool, *, amp_ramp: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pi_cfg = self.config.policy
        batch_size = int(pi_cfg["batch_size"])
        horizon = int(pi_cfg["horizon"])
        gamma = float(pi_cfg["gamma"])
        lam_td = float(pi_cfg["lam"])
        dev = self.device

        use_amp = self.amp_trainer is not None
        hist_len = max(2, int(self.amp_trainer.cfg.frames)) if use_amp else 2
        start, hist = self.buffer.sample_starts(batch_size, history_length=hist_len)
        state = unflatten_state(start["s"])
        xi, cmd, a_prev = start["xi"], start["cmd"], start["a_prev"]
        if pi_cfg["imag_stand"] > 0:
            stand_mask = torch.rand(batch_size, 1, device=dev) < float(pi_cfg["imag_stand"])
            cmd = torch.where(stand_mask, torch.zeros_like(cmd), cmd)
        xi_n = normalize_xi(xi)
        xy_d = (2.0 * torch.rand(batch_size, 2, device=dev) - 1.0) * XY_DRIFT
        z_d = (2.0 * torch.rand(batch_size, device=dev) - 1.0) * Z_DRIFT
        ctx = self.mdp.context(state)

        with torch.no_grad():
            obs = self.mdp.proprio(state, a_prev, cmd, xi)
            c0 = hist["c1"][:, -2]
            fh = self.fpm(self.mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(batch_size, dev)
            extra = self.mdp.perceive(state, ctx, fh, xy_d, z_d, command=cmd)
            win0 = self.mdp.amp_frame(unflatten_state(hist["s"][:, -int(self.amp_trainer.cfg.frames) :])) if use_amp else None

        set_requires_grad(self.wm, self.critic, self.fpm, enabled=False)
        state0, ctx0 = state, ctx
        states, ctxs, contacts, actions, prev_actions, logps = [], [], [], [], [], []
        n_sym = max(1, min(batch_size, 4096 // max(horizon, 1)))
        sym_idx = torch.randint(0, batch_size, (n_sym,), device=dev)
        sym_obs = [obs.detach()[sym_idx]]
        sym_extra = [extra.detach()[sym_idx]]
        use_lr = float(pi_cfg["lr_coef"]) > 0.0
        imag_noise = float(pi_cfg["imag_noise"])
        self.timer.record("pi_setup")

        for t in range(horizon):
            prev_actions.append(a_prev)
            eps = (
                imag_noise * torch.randn(batch_size, NUM_JOINTS, device=dev)
                if use_lr
                else torch.zeros(batch_size, NUM_JOINTS, device=dev)
            )
            state, ctx, contact, a_prev, obs, extra, logp = self.imagine_step(
                state, ctx, obs, extra, a_prev, cmd, xi, xi_n, xy_d, z_d, use_fpm, eps
            )
            states.append(state)
            ctxs.append(ctx)
            contacts.append(contact)
            actions.append(a_prev)
            logps.append(logp)
            if t < horizon - 1:
                sym_idx = torch.randint(0, batch_size, (n_sym,), device=dev)
                sym_obs.append(obs.detach()[sym_idx])
                sym_extra.append(extra.detach()[sym_idx])
        self.timer.record("pi_rollout")

        def flat(xs):
            return torch.stack(xs).flatten(0, 1)

        s_all = tuple(flat([st[i] for st in states]) for i in range(6))
        ctx_all = {k: flat([kt[k] for kt in ctxs]) for k in ctxs[0] if k != "geo"}
        cmd_all = cmd.unsqueeze(0).expand(horizon, -1, -1).flatten(0, 1)
        rewards, dones = self.reward_and_termination(
            s_all, ctx_all, flat(contacts), flat(actions), flat(prev_actions), cmd_all
        )
        rewards = rewards.view(horizon, batch_size)
        if use_amp and amp_ramp > 0.0:
            acfg = self.amp_trainer.cfg
            F = int(acfg.frames)
            imag_frames = self.mdp.amp_frame(s_all).view(horizon, batch_size, -1).transpose(0, 1)  # (B, H, 76)
            seq = torch.cat((win0, imag_frames), dim=1)  # (B, F + H, 76)
            idx = torch.arange(1, horizon + 1, device=dev)[:, None] + torch.arange(F, device=dev)[None, :]
            wins = seq[:, idx]  # (B, H, F, 76)
            moving = ((cmd_all[..., :2].norm(dim=-1) + cmd_all[..., 2].abs()) > 0.05).float().view(horizon, batch_size)
            if acfg.gate == "track_shift":
                r_lin = self.mdp.track_lin(s_all, cmd_all).view(horizon, batch_size)
                gate = moving * (float(acfg.track_lo) + r_lin)
            elif acfg.gate == "track":
                r_lin = self.mdp.track_lin(s_all, cmd_all).view(horizon, batch_size)
                gate = moving * r_lin
            elif acfg.gate == "moving":
                gate = moving
            else:
                gate = torch.ones_like(moving)
            flat_cond = (
                command_to_amp_cond(cmd_all, float(acfg.jog_lo), float(acfg.jog_hi))
                .view(horizon, batch_size, -1)
                .transpose(0, 1)
                if self.amp_trainer.is_conditional
                else None
            )
            if self.amp_trainer.has_stair_experts:
                w_flat, w_up, w_down = self.mdp.amp_expert_weights(
                    ctx_all,
                    float(acfg.terrain_min),
                    float(acfg.terrain_scale),
                    float(acfg.slope_threshold),
                    float(acfg.slope_width),
                )
                w_flat = w_flat.view(horizon, batch_size).transpose(0, 1)
                w_up = w_up.view(horizon, batch_size).transpose(0, 1)
                w_down = w_down.view(horizon, batch_size).transpose(0, 1)
                routed_style = self.amp_trainer.style_reward_multi(
                    wins, w_flat, w_up, w_down, flat_cond=flat_cond
                ).transpose(0, 1)
                styled = amp_ramp * gate * routed_style
                tgate = w_flat
            else:
                style = self.amp_trainer.style_reward(wins, cond=flat_cond).transpose(
                    0, 1
                )  # (H, B) in (0, 1), BPTT through D!
                tgate = self.mdp.amp_terrain_gate(
                    ctx_all, float(acfg.terrain_min), float(acfg.terrain_scale)
                ).view(horizon, batch_size)
                styled = amp_ramp * gate * tgate * style
            if self.amp_trainer.has_idle_expert:
                stand = 1.0 - moving
                if acfg.gate == "track_shift":
                    gate_idle = stand * (float(acfg.track_lo) + r_lin)
                elif acfg.gate == "track":
                    gate_idle = stand * r_lin
                else:
                    gate_idle = stand
                idle_style = float(acfg.idle_weight) * self.amp_trainer.idle.style_reward(wins).transpose(0, 1)
                styled = styled + amp_ramp * gate_idle * idle_style
            if float(acfg.lerp) > 0.0:
                lerp = float(acfg.lerp)
                r_amp = lerp * self.dt * styled
                rewards = (1.0 - lerp) * rewards + r_amp
            else:
                r_amp = float(acfg.w_style) * self.dt * styled
                rewards = rewards + r_amp
            self.last_amp_r_style = (r_amp.detach() / self.dt).mean()
            self.last_amp_tgate = tgate.detach().mean()
        else:
            self.last_amp_r_style = torch.zeros((), device=dev)
            self.last_amp_tgate = torch.ones((), device=dev)
        dones = dones.view(horizon, batch_size)
        alive = torch.cumprod(1.0 - dones, dim=0)
        survival_weights = torch.cat((torch.ones(1, batch_size, device=dev), alive[:-1]), dim=0)
        final_survival = alive[-1]
        mean_imagined_reward = (survival_weights * rewards).detach().sum(0) / horizon / self.dt
        rews_d, dones_d = rewards.detach(), dones.detach()

        # Differentiable H-step return with event-gated gradient cut at unsupported touchdowns
        xi_all = xi_n.unsqueeze(0).expand(horizon, -1, -1).flatten(0, 1)
        values_g = self.critic(self.critic_features(s_all, flat(contacts), cmd_all, xi_all, ctx_all)).view(
            horizon, batch_size
        )
        lam_gate = torch.ones(horizon, batch_size, device=dev)
        pg_event = float(pi_cfg["pg_event"])
        if pg_event > 0.0:
            with torch.no_grad():
                ct = torch.stack(contacts)
                touchdown = ct * (1.0 - torch.cat((c0.unsqueeze(0), ct[:-1]), dim=0))
                unsupported = torch.stack([kt["unsup"] for kt in ctxs])[..., 0]
                event = (touchdown * unsupported).amax(-1) > pg_event
                lam_gate = torch.where(event, torch.zeros_like(lam_gate), lam_gate)
            self.last_event_share = event.float().mean()

        ret = rewards[-1] + gamma * (1.0 - dones[-1]) * values_g[-1]
        for t in range(horizon - 2, -1, -1):
            ret = rewards[t] + gamma * (1.0 - dones[t]) * ((1.0 - lam_gate[t]) * values_g[t] + lam_gate[t] * ret)

        # Critic values & TD(lambda) targets
        with torch.no_grad():
            def stack0(x0, xs):
                return torch.cat((x0.unsqueeze(0), torch.stack(xs)), dim=0).flatten(0, 1)

            s_c = tuple(stack0(state0[i], [st[i].detach() for st in states]) for i in range(6))
            c_c = stack0(c0, [c.detach() for c in contacts])
            cmd_c = cmd.unsqueeze(0).expand(horizon + 1, -1, -1).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(horizon + 1, -1, -1).flatten(0, 1)
            ctx_c = {k: stack0(ctx0[k].detach(), [kt[k].detach() for kt in ctxs]) for k in ("tf", "fp")}
            critic_x = self.critic_features(s_c, c_c, cmd_c, xi_c, ctx_c).view(horizon + 1, batch_size, -1)
            values = self.critic(critic_x)
            target_r = values[-1]
            targets_rev = []
            for t in range(horizon - 1, -1, -1):
                target_r = rews_d[t] + gamma * (1.0 - dones_d[t]) * ((1.0 - lam_td) * values[t + 1] + lam_td * target_r)
                targets_rev.append(target_r)
            targets = torch.stack(targets_rev[::-1])

        loss = -ret.mean()
        if use_lr:
            adv = targets - values[:-1]
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = loss - float(pi_cfg["lr_coef"]) * (survival_weights.detach() * torch.stack(logps) * adv).mean()

        sym_coef = float(pi_cfg["sym_coef"])
        if sym_coef > 0.0:
            obs_f, extra_f = torch.cat(sym_obs), torch.cat(sym_extra)
            draw = torch.randint(0, obs_f.shape[0], (min(4096, obs_f.shape[0]),), device=dev)
            obs_f, extra_f = obs_f[draw], extra_f[draw]
            a_orig = self.pi(obs_f.unsqueeze(1), extra_f)
            a_mir = self.pi(mirror_proprio(obs_f).unsqueeze(1), mirror_scan(extra_f))
            sym_loss = ((a_mir - mirror_joints(a_orig)) ** 2).mean()
            loss = loss + sym_coef * sym_loss
            self.last_sym_loss = sym_loss.detach()

        self.timer.record("pi_return_sym")
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        skip_if_nonfinite(self.opt_pi, grad_norm)
        self.opt_pi.step()
        with torch.no_grad():
            ema_decay = float(pi_cfg["ema"])
            torch._foreach_lerp_(list(self.pi_ema.parameters()), list(self.pi.parameters()), 1.0 - ema_decay)
            for b_ema, b_pi in zip(self.pi_ema.buffers(), self.pi.buffers()):
                b_ema.copy_(b_pi)
        set_requires_grad(self.wm, self.critic, self.fpm, enabled=True)
        self.timer.record("pi_backward")

        self.critic.norm.update(critic_x)
        x_flat = critic_x[:-1].reshape(-1, critic_x.shape[-1])
        y_flat = targets.reshape(-1)
        num_samples = x_flat.shape[0]
        num_minibatches = int(pi_cfg["critic_minibatches"])
        mb_size = max(1, num_samples // num_minibatches)
        v_loss = torch.zeros((), device=dev)
        for _ in range(int(pi_cfg["critic_epochs"])):
            perm = torch.randperm(num_samples, device=dev)
            for i in range(num_minibatches):
                idx = perm[i * mb_size : (i + 1) * mb_size]
                v_loss = ((self.critic(x_flat[idx]) - y_flat[idx]) ** 2).mean()
                self.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        self.timer.record("critic")

        return (
            loss.detach(),
            v_loss.detach(),
            mean_imagined_reward.mean(),
            grad_norm.detach(),
            final_survival.mean().detach(),
        )
