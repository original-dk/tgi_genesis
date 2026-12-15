"""Pure InstantAMP world-model, 7-mode conditional AMP, BPTT policy, and Critic update equations."""

from __future__ import annotations

import torch
from torch import nn

from .amp import AMPTrainer, command_to_amp_cond
from .g1 import NUM_JOINTS, XY_DRIFT, Z_DRIFT
from .mdp import (
    MDP,
    CommandConfig,
    bootstrap_footholds,
    eval_command,
    normalize_xi,
    sample_cmd_state,
    tick_cmd_state,
    unflatten_state,
)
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
        cmd_cfg: CommandConfig,
        world_model,
        policy,
        policy_ema,
        critic,
        fpm,
        buffer,
        amp_trainer: AMPTrainer,
        amp_envs: torch.Tensor | None,
        opt_wm,
        opt_pi,
        opt_v,
        dt: float,
    ):
        self.config = config
        self.mdp = mdp
        self.cmd_cfg = cmd_cfg
        self.wm = world_model
        self.pi = policy
        self.pi_ema = policy_ema
        self.critic = critic
        self.fpm = fpm
        self.amp_trainer = amp_trainer
        self.amp_envs = amp_envs
        self.buffer = buffer
        self.opt_wm = opt_wm
        self.opt_pi = opt_pi
        self.opt_v = opt_v
        self.dt = dt
        self.device = torch.device(config.device)
        self.timer = TrainingTimer(config.profile_speed, self.device)
        self.err_floor = torch.tensor(ERR_FLOOR, device=self.device)

        self.gn_ema = 0.0
        self.nonfinite_pi = 0
        self.last_amp_r_style = torch.zeros((), device=self.device)
        self.last_gn_gated = 0.0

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wm_cfg = self.config.world_model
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

        total_loss = l_dyn + wm_cfg["contact_weight"] * l_contact + wm_cfg["force_weight"] * l_force
        return total_loss, l_dyn, err[:, -1], acc

    def update_world_model(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wm_cfg = self.config.world_model
        windows = self.buffer.sample_windows(wm_cfg["batch_size"], wm_cfg["window"])
        self.timer.record("wm_sample")
        loss, l_dyn, e_last, acc = self.compute_wm_loss(
            windows["s"],
            windows["a"],
            windows["a_prev"],
            windows["xi"],
            windows["s1"],
            windows["c1"],
            windows["mask"],
            windows["f1"],
        )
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

    def update_amp(self) -> dict[str, float]:
        """Run ``cfg.steps`` independent WGAN-GP critic updates on fresh noise-free robot windows."""
        cfg = self.amp_trainer.cfg
        F = int(cfg.frames)
        if self.buffer.size < F + 1:
            return {}
        bs = int(cfg.batch_size)
        out: dict[str, float] = {}
        for _ in range(int(cfg.steps)):
            windows = self.buffer.sample_windows(
                bs, F, keys=("s", "s1", "cmd", "done"), recent=int(cfg.recent), env_ids=self.amp_envs
            )
            wt = (windows["mask"][:, -1] > 0.5).float()
            with torch.no_grad():
                feats = self.mdp.amp_frame(unflatten_state(windows["s"]))
            cond = command_to_amp_cond(windows["cmd"][:, -1], float(cfg.jog_lo), float(cfg.jog_hi))
            out = self.amp_trainer.update_step(feats, wt, cond)
        self.timer.record("amp")
        return out

    def imagine_step(
        self,
        state: tuple[torch.Tensor, ...],
        ctx: dict,
        obs: torch.Tensor,
        extra: torch.Tensor,
        a_prev: torch.Tensor,
        cmd_state: torch.Tensor,
        xi: torch.Tensor,
        xi_n: torch.Tensor,
        xy_d: torch.Tensor,
        z_d: torch.Tensor,
        use_fpm: bool,
    ):
        action_isaac = self.pi(obs.unsqueeze(1), extra)
        action_mj = self.mdp.jmap.to_mj(action_isaac)
        next_state, logits, _, _ = self.wm.step_full(
            state,
            ctx["tf"],
            self.mdp.joint_target(action_mj),
            self.mdp.joint_target(a_prev),
            xi_n,
            ctx["geo"],
        )
        next_ctx = self.mdp.context(next_state)
        next_cmd_state = tick_cmd_state(cmd_state, self.dt, self.cmd_cfg)
        next_cmd = eval_command(next_cmd_state, next_state[1], self.cmd_cfg)
        next_obs = self.mdp.proprio(next_state, action_mj, next_cmd, xi)
        with torch.no_grad():
            footholds = (
                self.fpm(self.mdp.system_state(next_state, next_cmd).detach())
                if use_fpm
                else bootstrap_footholds(obs.shape[0], self.device)
            )
        next_extra = self.mdp.perceive(next_state, next_ctx, footholds, xy_d, z_d, command=next_cmd)
        return next_state, next_ctx, torch.sigmoid(logits), action_mj, next_cmd_state, next_cmd, next_obs, next_extra

    def reward_and_termination(self, state, prev_state, ctx, contact, action, last_action, cmd):
        return (
            self.mdp.reward(state, prev_state, ctx, contact, action, last_action, cmd, self.dt),
            self.mdp.soft_termination(state, ctx),
        )

    def critic_features(self, state, contact, cmd, xi_n, ctx=None):
        return self.mdp.critic_features(state, self.mdp.context(state) if ctx is None else ctx, contact, cmd, xi_n)

    def update_policy(
        self, use_fpm: bool, *, amp_ramp: float = 0.0, first_pi: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pi_cfg = self.config.policy
        acfg = self.amp_trainer.cfg
        batch_size = int(pi_cfg["batch_size"])
        horizon = int(pi_cfg["horizon"])
        gamma = float(pi_cfg["gamma"])
        lam_td = float(pi_cfg["lam"])
        dev = self.device

        F = int(acfg.frames)
        start, hist = self.buffer.sample_starts(batch_size, history_length=F)
        state = unflatten_state(start["s"])
        xi, a_prev = start["xi"], start["a_prev"]
        cmd_state = start["cmd_state"]
        cmd_fresh = float(pi_cfg["cmd_fresh"])
        if cmd_fresh > 0.0:
            fresh_mask = torch.rand(batch_size, 1, device=dev) < cmd_fresh
            cmd_state = torch.where(fresh_mask, sample_cmd_state(batch_size, dev, self.cmd_cfg), cmd_state)
        cmd = eval_command(cmd_state, state[1], self.cmd_cfg)
        xi_n = normalize_xi(xi)
        xy_d = (2.0 * torch.rand(batch_size, 2, device=dev) - 1.0) * XY_DRIFT
        z_d = (2.0 * torch.rand(batch_size, device=dev) - 1.0) * Z_DRIFT
        ctx = self.mdp.context(state)

        with torch.no_grad():
            obs = self.mdp.proprio(state, a_prev, cmd, xi)
            c0 = hist["c1"][:, -2]
            fh = self.fpm(self.mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(batch_size, dev)
            extra = self.mdp.perceive(state, ctx, fh, xy_d, z_d, command=cmd)
            win0 = self.mdp.amp_frame(unflatten_state(hist["s"][:, -F:]))

        set_requires_grad(self.wm, self.critic, self.fpm, enabled=False)
        state0, ctx0, cmd0 = state, ctx, cmd
        states, ctxs, contacts, actions, prev_actions, cmds_seen, cmds_next = [], [], [], [], [], [], []
        self.timer.record("pi_setup")

        for _ in range(horizon):
            prev_actions.append(a_prev)
            cmds_seen.append(cmd)
            state, ctx, contact, a_prev, cmd_state, cmd, obs, extra = self.imagine_step(
                state, ctx, obs, extra, a_prev, cmd_state, xi, xi_n, xy_d, z_d, use_fpm
            )
            states.append(state)
            ctxs.append(ctx)
            contacts.append(contact)
            actions.append(a_prev)
            cmds_next.append(cmd)
        self.timer.record("pi_rollout")

        def flat(xs):
            return torch.stack(xs).flatten(0, 1)

        prev_states = [state0] + states[:-1]
        s_all = tuple(flat([st[i] for st in states]) for i in range(6))
        s_prev_all = tuple(flat([st[i] for st in prev_states]) for i in range(6))
        ctx_all = {k: flat([kt[k] for kt in ctxs]) for k in ctxs[0] if k != "geo"}
        cmd_all = flat(cmds_seen)
        rewards, dones = self.reward_and_termination(
            s_all, s_prev_all, ctx_all, flat(contacts), flat(actions), flat(prev_actions), cmd_all
        )
        rewards = rewards.view(horizon, batch_size)
        dones = dones.view(horizon, batch_size)

        lerp = float(acfg.lerp)
        if amp_ramp > 0.0:
            imag_frames = self.mdp.amp_frame(s_all).view(horizon, batch_size, -1).transpose(0, 1)  # (B, H, 76)
            seq = torch.cat((win0, imag_frames), dim=1)  # (B, F + H, 76)
            idx = torch.arange(1, horizon + 1, device=dev)[:, None] + torch.arange(F, device=dev)[None, :]
            wins = seq[:, idx]  # (B, H, F, 76)
            cond = (
                command_to_amp_cond(cmd_all, float(acfg.jog_lo), float(acfg.jog_hi))
                .view(horizon, batch_size, -1)
                .transpose(0, 1)
            )
            style = self.amp_trainer.style_reward(wins, cond).transpose(0, 1)  # (H, B), BPTT through D
            r_lin = self.mdp.track_lin(s_all, cmd_all).view(horizon, batch_size)
            gate = float(acfg.track_lo) + r_lin
            r_amp = lerp * self.dt * amp_ramp * gate * style
            rewards = (1.0 - lerp) * rewards + r_amp
            self.last_amp_r_style = (r_amp.detach() / self.dt).mean()
        else:
            # InstantAMP applies (1 - amp_lerp) from iteration 0 so task scale never jumps at amp_delay
            rewards = (1.0 - lerp) * rewards
            self.last_amp_r_style = torch.zeros((), device=dev)

        # Pure InstantAMP H-step discounted return + differentiable terminal Critic bootstrap
        alive = torch.cumprod(1.0 - dones, dim=0)
        alive_before = torch.cat((torch.ones(1, batch_size, device=dev), alive[:-1]), dim=0)
        final_survival = alive[-1]
        mean_imagined_reward = (alive_before * rewards).detach().sum(0) / horizon / self.dt
        disc = gamma ** torch.arange(horizon, device=dev, dtype=torch.float32).unsqueeze(-1)
        G = (disc * alive_before * rewards).sum(dim=0)
        v_end = self.critic(self.critic_features(states[-1], contacts[-1], cmds_next[-1], xi_n, ctxs[-1]))
        G = G + (gamma**horizon) * final_survival * v_end
        loss = -G.mean()

        self.timer.record("pi_return")
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), float(pi_cfg["grad_clip"]))

        gn_val = float(grad_norm.detach())
        finite = bool(torch.isfinite(grad_norm))
        if not finite:
            self.nonfinite_pi += 1
        gn_gate = float(pi_cfg["gn_gate"])
        first_gn = self.gn_ema <= 0.0
        ok = finite and (first_gn or gn_gate <= 0.0 or gn_val < gn_gate * self.gn_ema)
        self.last_gn_gated = float(finite and not ok)
        if ok:
            self.gn_ema = gn_val if first_gn else 0.98 * self.gn_ema + 0.02 * gn_val
            self.opt_pi.step()
            with torch.no_grad():
                if first_pi:
                    for p_ema, p_pi in zip(self.pi_ema.parameters(), self.pi.parameters()):
                        p_ema.copy_(p_pi)
                else:
                    ema_decay = float(pi_cfg["ema"])
                    torch._foreach_lerp_(list(self.pi_ema.parameters()), list(self.pi.parameters()), 1.0 - ema_decay)
                for b_ema, b_pi in zip(self.pi_ema.buffers(), self.pi.buffers()):
                    b_ema.copy_(b_pi)
        else:
            self.gn_ema *= 1.01
        set_requires_grad(self.wm, self.critic, self.fpm, enabled=True)
        self.timer.record("pi_backward")

        # Critic TD(lambda) fit weighted by alive_before (exact InstantAMP critic.py)
        rews_d, dones_d = rewards.detach(), dones.detach()
        with torch.no_grad():
            def stack0(x0, xs):
                return torch.cat((x0.unsqueeze(0), torch.stack(xs)), dim=0).flatten(0, 1)

            s_c = tuple(stack0(state0[i], [st[i].detach() for st in states]) for i in range(6))
            c_c = stack0(c0, [c.detach() for c in contacts])
            cmd_c = stack0(cmd0.detach(), [cm.detach() for cm in cmds_next])
            xi_c = xi_n.unsqueeze(0).expand(horizon + 1, -1, -1).flatten(0, 1)
            ctx_c = {k: stack0(ctx0[k].detach(), [kt[k].detach() for kt in ctxs]) for k in ("tf", "fp")}
            critic_x = self.critic_features(s_c, c_c, cmd_c, xi_c, ctx_c).view(horizon + 1, batch_size, -1)
            self.critic.norm.update(critic_x)
            values = self.critic(critic_x)
            target_r = values[-1]
            targets_rev = []
            for t in range(horizon - 1, -1, -1):
                target_r = rews_d[t] + gamma * (1.0 - dones_d[t]) * ((1.0 - lam_td) * values[t + 1] + lam_td * target_r)
                targets_rev.append(target_r)
            targets = torch.stack(targets_rev[::-1])

        x_flat = critic_x[:-1].reshape(-1, critic_x.shape[-1])
        y_flat = targets.reshape(-1)
        w_flat = alive_before.detach().reshape(-1)
        num_samples = x_flat.shape[0]
        num_minibatches = int(pi_cfg["critic_minibatches"])
        mb_size = max(1, num_samples // num_minibatches)
        v_loss = torch.zeros((), device=dev)
        for _ in range(int(pi_cfg["critic_epochs"])):
            perm = torch.randperm(num_samples, device=dev)
            for i in range(num_minibatches):
                idx = perm[i * mb_size : (i + 1) * mb_size]
                wb = w_flat[idx]
                v_loss = (wb * (self.critic(x_flat[idx]) - y_flat[idx]) ** 2).sum() / wb.sum().clamp(min=1.0)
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
