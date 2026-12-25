"""Pure InstantAMP world-model, 9-mode conditional AMP, BPTT policy, and Critic update equations."""

from __future__ import annotations

import math

import torch
from torch import nn

from .amp import AMPTrainer, command_to_amp_cond
from .g1 import NUM_JOINTS, XY_DRIFT, Z_DRIFT, mirror_joints, mirror_proprio, mirror_scan
from .mdp import (
    MDP,
    CommandConfig,
    eval_command,
    normalize_xi,
    sample_cmd_state,
    tick_cmd_state_pre,
    turn_frame,
    turn_progress_reward,
    unflatten_state,
)
from .rotations import yaw_mat
from .timing import TrainingTimer

# Floor of the per-dimension state error scale: pos(3), rot(3), lin_vel(3), ang_vel(3), q(29), qd(29)
ERR_FLOOR = (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * NUM_JOINTS + (5e-2,) * NUM_JOINTS


SYM_METRICS = ("sym_loss", "sym_loss_turn", "sym_loss_walk", "sym_loss_jog", "sym_loss_idle")


@torch.no_grad()
def touchdown_cut(contact, initial, unsupported, threshold):
    """Match .4: detect a new contact on a poorly supported sole, independently per foot."""
    previous = torch.cat((initial.unsqueeze(0), contact[:-1]), dim=0)
    event = (contact * (1.0 - previous) * unsupported).amax(-1) > threshold
    horizon = contact.shape[0]
    steps = torch.arange(horizon, device=contact.device)[:, None]
    end = torch.where(event, steps, horizon - 1).amin(0)
    return end, steps <= end, event.float().mean()


def policy_symmetry_loss(
    policy: nn.Module,
    obs: torch.Tensor,
    extra: torch.Tensor,
    jog_lo: float,
    jog_hi: float,
    walk_lo: float = 0.45,
    walk_hi: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Train both mirror branches in Isaac order, with no gradients into the imagined trajectory."""
    obs, extra = obs.detach(), extra.detach()
    obs_pair = torch.cat((obs, mirror_proprio(obs)))
    extra_pair = torch.cat((extra, mirror_scan(extra)))
    original, mirrored = policy(obs_pair.unsqueeze(1), extra_pair).float().chunk(2)
    error = (mirrored - mirror_joints(original)).square().mean(-1)

    # Keep sums and effective sample counts, including fractional slow/walk/jog and diagonal commands.
    cond = command_to_amp_cond(obs[:, 9:12], jog_lo, jog_hi, walk_lo, walk_hi)
    weights = torch.stack(
        (
            torch.ones_like(error),
            cond[:, 1] + cond[:, 2],
            cond[:, 3] + cond[:, 5] + cond[:, 8],
            cond[:, 4] + cond[:, 6],
            cond[:, 0],
        ),
        dim=0,
    )
    stats = torch.stack(((weights * error.detach()).sum(-1), weights.sum(-1)))
    return error.mean(), stats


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
        self.plank_vx = float(config.terrain.get("plank_vx", 1.0))
        self.wm = world_model
        self.impulse = config.world_model.get("type") == "impulse"
        self.is_flat = bool(mdp.terrain.hm.is_flat)
        self.collect_plank_forces = mdp.plank_rewards is not None and mdp.plank_rewards.requires_forces
        if self.collect_plank_forces and not self.impulse:
            raise ValueError("Enabled land.impact requires world_model.type='impulse'")
        self.collect_wall_prob = mdp.plank_rewards is not None and mdp.plank_rewards.requires_wall_prob
        if self.collect_wall_prob and not self.impulse:
            raise ValueError("Enabled cross.swing.wall_contact requires world_model.type='impulse'")
        self.collect_plank_top = mdp.plank_rewards is not None and mdp.plank_rewards.requires_plank_top
        if self.collect_plank_top and not self.impulse:
            raise ValueError("Enabled land.placement.foothold requires world_model.type='impulse'")
        if self.impulse:
            self.force_stats = torch.zeros(11, device=config.device)
            self.ground_stats = torch.zeros(21, device=config.device)
            self.impact_threshold_n = (
                float(mdp.plank_rewards.impact_n) if mdp.plank_rewards is not None else 850.0
            )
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
        self.imag_unroll = math.gcd(int(config.policy["horizon"]), 4)
        self.pg_event = float(config.policy.get("pg_event", 0.0))
        self.sym_coef = float(config.policy.get("sym_coef", 0.0))
        self.sym_stats = torch.zeros(2, len(SYM_METRICS), device=self.device)
        self.sym_loss_fn = policy_symmetry_loss
        if self.sym_coef:
            # Sampling should not perturb the noise or command RNG used by the baseline.
            self.sym_rng = torch.Generator(device=self.device).manual_seed(config.seed + 1)

        self.gn_ema = 0.0
        self.nonfinite_pi = 0
        self.last_amp_r_style = torch.zeros((), device=self.device)
        self.last_gn_gated = 0.0

        self.amp_frame_fn = self.mdp.amp_frame
        self.foot_vel_fn = self.mdp.kin.foot_velocities
        self.critic_fn = self.critic

        if self.device.type == "cuda":
            opts = {"triton.cudagraphs": False}
            if config.compile_world_model:
                self.compute_wm_loss = torch.compile(self.compute_wm_loss, options=opts)
            if config.compile_policy:
                if self.sym_coef:
                    self.sym_loss_fn = torch.compile(self.sym_loss_fn, options=opts)
                self.imagine_chunk = torch.compile(self.imagine_chunk, options=opts)
                self.reward_and_termination = torch.compile(self.reward_and_termination, options=opts)
                self.critic_features = torch.compile(self.critic_features, options=opts)
                self.amp_frame_fn = torch.compile(self.mdp.amp_frame, options=opts)
                self.foot_vel_fn = torch.compile(self.mdp.kin.foot_velocities, options=opts)
                self.critic_fn = torch.compile(self.critic, options=opts)
                self._critic_mb_loss = torch.compile(self._critic_mb_loss, options=opts)

    def report_symmetry(self) -> dict[str, float]:
        """Return unscaled, sample-weighted losses over all updates since the previous log."""
        sums, counts = self.sym_stats
        means = (sums / counts.clamp_min(1e-12)).tolist()
        self.sym_stats.zero_()
        return dict(zip(SYM_METRICS, means, strict=True))

    def report_forces(self) -> dict[str, float]:
        (
            force_sum,
            f_err_sum,
            fz_err_sum,
            peak_sum,
            peak_err_sum,
            mask_sum,
            td_err_sum,
            td_cnt,
            high_err_sum,
            high_cnt,
            high_tp,
        ) = self.force_stats.tolist()
        self.force_stats.zero_()
        denom = max(mask_sum, 1.0)
        return {
            "wm_force_loss": force_sum / denom,
            "f_err_n": f_err_sum / denom,
            "fz_err_n": fz_err_sum / denom,
            "wm_peak_force_loss": peak_sum / denom,
            "f_peak_err_n": peak_err_sum / denom,
            "wm_peak_touchdown_mae": td_err_sum / max(td_cnt, 1.0),
            "wm_peak_high_mae": high_err_sum / max(high_cnt, 1.0),
            "wm_peak_recall": high_tp / max(high_cnt, 1.0),
        }

    def report_ground_contact(self) -> dict[str, float | int]:
        (
            acc_sum,
            bce_sum,
            mask_sum,
            wall_p_sum,
            wall_cnt,
            conflict_sum,
            gpos_cnt,
            first_conflict_sum,
            first_gpos_cnt,
            contact_acc_sum,
            top_bce_sum,
            top_mask_sum,
            top_acc_sum,
            top_tp,
            top_pred_pos,
            top_true_pos,
            top_conflict_sum,
            top_first_conflict_sum,
            top_first_true_pos,
            top_cap_conflict_sum,
            top_first_cap_conflict_sum,
        ) = self.ground_stats.tolist()
        self.ground_stats.zero_()
        out: dict[str, float | int] = {
            "wm_contact_acc": contact_acc_sum / max(mask_sum, 1.0),
            "wm_ground_acc": acc_sum / max(mask_sum, 1.0),
            "wm_ground_bce": bce_sum / max(mask_sum, 1.0),
            "wm_wall_only_ground_prob": wall_p_sum / max(wall_cnt, 1.0),
            "wm_wall_only_count": int(round(wall_cnt)),
            "wm_ground_gate_conflict": conflict_sum / max(gpos_cnt, 1.0),
            "wm_ground_gate_conflict_first": first_conflict_sum / max(first_gpos_cnt, 1.0),
        }
        if top_mask_sum > 0.0:
            out.update(
                {
                    "wm_plank_top_bce": top_bce_sum / max(top_mask_sum, 1.0),
                    "wm_plank_top_acc": top_acc_sum / max(top_mask_sum, 1.0),
                    "wm_plank_top_precision": top_tp / max(top_pred_pos, 1.0),
                    "wm_plank_top_recall": top_tp / max(top_true_pos, 1.0),
                    "wm_plank_top_pos_count": int(round(top_true_pos)),
                    "wm_plank_top_gate_conflict": top_conflict_sum / max(top_true_pos, 1.0),
                    "wm_plank_top_gate_conflict_first": top_first_conflict_sum / max(top_first_true_pos, 1.0),
                    "wm_plank_top_cap_conflict": top_cap_conflict_sum / max(top_true_pos, 1.0),
                    "wm_plank_top_cap_conflict_first": top_first_cap_conflict_sum / max(top_first_true_pos, 1.0),
                }
            )
        return out

    def _wm_step(self, state, tf, aux, target, previous_target, xi_n, *, return_peak: bool = True):
        if self.impulse:
            out = self.wm.step_full(
                state,
                tf,
                target,
                previous_target,
                xi_n,
                aux,
                return_ground=True,
                return_wall=True,
                return_plank_top=True,
                return_peak=return_peak,
                flat=self.is_flat,
            )
            if return_peak:
                next_state, logits, forces, ground, wall_prob, plank_top_prob, force_peaks = out
            else:
                next_state, logits, forces, ground, wall_prob, plank_top_prob = out
                force_peaks = None
            return next_state, logits, forces, ground, wall_prob, plank_top_prob, force_peaks
        next_state, logits = self.wm.step(state, tf, target, previous_target, xi_n, self.dt, column_features=aux)
        return next_state, logits, None, torch.sigmoid(logits), None, None, None

    def _rollout_aux(self, state, ctx):
        if self.impulse:
            return self.mdp.impulse_geometry(state, ctx["fp"], ctx["rot"][..., 1:3, :, :])
        if self.mdp.columns is not None:
            return self.mdp.columns.wm_features(ctx["fp"], ctx["rot"][..., 1:3, :, :], yaw_mat(state[1]))
        return None

    def compute_wm_loss(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi: torch.Tensor,
        s1: torch.Tensor,
        c1: torch.Tensor,
        mask: torch.Tensor,
        f1: torch.Tensor | None = None,
        g1: torch.Tensor | None = None,
        plank_top: torch.Tensor | None = None,
        f1_peak: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        wm_cfg = self.config.world_model
        state = unflatten_state(s[:, 0])
        preds, logits_list, ground_list, phi_list, force_list, peak_list = [], [], [], [], [], []
        top_list, top_phi_list, top_present_list = [], [], []
        for step_idx in range(wm_cfg["window"]):
            tf, aux = self.mdp.wm_inputs(state, impulse=self.impulse)
            state, logits, forces, ground, _, top_prob, force_peaks = self._wm_step(
                state, tf, aux,
                self.mdp.joint_target(a[:, step_idx]),
                self.mdp.joint_target(a_prev[:, step_idx]),
                normalize_xi(xi[:, step_idx]),
            )
            if forces is not None:
                force_list.append(forces)
            if force_peaks is not None:
                peak_list.append(force_peaks)
            if self.impulse:
                phi_list.append(aux["phi"])
                if self.wm.top_dim:
                    top_list.append(top_prob)
                    top_phi_list.append(aux["top_phi"])
                    top_present_list.append(aux["top_present"])
            preds.append(state)
            logits_list.append(logits)
            ground_list.append(ground)

        s_hat = tuple(torch.stack([pred[i] for pred in preds], dim=1) for i in range(6))
        logits_all = torch.stack(logits_list, dim=1)

        norm = self.wm.output_normalizer if self.impulse else self.wm.increment_normalizer
        std = torch.maximum(norm.std(), self.err_floor)
        err = ((self.wm.state_error(s_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
        bce = nn.functional.binary_cross_entropy_with_logits(logits_all, c1, reduction="none").mean(-1)
        ground_stats = None
        if self.impulse and g1 is not None:
            g_raw = torch.stack(ground_list, dim=1)
            g_all = g_raw.clamp(1e-5, 1.0 - 1e-5)
            g_logits = torch.log(g_all) - torch.log1p(-g_all)
            bce_ground = nn.functional.binary_cross_entropy_with_logits(g_logits, g1, reduction="none").mean(-1)
            bce = 0.5 * (bce + bce_ground)
            bce_top = None
            if plank_top is not None and self.wm.top_dim:
                top_raw = torch.stack(top_list, dim=1)
                top_all = top_raw.clamp(1e-5, 1.0 - 1e-5)
                top_logits = torch.log(top_all) - torch.log1p(-top_all)
                bce_top = nn.functional.binary_cross_entropy_with_logits(top_logits, plank_top, reduction="none").mean(-1)
                bce = bce + 0.5 * bce_top
            with torch.no_grad():
                g_det = g_raw.detach()
                phi_all = torch.stack(phi_list, dim=1).detach()
                mask_f = mask.unsqueeze(-1)
                c1_pos = c1 > 0.5
                g1_pos = g1 > 0.5
                wall_only = (c1_pos & ~g1_pos).float() * mask_f
                g_pos = g1_pos.float() * mask_f
                gate_conflict = (phi_all > self.wm.GATE_EPS).float() * g_pos
                zero = mask.new_zeros(())
                if bce_top is not None:
                    top_det = top_raw.detach()
                    top_phi_all = torch.stack(top_phi_list, dim=1).detach()
                    top_pres_all = torch.stack(top_present_list, dim=1)
                    top_pred = top_det > 0.5
                    top_pos_b = plank_top > 0.5
                    top_pos = top_pos_b.float() * mask_f
                    top_conflict = ((~top_pres_all) | (top_phi_all > self.wm.GATE_EPS)).float() * top_pos
                    top_gate_all = torch.where(
                        top_pres_all,
                        torch.sigmoid((self.wm.GATE_EPS - top_phi_all) / self.wm.GATE_TAU),
                        torch.zeros_like(top_phi_all),
                    )
                    top_cap_conflict = ((top_gate_all * g_det) <= 0.5).float() * top_pos
                    top_terms = (
                        (bce_top.detach() * mask).sum(),
                        mask.sum(),
                        ((top_pred.float() == plank_top).float().mean(-1) * mask).sum(),
                        ((top_pred & top_pos_b).float() * mask_f).sum(),
                        (top_pred.float() * mask_f).sum(),
                        top_pos.sum(),
                        top_conflict.sum(),
                        top_conflict[:, :1].sum(),
                        top_pos[:, :1].sum(),
                        top_cap_conflict.sum(),
                        top_cap_conflict[:, :1].sum(),
                    )
                else:
                    top_terms = (zero,) * 11
                ground_stats = torch.stack(
                    (
                        (((g_det > 0.5).float() == g1).float().mean(-1) * mask).sum(),
                        (bce_ground.detach() * mask).sum(),
                        mask.sum(),
                        (g_det * wall_only).sum(),
                        wall_only.sum(),
                        gate_conflict.sum(),
                        g_pos.sum(),
                        gate_conflict[:, :1].sum(),
                        g_pos[:, :1].sum(),
                        (((logits_all.detach() > 0).float() == c1).float().mean(-1) * mask).sum(),
                        *top_terms,
                    )
                )
        batch_size = s1.shape[0]
        l_dyn = (err * mask).sum() / batch_size
        l_contact = (bce * mask).sum() / batch_size
        acc = ((((logits_all > 0).float() == c1).float().mean(-1)) * mask).sum() / mask.sum().clamp(min=1.0)

        total_loss = l_dyn + wm_cfg["contact_weight"] * l_contact
        stats = None
        if self.impulse:
            # Supervise the 3D substep-averaged impulse force (for dynamics) and the per-foot substep peak force.
            assert f1 is not None and f1_peak is not None
            predicted = torch.stack(force_list, dim=1)
            force_error = nn.functional.smooth_l1_loss(
                predicted / self.wm.F0, f1 / self.wm.F0, reduction="none"
            ).sum(-1).mean(-1)
            force_sum = (force_error * mask).sum()
            predicted_peak = torch.stack(peak_list, dim=1)
            peak_error = nn.functional.smooth_l1_loss(
                predicted_peak / self.wm.F0, f1_peak / self.wm.F0, reduction="none"
            ).mean(-1)
            peak_sum = (peak_error * mask).sum()
            total_loss = (
                total_loss
                + wm_cfg["force_weight"] * force_sum / batch_size
                + wm_cfg["peak_force_weight"] * peak_sum / batch_size
            )
            with torch.no_grad():
                delta = predicted - f1
                peak_abs = (predicted_peak - f1_peak).abs()
                mask_f = mask.unsqueeze(-1)
                contact_src = g1 if g1 is not None else c1
                if contact_src.shape[1] > 1:
                    td_mask = ((contact_src[:, 1:] > 0.5) & (contact_src[:, :-1] <= 0.5)).float() * mask_f[:, 1:]
                    td_err_sum = (peak_abs[:, 1:] * td_mask).sum()
                    td_cnt = td_mask.sum()
                else:
                    td_err_sum = mask.new_zeros(())
                    td_cnt = mask.new_zeros(())
                high_true = f1_peak > self.impact_threshold_n
                high_pred = predicted_peak > self.impact_threshold_n
                high_f = high_true.float() * mask_f
                high_err_sum = (peak_abs * high_f).sum()
                high_cnt = high_f.sum()
                high_tp = ((high_true & high_pred).float() * mask_f).sum()
                stats = torch.stack((
                    force_sum.detach(),
                    (delta.norm(dim=-1).mean(-1) * mask).sum(),
                    (delta[..., 2].abs().mean(-1) * mask).sum(),
                    peak_sum.detach(),
                    (peak_abs.mean(-1) * mask).sum(),
                    mask.sum(),
                    td_err_sum,
                    td_cnt,
                    high_err_sum,
                    high_cnt,
                    high_tp,
                ))
        return total_loss, l_dyn, err[:, -1], acc, ground_stats, stats

    def update_world_model(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wm_cfg = self.config.world_model
        windows = self.buffer.sample_windows(wm_cfg["batch_size"], wm_cfg["window"])
        self.timer.record("wm_sample")
        loss, l_dyn, e_last, acc, ground_stats, stats = self.compute_wm_loss(
            windows["s"],
            windows["a"],
            windows["a_prev"],
            windows["xi"],
            windows["s1"],
            windows["c1"],
            windows["mask"],
            windows.get("f1"),
            windows.get("g1"),
            windows.get("plank_top"),
            windows.get("f1_peak"),
        )
        if ground_stats is not None:
            self.ground_stats.add_(ground_stats)
        if stats is not None:
            self.force_stats.add_(stats)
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
                bs, F, keys=("s", "s1", "cmd", "done", "amp_ok"), recent=int(cfg.recent), env_ids=self.amp_envs
            )
            cmd_const = ((windows["cmd"][:, -1:] - windows["cmd"]).abs().amax(dim=(-1, -2)) < 1e-3).float()
            wt = (windows["mask"][:, -1] > 0.5).float() * windows["amp_ok"].amin(dim=1) * cmd_const
            with torch.no_grad():
                feats = self.amp_frame_fn(unflatten_state(windows["s"]))
            cond = command_to_amp_cond(
                windows["cmd"][:, -1], float(cfg.jog_lo), float(cfg.jog_hi), float(cfg.walk_lo), float(cfg.walk_hi)
            )
            out = self.amp_trainer.update_step(feats, wt, cond)
        self.timer.record("amp")
        return out

    def imagine_chunk(
        self,
        state: tuple[torch.Tensor, ...],
        tf: torch.Tensor,
        aux: torch.Tensor | dict[str, torch.Tensor] | None,
        obs: torch.Tensor,
        extra: torch.Tensor,
        a_prev: torch.Tensor,
        cmd_state: torch.Tensor,
        cmd: torch.Tensor,
        fresh_cmd_state: torch.Tensor,
        xi: torch.Tensor,
        xi_n: torch.Tensor,
        xy_d: torch.Tensor,
        z_d: torch.Tensor,
        use_fpm: bool,
        sym_indices: torch.Tensor | None = None,
    ):
        """Run ``self.imag_unroll`` (4) fused imagined steps inside one compiled block (pose-only FK, zero RNG tick)."""
        s_list, tf_list, fp_list, hb_list = [], [], [], []
        c_list, g_list, a_list, ap_list, cs_list, cn_list = [], [], [], [], [], []
        turn_list, rot_list, force_list, wall_list, top_list, unsupported_list = [], [], [], [], [], []
        sym_obs, sym_extra = [], []
        for step in range(self.imag_unroll):
            if sym_indices is not None:
                idx = sym_indices[step]
                sym_obs.append(obs.detach().index_select(0, idx))
                sym_extra.append(extra.detach().index_select(0, idx))
            ap_list.append(a_prev)
            cs_list.append(cmd)
            action_isaac = self.pi(obs.unsqueeze(1), extra)
            action_mj = self.mdp.jmap.to_mj(action_isaac)
            need_peak = self.collect_plank_forces and not self.is_flat
            state, logits, _, ground, wall_prob, top_prob, force_peaks = self._wm_step(
                state, tf, aux,
                self.mdp.joint_target(action_mj),
                self.mdp.joint_target(a_prev),
                xi_n,
                return_peak=need_peak,
            )
            ctx = self.mdp.context_pose(state)
            if self.pg_event:
                unsupported_list.append(ctx["unsupported_sole"])
            if self.mdp.plank_rewards is not None:
                rot_list.append(ctx["rot"])
            if need_peak:
                force_list.append(force_peaks)
            if self.collect_wall_prob and not self.is_flat:
                wall_list.append(wall_prob)
            if self.collect_plank_top and not self.is_flat:
                top_list.append(top_prob)
            if self.mdp.cfg.w_turn_progress:
                # Pair the resulting foot poses with the command that produced this action.
                turn_list.append(turn_frame(ctx["rot"], state[3][..., 2], cmd))
            tf = ctx["tf"]
            aux = self._rollout_aux(state, ctx)
            cmd_state = tick_cmd_state_pre(cmd_state, fresh_cmd_state, self.dt)
            cmd = eval_command(cmd_state, state[1], self.cmd_cfg)
            obs = self.mdp.proprio(state, action_mj, cmd, xi)
            with torch.no_grad():
                footholds = (
                    self.fpm(self.mdp.system_state(state, cmd).detach())
                    if use_fpm
                    else self.mdp.bootstrap_footholds(obs.shape[0])
                )
            extra = self.mdp.perceive(state, ctx, footholds, xy_d, z_d, command=cmd)
            a_prev = action_mj
            s_list.append(state)
            tf_list.append(tf)
            fp_list.append(ctx["fp"])
            hb_list.append(ctx["hb"])
            c_list.append(torch.sigmoid(logits))
            g_list.append(ground)
            a_list.append(action_mj)
            cn_list.append(cmd)

        s_stack = tuple(torch.stack([st[i] for st in s_list], dim=0) for i in range(6))
        return (
            state,
            tf,
            aux,
            obs,
            extra,
            a_prev,
            cmd_state,
            cmd,
            s_stack,
            torch.stack(tf_list, dim=0),
            torch.stack(fp_list, dim=0),
            torch.stack(hb_list, dim=0),
            torch.stack(c_list, dim=0),
            torch.stack(g_list, dim=0),
            torch.stack(a_list, dim=0),
            torch.stack(ap_list, dim=0),
            torch.stack(cs_list, dim=0),
            torch.stack(cn_list, dim=0),
            torch.stack(turn_list) if turn_list else None,
            torch.stack(rot_list) if rot_list else None,
            torch.stack(force_list) if force_list else None,
            torch.stack(wall_list) if wall_list else None,
            torch.stack(top_list) if top_list else None,
            torch.stack(unsupported_list) if unsupported_list else None,
            (torch.cat(sym_obs), torch.cat(sym_extra)) if sym_obs else None,
        )

    def reward_and_termination(self, state, prev_state, ctx, contact, action, last_action, cmd):
        return (
            self.mdp.reward(state, prev_state, ctx, contact, action, last_action, cmd, self.dt),
            self.mdp.soft_termination(state, ctx),
        )

    def critic_features(self, state, contact, cmd, xi_n, ctx=None):
        return self.mdp.critic_features(state, self.mdp.context_pose(state) if ctx is None else ctx, contact, cmd, xi_n)

    def _critic_mb_loss(self, xb: torch.Tensor, yb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
        return (wb * (self.critic(xb) - yb) ** 2).sum() / wb.sum().clamp(min=1.0)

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
        fresh_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=dev)
        if cmd_fresh > 0.0:
            fresh_mask = torch.rand(batch_size, 1, device=dev) < cmd_fresh
            cmd_state = torch.where(fresh_mask, sample_cmd_state(batch_size, dev, self.cmd_cfg), cmd_state)
        fresh_cmd_state = sample_cmd_state(batch_size, dev, self.cmd_cfg)
        if self.mdp.plank_rewards is not None:
            for sampled in (cmd_state, fresh_cmd_state):
                self.mdp.plank_rewards.clamp_command_state(sampled, start["plank"], self.plank_vx)
        cmd = eval_command(cmd_state, state[1], self.cmd_cfg)
        xi_n = normalize_xi(xi)
        xy_d = (2.0 * torch.rand(batch_size, 2, device=dev) - 1.0) * XY_DRIFT
        z_d = (2.0 * torch.rand(batch_size, device=dev) - 1.0) * Z_DRIFT
        ctx0 = self.mdp.context_pose(state)
        tf = ctx0["tf"]
        aux = self._rollout_aux(state, ctx0)

        with torch.no_grad():
            obs = self.mdp.proprio(state, a_prev, cmd, xi)
            c0 = start["c0"] if "c0" in start else hist["c1"][:, -2]
            g0 = start["g0"] if "g0" in start else hist.get("g1", hist["c1"])[:, -2]
            fh = self.fpm(self.mdp.system_state(state, cmd)) if use_fpm else self.mdp.bootstrap_footholds(batch_size)
            extra = self.mdp.perceive(state, ctx0, fh, xy_d, z_d, command=cmd)
            win0 = self.amp_frame_fn(unflatten_state(hist["s"][:, -F:]))

        set_requires_grad(self.wm, self.critic, self.fpm, enabled=False)
        state0, cmd0 = state, cmd
        s_chunks = [[] for _ in range(6)]
        tf_chunks, fp_chunks, hb_chunks = [], [], []
        c_chunks, g_chunks, a_chunks, ap_chunks, cs_chunks, cn_chunks = [], [], [], [], [], []
        turn_chunks, rot_chunks, force_chunks, wall_chunks, top_chunks, unsupported_chunks = [], [], [], [], [], []
        self.timer.record("pi_setup")

        n_chunks = horizon // self.imag_unroll
        sym_obs, sym_extra = [], []
        sym_indices = None
        if self.sym_coef:
            per_step = min(batch_size, max(1, 4096 // horizon))
            sym_indices = torch.randint(
                batch_size, (n_chunks, self.imag_unroll, per_step), device=dev, generator=self.sym_rng
            )
        for chunk in range(n_chunks):
            (
                state,
                tf,
                aux,
                obs,
                extra,
                a_prev,
                cmd_state,
                cmd,
                s_st,
                tf_st,
                fp_st,
                hb_st,
                c_st,
                g_st,
                a_st,
                ap_st,
                cs_st,
                cn_st,
                turn_st,
                rot_st,
                force_st,
                wall_st,
                top_st,
                unsupported_st,
                sym_st,
            ) = self.imagine_chunk(
                state, tf, aux, obs, extra, a_prev, cmd_state, cmd, fresh_cmd_state, xi, xi_n, xy_d, z_d, use_fpm,
                None if sym_indices is None else sym_indices[chunk],
            )
            if sym_st is not None:
                sym_obs.append(sym_st[0])
                sym_extra.append(sym_st[1])
            for i in range(6):
                s_chunks[i].append(s_st[i])
            tf_chunks.append(tf_st)
            fp_chunks.append(fp_st)
            hb_chunks.append(hb_st)
            c_chunks.append(c_st)
            g_chunks.append(g_st)
            a_chunks.append(a_st)
            ap_chunks.append(ap_st)
            cs_chunks.append(cs_st)
            cn_chunks.append(cn_st)
            if rot_st is not None:
                rot_chunks.append(rot_st)
            if unsupported_st is not None:
                unsupported_chunks.append(unsupported_st)
            if force_st is not None:
                force_chunks.append(force_st)
            if wall_st is not None:
                wall_chunks.append(wall_st)
            if top_st is not None:
                top_chunks.append(top_st)
            if turn_st is not None:
                turn_chunks.append(turn_st)
        self.timer.record("pi_rollout")

        s_h = tuple(torch.cat(s_chunks[i], dim=0) for i in range(6))  # each (H, B, ...)
        s_prev_h = tuple(torch.cat((state0[i].unsqueeze(0), s_h[i][:-1]), dim=0) for i in range(6))
        s_all = tuple(x.flatten(0, 1) for x in s_h)
        s_prev_all = tuple(x.flatten(0, 1) for x in s_prev_h)
        tf_h = torch.cat(tf_chunks, dim=0)
        fp_h = torch.cat(fp_chunks, dim=0)
        hb_h = torch.cat(hb_chunks, dim=0)
        c_h = torch.cat(c_chunks, dim=0)
        g_h = torch.cat(g_chunks, dim=0)
        a_h = torch.cat(a_chunks, dim=0)
        ap_h = torch.cat(ap_chunks, dim=0)
        cs_h = torch.cat(cs_chunks, dim=0)
        cn_h = torch.cat(cn_chunks, dim=0)

        fv_all = self.foot_vel_fn(*s_all)
        ctx_all = {"tf": tf_h.flatten(0, 1), "fp": fp_h.flatten(0, 1), "hb": hb_h.flatten(0, 1), "fv": fv_all}
        cmd_all = cs_h.flatten(0, 1)
        rewards, dones = self.reward_and_termination(
            s_all, s_prev_all, ctx_all, g_h.flatten(0, 1), a_h.flatten(0, 1), ap_h.flatten(0, 1), cmd_all
        )
        rewards = rewards.view(horizon, batch_size)
        dones = dones.view(horizon, batch_size)

        lerp = float(acfg.lerp)
        rewards = self.mdp.base_scale(lerp) * rewards
        if self.mdp.plank_rewards is not None:
            # Reuse batched foot velocities and shift by one to get pre-touchdown speeds.
            pre_vz = torch.cat((self.foot_vel_fn(*state0)[..., 2], fv_all[:-batch_size, :, 2]))
            previous = torch.cat((g0, g_h[:-1].flatten(0, 1)))
            ctx_all["rot"] = torch.cat(rot_chunks).flatten(0, 1)
            g_flat = g_h.flatten(0, 1)
            if force_chunks:
                ctx_all["foot_force_peaks"] = torch.cat(force_chunks).flatten(0, 1)
            elif self.collect_plank_forces:
                ctx_all["foot_force_peaks"] = torch.zeros_like(g_flat)
            if wall_chunks:
                ctx_all["wall_prob"] = torch.cat(wall_chunks).flatten(0, 1)
            elif self.collect_wall_prob:
                ctx_all["wall_prob"] = torch.zeros_like(g_flat)
            if top_chunks:
                ctx_all["plank_top_prob"] = torch.cat(top_chunks).flatten(0, 1)
            elif self.collect_plank_top:
                ctx_all["plank_top_prob"] = torch.zeros_like(g_flat)
            terrain_r, terrain_gate, _, _ = self.mdp.plank_rewards.compute(
                self.mdp, s_all, ctx_all, g_flat, previous, pre_vz, cmd_all, start["recovery"], self.dt
            )
            rewards = rewards + terrain_r.view(horizon, batch_size)
        if amp_ramp > 0.0 and lerp > 0.0:
            imag_frames = self.amp_frame_fn(s_all).view(horizon, batch_size, -1).transpose(0, 1)  # (B, H, 76)
            seq = torch.cat((win0, imag_frames), dim=1)  # (B, F + H, 76)
            idx = torch.arange(1, horizon + 1, device=dev)[:, None] + torch.arange(F, device=dev)[None, :]
            wins = seq[:, idx]  # (B, H, F, 76)
            cond = (
                command_to_amp_cond(
                    cmd_all, float(acfg.jog_lo), float(acfg.jog_hi), float(acfg.walk_lo), float(acfg.walk_hi)
                )
                .view(horizon, batch_size, -1)
                .transpose(0, 1)
            )
            t_idx = torch.arange(horizon, device=dev).unsqueeze(0)
            amp_valid = ((~fresh_mask) | (t_idx >= F)).float()  # (B, H): exclude old-history transient on fresh jumps
            stats_valid = ((~fresh_mask) & (t_idx >= F)).float()  # (B, H): steady-state pure-imagined windows for mu/sigma_imag
            if self.mdp.plank_rewards is not None:
                stats_valid = self.mdp.plank_rewards.clean_imag_mask(
                    stats_valid, start["plank"], terrain_gate.view(horizon, batch_size), hist["amp_ok"], F
                )
            style = self.amp_trainer.style_reward(
                wins, cond, valid_mask=stats_valid, update_imag_mu=True
            ).transpose(0, 1)  # (H, B), BPTT through D
            gate = self.mdp.amp_style_gate(s_all, cmd_all, float(acfg.track_lo)).view(horizon, batch_size)
            if self.mdp.plank_rewards is not None:
                r_amp, _ = self.mdp.plank_rewards.blend_amp(
                    self.mdp,
                    s_all,
                    cmd_all,
                    style,
                    gate,
                    terrain_gate.view(horizon, batch_size),
                    lerp,
                    amp_ramp,
                    self.dt,
                    amp_valid=amp_valid.transpose(0, 1),
                )
            else:
                r_amp = lerp * self.dt * amp_ramp * amp_valid.transpose(0, 1) * gate * style
            rewards = rewards + r_amp
            self.last_amp_r_style = (r_amp.detach() / self.dt).mean()
        else:
            self.last_amp_r_style = torch.zeros((), device=dev)

        if turn_chunks:
            prefix = hist["turn_frame"].masked_fill(fresh_mask.unsqueeze(0), 0.0)
            turn_score, _ = turn_progress_reward(torch.cat([prefix, *turn_chunks]), self.mdp.cfg)
            rewards = rewards + self.dt * self.mdp.cfg.w_turn_progress * turn_score

        # Keep full-horizon diagnostics and TD targets even when the policy bootstraps earlier.
        alive = torch.cumprod(1.0 - dones, dim=0)
        alive_before = torch.cat((torch.ones(1, batch_size, device=dev), alive[:-1]), dim=0)
        final_survival = alive[-1]
        mean_imagined_reward = (alive_before * rewards).detach().sum(0) / horizon / self.dt
        disc = gamma ** torch.arange(horizon, device=dev, dtype=torch.float32).unsqueeze(-1)
        if self.pg_event:
            # Equivalent to .4's return recursion. Gather just the first event (or final
            # step) per trajectory, keeping the event reward and the differentiable V(s_next).
            end, keep, self.last_event_share = touchdown_cut(g_h, g0, torch.cat(unsupported_chunks), self.pg_event)
            batch = torch.arange(batch_size, device=dev)
            state_end = tuple(x[end, batch] for x in s_h)
            ctx_end = {"tf": tf_h[end, batch], "fp": fp_h[end, batch]}
            c_end, cmd_end = c_h[end, batch], cn_h[end, batch]
            discount_end = disc[end, 0] * gamma * alive[end, batch]
            disc = disc * keep
        else:
            state_end, c_end, cmd_end = state, c_h[-1], cn_h[-1]
            ctx_end = {"tf": tf_h[-1], "fp": fp_h[-1]}
            discount_end = (gamma**horizon) * final_survival
        v_end = self.critic_fn(self.critic_features(state_end, c_end, cmd_end, xi_n, ctx_end))
        G = (disc * alive_before * rewards).sum(dim=0) + discount_end * v_end
        loss = -G.mean()

        self.timer.record("pi_return")
        if self.sym_coef:
            sym_loss, stats = self.sym_loss_fn(
                self.pi,
                torch.cat(sym_obs),
                torch.cat(sym_extra),
                float(acfg.jog_lo),
                float(acfg.jog_hi),
                float(acfg.walk_lo),
                float(acfg.walk_hi),
            )
            loss = loss + self.sym_coef * sym_loss
            self.sym_stats.add_(stats)
            self.timer.record("pi_sym")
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

        # Critic TD(lambda) fit weighted by alive_before (compiled + rollout-axis minibatching)
        rews_d, dones_d = rewards.detach(), dones.detach()
        with torch.no_grad():
            s_c = tuple(torch.cat((state0[i].unsqueeze(0), s_h[i].detach()), dim=0).flatten(0, 1) for i in range(6))
            c_c = torch.cat((c0.unsqueeze(0), c_h.detach()), dim=0).flatten(0, 1)
            cmd_c = torch.cat((cmd0.detach().unsqueeze(0), cn_h.detach()), dim=0).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(horizon + 1, -1, -1).flatten(0, 1)
            ctx_c = {
                "tf": torch.cat((ctx0["tf"].detach().unsqueeze(0), tf_h.detach()), dim=0).flatten(0, 1),
                "fp": torch.cat((ctx0["fp"].detach().unsqueeze(0), fp_h.detach()), dim=0).flatten(0, 1),
            }
            critic_x = self.critic_features(s_c, c_c, cmd_c, xi_c, ctx_c).view(horizon + 1, batch_size, -1)
            self.critic.norm.update(critic_x)
            values = self.critic_fn(critic_x)
            target_r = values[-1]
            targets_rev = []
            for t in range(horizon - 1, -1, -1):
                target_r = rews_d[t] + gamma * (1.0 - dones_d[t]) * ((1.0 - lam_td) * values[t + 1] + lam_td * target_r)
                targets_rev.append(target_r)
            targets = torch.stack(targets_rev[::-1])  # (H, B)

        # Transpose to (B, H, ...) so rollout-axis minibatches are contiguous slices with zero 98k-element scatter
        x_bh = critic_x[:-1].transpose(0, 1).contiguous()
        y_bh = targets.transpose(0, 1).contiguous()
        w_bh = alive_before.detach().transpose(0, 1).contiguous()
        num_minibatches = int(pi_cfg["critic_minibatches"])
        mb_b = max(1, batch_size // num_minibatches)
        v_loss = torch.zeros((), device=dev)
        for _ in range(int(pi_cfg["critic_epochs"])):
            perm = torch.randperm(batch_size, device=dev)
            x_shuf = x_bh[perm]
            y_shuf = y_bh[perm]
            w_shuf = w_bh[perm]
            for i in range(num_minibatches):
                lo_i, hi_i = i * mb_b, (i + 1) * mb_b
                v_loss = self._critic_mb_loss(
                    x_shuf[lo_i:hi_i].reshape(-1, x_bh.shape[-1]),
                    y_shuf[lo_i:hi_i].reshape(-1),
                    w_shuf[lo_i:hi_i].reshape(-1),
                )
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
