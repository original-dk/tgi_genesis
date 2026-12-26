"""Self-contained thin-plank terrain adapter: local rewards, thresholds, and AMP modulation.

Designed to layer cleanly on top of the flat-ground AMP milestone without duplicating
terrain reward logic, gate thresholds, command limits, or AMP-transfer rules across
the simulator, imagination updates, and training loop.
"""

from __future__ import annotations

import math

import torch

from .heightmap import RiserClearance
from .rotations import mv3, yaw_mat

VALID_TRANSFER_MODES = ("track_lin", "track_lin_xy", "none")


def recovery_trace(overlap, initial, dt, duration):
    """Per-foot linear release. A new crossing restarts the timer even within a rollout."""
    time = torch.arange(1, overlap.shape[0] + 1, device=overlap.device)[:, None, None] * (dt / duration)
    last = torch.where(overlap, time, -torch.inf).cummax(dim=0).values
    return torch.maximum(initial - time, 1 - (time - last)).clamp(0, 1)


def shorten_recovery(land, base_duration, target_duration):
    """Exact linear recovery trace for a shorter duration ``target_duration <= base_duration``."""
    if target_duration == base_duration:
        return land
    return (1.0 - (base_duration / target_duration) * (1.0 - land)).clamp(0.0, 1.0)


def touchdown_velocity(contact, previous, pre_vz, safe):
    onset = (contact - previous).detach().clamp_min(0)
    return onset * torch.relu(-pre_vz - safe).square()


def group_scale(group):
    scale = float(group["scale"])
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Reward group scale must be finite and nonnegative")
    return scale if group["enabled"] else 0.0


class PlankRewards:
    """Thin-plank terrain reward & AMP modulation adapter on top of the flat AMP base."""

    def __init__(self, mdp, joint_names):
        self.terrain = mdp.terrain
        self.cross = mdp.cfg.cross
        self.land = mdp.cfg.land
        self.gates = mdp.cfg.gates
        self.cross_scale = group_scale(self.cross)
        self.land_scale = group_scale(self.land)
        self.waist_roll = joint_names.index("waist_roll_joint")
        # A 5 cm sole grid can miss an entire 4 cm board. Only densify the
        # reward grid, keeping WM feature dimensions compatible with 40k.
        self.grid = self.terrain._rect((-0.10, 0.10, 11), (-0.04, 0.04, 5), mdp.default_q.device)
        self.dist = mdp.corr_d

        # Explicit, configurable detection and modulation thresholds (with backward-compatible defaults).
        self.moving_cmd_threshold = float(self.gates.get("moving_cmd_threshold", 0.05))
        self.obstacle_height = float(self.gates.get("obstacle_height", 0.025))
        self.approach_start = float(self.gates.get("approach_start", 0.60))
        self.approach_end = float(self.gates.get("approach_end", 0.20))
        self.cross_start = float(self.gates.get("cross_start", 0.20))
        self.cross_end = float(self.gates.get("cross_end", 0.04))
        self.approach_amp = float(self.gates["approach_amp"])
        self.cross_amp = float(self.gates["cross_amp"])
        self.recovery_amp = float(self.gates["recovery_amp"])
        self.recovery_seconds = float(self.gates["recovery_seconds"])
        self.transfer_mode = str(self.gates.get("transfer_mode", "track_lin"))

        swing = self.cross["swing"]
        self.d_pre_base = float(swing["distance"])
        self.d_pre_gain = float(swing.get("distance_vel_gain", 0.0))
        self.d_full_base = float(swing.get("full_distance", 0.06))
        self.d_full_gain = float(swing.get("full_distance_vel_gain", 0.0))
        self.swing_margin = float(swing["margin"])
        self.margin = float(self.cross["approach"]["margin"])

        if self.d_pre_base <= 0 or self.cross["posture"]["upright_std"] <= 0:
            raise ValueError("Swing distance and posture upright_std must be positive")
        if self.d_pre_gain < 0 or self.d_full_gain < 0:
            raise ValueError("Swing velocity gains must be nonnegative")
        if not 0 <= self.d_full_base < self.d_pre_base:
            raise ValueError("Swing full_distance must satisfy 0 <= full_distance < distance")
        if self.margin <= 0 or self.recovery_seconds <= 0:
            raise ValueError("Stance margin and gate recovery duration must be positive")
        if not (self.approach_start > self.approach_end and self.cross_start > self.cross_end):
            raise ValueError("Gate distance ranges must satisfy start > end")
        if not 0 <= self.cross_amp <= self.approach_amp <= 1:
            raise ValueError("Invalid AMP gate bounds")
        if not 0 <= self.recovery_amp <= 1:
            raise ValueError("Invalid recovery AMP gate")
        if self.transfer_mode not in VALID_TRANSFER_MODES:
            raise ValueError(f"Unsupported transfer_mode={self.transfer_mode!r}; expected one of {VALID_TRANSFER_MODES}")

        self.foothold_step_dz = float(self.land["placement"].get("step_dz", 0.03))
        self.foothold_step_temp = float(self.land["placement"].get("step_temp", 0.01))
        self.flatness_clip = float(self.land["support"].get("clip", 0.05))
        self.overspeed_margin = float(self.cross.get("motion", {}).get("overspeed_margin", 0.1))
        self.lin_z_recovery_seconds = float(
            self.cross.get("motion", {}).get("lin_z_recovery_seconds", self.recovery_seconds)
        )
        self.impact_n = float(self.land.get("impact", {}).get("threshold_n", 850.0))
        self.impact_recovery_seconds = float(
            self.land.get("impact", {}).get("recovery_seconds", self.recovery_seconds)
        )
        if not math.isfinite(self.overspeed_margin) or self.overspeed_margin < 0:
            raise ValueError("cross.motion.overspeed_margin must be finite and nonnegative")
        if not math.isfinite(self.impact_n) or self.impact_n <= 0:
            raise ValueError("land.impact.threshold_n must be finite and positive")
        for name, sec in (
            ("cross.motion.lin_z_recovery_seconds", self.lin_z_recovery_seconds),
            ("land.impact.recovery_seconds", self.impact_recovery_seconds),
        ):
            if not math.isfinite(sec) or not 0 < sec <= self.recovery_seconds:
                raise ValueError(f"{name} must be finite and in (0, gates.recovery_seconds]")
        self.riser = RiserClearance(self.terrain.hm, 0.10, 0.04, self.margin)
        self.weights = {
            "stance_riser": 0.0,
            "swing_clearance": 0.0,
            "wall_contact": 0.0,
            "gait_flight": 0.0,
            "foot_collision": 0.0,
            "obstacle_clearance": 0.0,
            "lin_z": 0.0,
            "overspeed": 0.0,
            "torso_upright": 0.0,
            "torso_roll": 0.0,
            "torso_roll_rate": 0.0,
            "foothold": 0.0,
            "edge": 0.0,
            "foot_flatness": 0.0,
            "touchdown_velocity": 0.0,
            "impact": 0.0,
        }
        for group, sections in (
            (self.cross, ("approach", "swing", "posture", "motion")),
            (self.land, ("placement", "support", "touchdown", "impact")),
        ):
            for section in sections:
                # Older plank checkpoints predate the optional m05 terms.
                if section not in group and section in ("motion", "impact"):
                    continue
                spec = group[section]
                for key, weight in spec["weights"].items():
                    self.weights[key] = weight if spec["enabled"] else 0.0
        self.requires_forces = self.land_scale != 0 and self.weights["impact"] != 0
        self.requires_wall_prob = self.cross_scale != 0 and self.weights["wall_contact"] != 0
        self.requires_plank_top = self.land_scale != 0 and self.weights["foothold"] != 0

    @staticmethod
    def clamp_command_state(cmd_state: torch.Tensor, is_plank: torch.Tensor, max_vx: float) -> torch.Tensor:
        """Clamp longitudinal commanded velocity on plank tiles without modifying flat tiles."""
        vx = cmd_state[:, 0]
        cmd_state[:, 0] = torch.where(is_plank, vx.clamp(-max_vx, max_vx), vx)
        return cmd_state

    @staticmethod
    def clean_sim_amp_ok(
        amp_ok: torch.Tensor, is_plank: torch.Tensor, done: torch.Tensor, cross_gate: torch.Tensor
    ) -> torch.Tensor:
        """Restrict AMP discriminator updates to clean flat frames outside crossing and episode ends."""
        return amp_ok * (~is_plank & ~done) * (cross_gate == 0)

    @staticmethod
    def clean_imag_mask(
        amp_valid: torch.Tensor,
        is_plank: torch.Tensor,
        terrain_gate: torch.Tensor,
        hist_amp_ok: torch.Tensor,
        frames: int,
    ) -> torch.Tensor:
        """Restrict imagined AMP style running stats to pure flat windows with clean replay prefixes."""
        horizon = terrain_gate.shape[0]
        clean = (~is_plank).float().unsqueeze(1).expand(-1, horizon)
        clean = clean * (terrain_gate.T == 1)
        clean = torch.cat((hist_amp_ok[:, -frames:], clean), dim=1)
        return amp_valid * clean[:, 1:].unfold(1, frames, 1).amin(-1)

    @staticmethod
    def adapt_normalizers(mdp, world_model, critic, min_std: float = 0.04) -> None:
        """Apply a std floor to terrain channels that were identically zero on flat ground."""
        inv_dim = mdp.critic_dim - mdp.terrain.wm_dim - 2 - 6 - 3 - 9 - mdp.terrain.critic_dim
        nb = mdp.terrain.base_grid.shape[0]
        end = inv_dim + mdp.terrain.wm_dim
        min_var = min_std**2
        for norm in (world_model.input_normalizer, critic.norm):
            norm.var[inv_dim + 1 : inv_dim + 1 + nb].clamp_min_(min_var)
            norm.var[inv_dim + 1 + nb + 2 : end].clamp_min_(min_var)

    def blend_amp(
        self,
        mdp,
        state: tuple[torch.Tensor, ...],
        command: torch.Tensor,
        style: torch.Tensor,
        track_gate: torch.Tensor,
        terrain_gate: torch.Tensor,
        lerp: float,
        amp_ramp: float,
        dt: float,
        amp_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Budget-conserving AMP modulation shared identically by simulator and imagination.

        Returns ``(total_amp_reward, transfer_reward)`` scaled by ``dt``.
        On flat ground (``terrain_gate == 1``), ``transfer_reward == 0`` and the result is
        identical to the flat-ground AMP milestone.
        """
        amp_part = terrain_gate * track_gate * style
        if amp_valid is not None:
            amp_part = amp_valid * amp_part
        if self.transfer_mode == "none":
            r_transfer = torch.zeros_like(amp_part)
        else:
            r_lin = mdp.track_lin(state, command) if self.transfer_mode == "track_lin" else mdp.track_lin_xy(state, command)
            transfer_track = (r_lin * mdp.track_ang(state, command)).view_as(terrain_gate)
            r_transfer = lerp * dt * amp_ramp * (1.0 - terrain_gate) * transfer_track
        r_amp = lerp * dt * amp_ramp * amp_part + r_transfer
        return r_amp, r_transfer

    def swing_envelope_distances(self, cmd_speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Speed-adaptive pre-plank ramp distances ``(d_pre, d_full)`` clamped to corridor range."""
        max_dist = float(self.dist[-1])
        d_pre = (self.d_pre_base + self.d_pre_gain * cmd_speed).clamp(max=max_dist)
        d_full = torch.minimum(self.d_full_base + self.d_full_gain * cmd_speed, d_pre - 1e-3)
        return d_pre, d_full

    def stance_riser_penalty(self, state, ctx, contact, command):
        cmd = command[..., :2].detach()
        speed = cmd.norm(dim=-1, keepdim=True)
        yaw = yaw_mat(state[1].detach())[..., :2, :2]
        travel = (yaw @ (cmd / speed.clamp_min(1e-4)).unsqueeze(-1)).squeeze(-1)
        xy = ctx["fp"][..., :2]
        gap = self.riser(
            xy, self.terrain._yaw2(ctx["rot"][..., 1:3, :, :]), travel.unsqueeze(-2).expand_as(xy)
        )
        return (speed > self.moving_cmd_threshold) * contact.detach() * torch.relu(1 - gap / self.margin).square()

    def motion_penalties(self, state, cmd_speed):
        """m05 base-frame motion costs, before applying the approach/recovery gate."""
        velocity = mv3(state[1].transpose(-1, -2), state[2])
        speed = torch.sqrt(velocity[:, :2].square().sum(-1) + 1e-6)
        return {
            "lin_z": velocity[:, 2].square(),
            "overspeed": torch.relu(speed - cmd_speed.squeeze(-1) - self.overspeed_margin).square(),
        }

    def impact_penalty(self, force_peaks):
        """Per-foot substep peak-force excess in units of 100 N. Keep gradients through the WM's peak head."""
        if force_peaks is None:
            raise ValueError("Enabled land.impact requires per-foot peak forces from ImpulseWorldModel")
        return torch.relu(force_peaks - self.impact_n) / 100.0

    def compute(self, mdp, state, ctx, contact, previous, pre_vz, command, initial, dt):
        """Inputs flattened (time * batch, ...), except initial recovery (batch, 2)."""
        terrain, hm = self.terrain, self.terrain.hm
        g = self.grid
        foot = ctx["fp"]
        rot = ctx["rot"][:, 1:3]
        xy = terrain._points(foot[..., :2], terrain._yaw2(rot), g)
        sole = foot[..., 2:3] + rot[..., 2, 0:1] * g[:, 0] + rot[..., 2, 1:2] * g[:, 1]
        height = hm.query(xy)
        # Exact node values for one-cell boards with bilinear gradients for placement.
        nodes = hm.query_nearest(xy.detach())
        surface = height + (nodes - height).detach()

        cmd_speed = command[:, :2].detach().norm(dim=-1, keepdim=True)
        moving = cmd_speed > self.moving_cmd_threshold
        stance = contact.detach()
        with torch.no_grad():
            pts, _, u_dir = mdp._corridor_points(state, ctx, None, command)
            ahead = hm.query_nearest(pts).amax(-1)
            distance = torch.where(ahead > self.obstacle_height, self.dist, torch.inf).amin(-1)
            under = nodes.amax(-1)
            overlap = under > self.obstacle_height
            trace = recovery_trace(
                overlap.view(-1, *initial.shape), initial, dt, self.recovery_seconds
            )
            land = trace.flatten(0, 1)
            near = ((self.approach_start - distance) / (self.approach_start - self.approach_end)).clamp(0, 1)
            crossing = torch.maximum(
                ((self.cross_start - distance) / (self.cross_start - self.cross_end)).clamp(0, 1),
                overlap.float(),
            )
            near = torch.maximum(near, crossing)
            cross = torch.maximum(near, land).amax(-1)
            impact_land = shorten_recovery(land, self.recovery_seconds, self.impact_recovery_seconds)
            lin_z_land = shorten_recovery(land, self.recovery_seconds, self.lin_z_recovery_seconds)
            # Either foot crossing or recovering transfers load to the other; exclude distant approach.
            impact_gate = torch.maximum(crossing, impact_land).amax(-1)
            # Gate lin_z by swinging-foot crossing or recovery so a grounded foot near the plank does not trigger early.
            lin_z_gate = torch.maximum((1.0 - stance) * crossing, lin_z_land).amax(-1)
            reduction = near * (1 - self.approach_amp)
            reduction += crossing * (self.approach_amp - self.cross_amp)
            amp = 1 - torch.maximum(reduction, land * (1 - self.recovery_amp)).amax(-1)

            d_pre, d_full = self.swing_envelope_distances(cmd_speed)
            in_window = (self.dist[None, None, :] <= d_pre.unsqueeze(-1) + 1e-6) & (ahead > self.obstacle_height)
            h_front = torch.where(in_window, ahead, torch.zeros_like(ahead)).amax(-1)
            ramp = ((d_pre - distance) / (d_pre - d_full).clamp_min(1e-4)).clamp(0.0, 1.0)
            v_fwd = (ctx["fv"][..., :2] * u_dir).sum(-1)
            v_ref = (1.2 * cmd_speed).clamp_min(0.35)
            fwd_gate = (v_fwd / v_ref).clamp(0.0, 1.0)
            wall_blend = ((0.04 - distance) / 0.04).clamp(0.0, 1.0)
            h_req_front = (
                (h_front > self.obstacle_height).float()
                * ramp
                * torch.maximum(fwd_gate, wall_blend)
                * (h_front + self.swing_margin)
            )
            h_req_over = overlap.float() * (under + self.swing_margin)
            h_req = torch.maximum(h_req_front, h_req_over)

        speed = ctx["fv"][..., :2].detach().norm(dim=-1)
        # Keep a clearance gradient when a swinging foot stalls against the face.
        stalled = (distance < 0.14) & (sole.amin(-1).detach() > 0.02) & (speed < 0.15)
        fallback = cmd_speed.clamp(max=0.6)
        speed = torch.where(stalled, torch.maximum(speed, fallback), speed)
        approach = (1 - distance.clamp_min(0) / self.d_pre_base).clamp_min(0)
        gap = torch.relu(ahead.amax(-1) + self.swing_margin - sole.amin(-1))
        collision = moving * approach * speed.clamp(max=2.0) * gap
        clearance = overlap * (1 - stance) * torch.relu(under + self.swing_margin - sole.amin(-1)).square()
        swing_clearance = moving * (1 - stance) * torch.relu(h_req - sole.amin(-1))
        wall_prob = ctx.get("wall_prob")
        if self.requires_wall_prob and wall_prob is None:
            raise ValueError("Enabled cross.swing.wall_contact requires wall_prob from ImpulseWorldModel")
        wall_contact = (
            (1.0 - stance) * wall_prob if wall_prob is not None else torch.zeros_like(stance)
        )
        # Zero-tax double-flight guard during plank crossing across all moving speeds (up to 2.0 m/s):
        # pure (1 - c_L)(1 - c_R) differentiable through frozen WM contact logits (zero -z conflict with swing_clearance).
        flight = (1.0 - contact[:, 0]) * (1.0 - contact[:, 1])
        gait_flight = moving.squeeze(-1).float() * flight

        posture = self.cross["posture"]
        gravity = ctx["rot"][:, 0, 2, :2]
        roll = torch.relu(gravity[:, 1].abs() - math.sin(math.radians(posture["roll_tolerance_deg"])))
        # Relative torso roll rate approximated by base-local roll plus waist joint velocity.
        roll_rate = (state[1][:, :, 0] * state[3]).sum(-1) + state[5][:, self.waist_roll]
        # Center at upright so standing next to a board cannot earn extra return.
        cross_terms = {
            "stance_riser": self.stance_riser_penalty(state, ctx, contact, command).sum(-1),
            "swing_clearance": swing_clearance.sum(-1),
            "wall_contact": wall_contact.sum(-1),
            "gait_flight": gait_flight,
            "foot_collision": collision.sum(-1),
            "obstacle_clearance": clearance.sum(-1),
            "torso_upright": torch.exp(-gravity.square().sum(-1) / posture["upright_std"] ** 2) - 1,
            "torso_roll": roll.square(),
            "torso_roll_rate": roll_rate.square(),
            **self.motion_penalties(state, cmd_speed),
        }

        plank_top_prob = ctx.get("plank_top_prob")
        if self.requires_plank_top and plank_top_prob is None:
            raise ValueError("Enabled land.placement.foothold requires plank_top_prob from ImpulseWorldModel")
        foothold = plank_top_prob if plank_top_prob is not None else torch.zeros_like(stance)
        gaps = sole - surface
        flatness = (
            (gaps - gaps.mean(-1, keepdim=True)).clamp(-self.flatness_clip, self.flatness_clip).square().mean(-1)
        )
        land_terms = {
            "foothold": foothold,
            "edge": stance * hm.query_edge(xy).mean(-1),
            "foot_flatness": torch.minimum(stance, previous.detach()) * flatness,
            "touchdown_velocity": touchdown_velocity(
                contact, previous, pre_vz, self.land["touchdown"]["safe_vz"]
            ),
            "impact": (
                self.impact_penalty(ctx.get("foot_force_peaks")) if self.requires_forces else torch.zeros_like(stance)
            ),
        }
        # ``wall_contact`` is geometrically self-gated by exposed vertical faces (identically 0 on
        # flat ground and above plank top), so it applies in all travel/turning directions without ``cross``.
        cross_gates = {"lin_z": lin_z_gate, "wall_contact": 1.0}
        weighted = {
            k: v * self.weights[k] * cross_gates.get(k, cross) * self.cross_scale for k, v in cross_terms.items()
        }
        # ``foothold`` and ``edge`` are geometrically self-gated (identically 0 on flat ground
        # and wide uniform surfaces), so they trigger directly on positive/negative step edges
        # without being masked by ``land``.
        land_gates = {"foot_flatness": land, "touchdown_velocity": land, "impact": impact_gate[:, None]}
        for key, value in land_terms.items():
            gated = value * land_gates[key] if key in land_gates else value
            weighted[key] = gated.sum(-1) * self.weights[key] * self.land_scale
        raw = {**cross_terms, **{k: v.sum(-1) for k, v in land_terms.items()}}
        metrics = {f"raw/{k}": v for k, v in raw.items()}
        metrics.update({f"reward/{k}": v for k, v in weighted.items()})
        metrics["reward/cross"] = sum(weighted[k] for k in cross_terms)
        metrics["reward/land"] = sum(weighted[k] for k in land_terms)
        metrics.update(
            {
                "gate/cross": cross,
                "gate/impact": impact_gate,
                "gate/lin_z": lin_z_gate,
                "gate/land": land.amax(-1),
                "gate/amp": amp,
            }
        )
        in_cross_flight = (cross > 0.1) & (flight.detach() > 0.5) & moving.squeeze(-1)
        metrics["monitor/cross_flight_rate"] = in_cross_flight.float()
        metrics["monitor/cross_walk_flight_rate"] = (in_cross_flight & (cmd_speed.squeeze(-1) < 1.0)).float()
        return dt * sum(weighted.values()), amp, trace[-1], metrics
