"""Local thin-plank rewards, shared by real steps and time-major imagined trajectories."""

from __future__ import annotations

import math

import torch

from .heightmap import RiserClearance
from .rotations import yaw_mat


def recovery_trace(overlap, initial, dt, duration):
    """Per-foot linear release. A new crossing restarts the timer even within a rollout."""
    time = torch.arange(1, overlap.shape[0] + 1, device=overlap.device)[:, None, None] * (dt / duration)
    last = torch.where(overlap, time, -torch.inf).cummax(dim=0).values
    return torch.maximum(initial - time, 1 - (time - last)).clamp(0, 1)


def touchdown_velocity(contact, previous, pre_vz, safe):
    onset = (contact - previous).detach().clamp_min(0)
    return onset * torch.relu(-pre_vz - safe).square()


def group_scale(group):
    scale = float(group["scale"])
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Reward group scale must be finite and nonnegative")
    return scale if group["enabled"] else 0.0


class PlankRewards:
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
        self.margin = self.cross["approach"]["margin"]
        swing_dist = float(self.cross["swing"]["distance"])
        swing_full = float(self.cross["swing"].get("full_distance", 0.06))
        if swing_dist <= 0 or self.cross["posture"]["upright_std"] <= 0:
            raise ValueError("Swing distance and posture upright_std must be positive")
        if not 0 <= swing_full < swing_dist:
            raise ValueError("Swing full_distance must satisfy 0 <= full_distance < distance")
        if self.margin <= 0 or self.gates["recovery_seconds"] <= 0:
            raise ValueError("Stance margin and gate recovery duration must be positive")
        if not 0 <= self.gates["cross_amp"] <= self.gates["approach_amp"] <= 1:
            raise ValueError("Invalid AMP gate bounds")
        if not 0 <= self.gates["recovery_amp"] <= 1:
            raise ValueError("Invalid recovery AMP gate")
        self.riser = RiserClearance(self.terrain.hm, 0.10, 0.04, self.margin)
        self.weights = {
            "stance_riser": 0.0,
            "swing_clearance": 0.0,
            "foot_collision": 0.0,
            "obstacle_clearance": 0.0,
            "torso_upright": 0.0,
            "torso_roll": 0.0,
            "torso_roll_rate": 0.0,
            "foothold": 0.0,
            "edge": 0.0,
            "foot_flatness": 0.0,
            "touchdown_velocity": 0.0,
        }
        for group, sections in (
            (self.cross, ("approach", "swing", "posture")),
            (self.land, ("placement", "support", "touchdown")),
        ):
            for section in sections:
                spec = group[section]
                for key, weight in spec["weights"].items():
                    self.weights[key] = weight if spec["enabled"] else 0.0

    def stance_riser_penalty(self, state, ctx, contact, command):
        cmd = command[..., :2].detach()
        speed = cmd.norm(dim=-1, keepdim=True)
        yaw = yaw_mat(state[1].detach())[..., :2, :2]
        travel = (yaw @ (cmd / speed.clamp_min(1e-4)).unsqueeze(-1)).squeeze(-1)
        xy = ctx["fp"][..., :2]
        gap = self.riser(
            xy, self.terrain._yaw2(ctx["rot"][..., 1:3, :, :]), travel.unsqueeze(-2).expand_as(xy)
        )
        return (speed > 0.05) * contact.detach() * torch.relu(1 - gap / self.margin).square()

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
        with torch.no_grad():
            pts, _, _ = mdp._corridor_points(state, ctx, None, command)
            ahead = hm.query_nearest(pts).amax(-1)
            distance = torch.where(ahead > 0.025, self.dist, 1.0).amin(-1)
            under = nodes.amax(-1)
            overlap = under > 0.025
            trace = recovery_trace(
                overlap.view(-1, *initial.shape), initial, dt, self.gates["recovery_seconds"]
            )
            land = trace.flatten(0, 1)
            near = ((0.60 - distance) / 0.40).clamp(0, 1)
            crossing = torch.maximum(((0.20 - distance) / 0.16).clamp(0, 1), overlap.float())
            near = torch.maximum(near, crossing)
            cross = torch.maximum(near, land).amax(-1)
            reduction = near * (1 - self.gates["approach_amp"])
            reduction += crossing * (self.gates["approach_amp"] - self.gates["cross_amp"])
            amp = 1 - torch.maximum(reduction, land * (1 - self.gates["recovery_amp"])).amax(-1)

        swing = self.cross["swing"]
        d_pre = float(swing["distance"])
        d_full = float(swing.get("full_distance", 0.06))
        stance = contact.detach()
        speed = ctx["fv"][..., :2].detach().norm(dim=-1)
        # Keep a clearance gradient when a swinging foot stalls against the face.
        stalled = (distance < 0.14) & (sole.amin(-1).detach() > 0.02) & (speed < 0.15)
        fallback = command[:, :2].detach().norm(dim=-1, keepdim=True).clamp(max=0.6)
        speed = torch.where(stalled, torch.maximum(speed, fallback), speed)
        moving = command[:, :2].norm(dim=-1, keepdim=True) > 0.05
        approach = (1 - distance.clamp_min(0) / d_pre).clamp_min(0)
        gap = torch.relu(ahead.amax(-1) + swing["margin"] - sole.amin(-1))
        collision = moving * approach * speed.clamp(max=2.0) * gap
        clearance = overlap * (1 - stance) * torch.relu(under + swing["margin"] - sole.amin(-1)).square()
        # Sloped swing-foot clearance envelope: ramps smoothly from 0 at d_pre to h+margin at d_full/overlap.
        with torch.no_grad():
            in_window = (self.dist <= d_pre + 1e-6) & (ahead > 0.025)
            h_front = torch.where(in_window, ahead, torch.zeros_like(ahead)).amax(-1)
            ramp = ((d_pre - distance) / max(d_pre - d_full, 1e-4)).clamp(0.0, 1.0)
            h_req_front = (h_front > 0.025).float() * ramp * (h_front + swing["margin"])
            h_req_over = overlap.float() * (under + swing["margin"])
            h_req = torch.maximum(h_req_front, h_req_over)
        swing_clearance = moving * (1 - stance) * torch.relu(h_req - sole.amin(-1))

        posture = self.cross["posture"]
        gravity = ctx["rot"][:, 0, 2, :2]
        roll = torch.relu(gravity[:, 1].abs() - math.sin(math.radians(posture["roll_tolerance_deg"])))
        # Relative torso roll rate approximated by base-local roll plus waist joint velocity.
        roll_rate = (state[1][:, :, 0] * state[3]).sum(-1) + state[5][:, self.waist_roll]
        # Center at upright so standing next to a board cannot earn extra return.
        cross_terms = {
            "stance_riser": self.stance_riser_penalty(state, ctx, contact, command).sum(-1),
            "swing_clearance": swing_clearance.sum(-1),
            "foot_collision": collision.sum(-1),
            "obstacle_clearance": clearance.sum(-1),
            "torso_upright": torch.exp(-gravity.square().sum(-1) / posture["upright_std"] ** 2) - 1,
            "torso_roll": roll.square(),
            "torso_roll_rate": roll_rate.square(),
        }

        relative = surface - surface[..., g.shape[0] // 2, None]
        unsupported = torch.sigmoid((relative.abs() - 0.03) / 0.01).mean(-1)
        gaps = sole - surface
        flatness = (gaps - gaps.mean(-1, keepdim=True)).clamp(-0.05, 0.05).square().mean(-1)
        land_terms = {
            "foothold": stance * (unsupported - torch.sigmoid(surface.new_tensor(-3.0))),
            "edge": stance * hm.query_edge(xy).mean(-1),
            "foot_flatness": torch.minimum(stance, previous.detach()) * flatness,
            "touchdown_velocity": touchdown_velocity(
                contact, previous, pre_vz, self.land["touchdown"]["safe_vz"]
            ),
        }
        weighted = {k: v * self.weights[k] * cross * self.cross_scale for k, v in cross_terms.items()}
        weighted.update(
            {k: (v * land).sum(-1) * self.weights[k] * self.land_scale for k, v in land_terms.items()}
        )
        raw = {**cross_terms, **{k: v.sum(-1) for k, v in land_terms.items()}}
        metrics = {f"raw/{k}": v for k, v in raw.items()}
        metrics.update({f"reward/{k}": v for k, v in weighted.items()})
        metrics["reward/cross"] = sum(weighted[k] for k in cross_terms)
        metrics["reward/land"] = sum(weighted[k] for k in land_terms)
        metrics.update({"gate/cross": cross, "gate/land": land.amax(-1), "gate/amp": amp})
        return dt * sum(weighted.values()), amp, trace[-1], metrics
