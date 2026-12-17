"""Passive diagnostics for one logging interval of mixed-terrain training."""

import math

import torch


class PlankMonitor:
    def __init__(self):
        self.samples = []
        self.attempts = 0
        self.gated = 0
        self.peak = None

    def observe_update(self, grad_norm: float, gated: float):
        self.attempts += 1
        self.gated += int(gated)
        if math.isfinite(grad_norm):
            self.peak = grad_norm if self.peak is None else max(self.peak, grad_norm)

    @torch.no_grad()
    def observe_gait(self, cmd, amp_ok, noisy, ctx):
        # amp_ok already excludes plank tiles, episode ends, pushes and crossing.
        vx, vy, wz = cmd.unbind(-1)
        walk = amp_ok.bool() & ~noisy & (vx >= 0.5) & (vx <= 1.0) & (vy == 0) & (wz == 0)
        torso = ctx["torso_R"]
        roll = torch.atan2(torso[:, 2, 1], torso[:, 2, 2]).rad2deg()
        foot = ctx["fp"][..., 2].amax(-1) * 1000
        clearance = ctx["sole_min_z"].amax(-1) * 1000
        # Defer filtering to log time to avoid synchronizing CUDA on every step.
        self.samples.append(torch.stack((walk.float(), roll, foot, clearance), -1))

    def report(self):
        metrics = {"pi_updates_window": self.attempts, "gn_gated_count": self.gated, "flat_walk_samples": 0}
        if self.peak is not None:
            metrics["grad_norm_max"] = self.peak
        if self.samples:
            data = torch.cat(self.samples)
            walk = data[data[:, 0].bool()]
            metrics["flat_walk_samples"] = len(walk)
            if len(walk):
                metrics["flat_walk_roll_rms_deg"] = float(walk[:, 1].square().mean().sqrt())
                metrics["flat_walk_foot_p95_mm"], metrics["flat_walk_clearance_p95_mm"] = (
                    walk[:, 2:].quantile(0.95, dim=0).tolist()
                )
        return metrics
