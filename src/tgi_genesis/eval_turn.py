"""Evaluate turning and non-turning commands on the same flat-ground EMA policy."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

from .config import load_config
from .evaluate import _build_mdp, _load_models
from .mdp import bootstrap_footholds, heading_velocity_xy, turn_frame, turn_progress_terms, unflatten_state
from .sim_genesis import GenesisLocoSim

COMMANDS = [(0, 0, sign * rate) for rate in (0.3, 0.6, 0.9, 1.2, 1.8) for sign in (1, -1)] + [
    (0, 0, 0),
    (0.3, 0, 0),
    (0.8, 0, 0),
    (1.2, 0, 0),
    (1.8, 0, 0),
    (-0.8, 0, 0),
    (0, 0.5, 0),
    (0, -0.5, 0),
    (0.8, 0, 0.9),
    (0.8, 0, -0.9),
]
# Keep the original 20 rows in place and exercise full, partial and zero drift gating.
COMMANDS += [(0, 0, sign * rate) for rate in (0.2, 0.4, 0.45) for sign in (1, -1)]


def air_times_ms(force_z: torch.Tensor, dt: float) -> torch.Tensor:
    """Lengths of the two feet's unloaded intervals, including partial ones at the edges."""
    air = (force_z.T < 1).int()
    edges = torch.diff(torch.nn.functional.pad(air, (1, 1)), dim=1)
    return ((edges == -1).nonzero()[:, 1] - (edges == 1).nonzero()[:, 1]).float() * (1000 * dt)


@torch.no_grad()
def evaluate(config, checkpoint: Path, device: torch.device) -> list[dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    policy, fpm, use_fpm = _load_models(ckpt, device)
    targets = torch.tensor(COMMANDS, dtype=torch.float32, device=device)
    sim = GenesisLocoSim(
        len(targets),
        device,
        config.terrain,
        config.simulation,
        config.genesis,
        seed=config.seed,
        episode_seconds=20,
        evaluation=True,
    )
    try:
        mdp = _build_mdp(sim, config, ckpt["config"], device)
        warmup, steps = round(4 / sim.dt), round(8 / sim.dt)
        if mdp.cfg.turn_progress_window > steps:
            raise ValueError("Turn progress window exceeds the evaluation interval")
        fell = torch.zeros(len(targets), dtype=torch.bool, device=device)
        samples = []
        for t in range(warmup + steps):
            state = sim.state()
            cmd = targets * (1 - 0.75 ** (t + 1)) if t < 22 else targets
            obs = mdp.proprio(state, sim.a_prev, cmd, sim.xi(), noise=False)
            fh = fpm(mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(len(cmd), device)
            extra = mdp.perceive(state, mdp.context_pose(state), fh, noise=False, command=cmd)
            action = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10, 10)
            tr = sim.step(action)
            fell |= tr["term"]
            if t >= warmup:
                p, rot, v, w, q, qd = unflatten_state(tr["s1"])
                ctx = mdp.context((p, rot, v, w, q, qd))
                v_xy = heading_velocity_xy(rot, v)
                frame = turn_frame(ctx["rot"], w[:, 2], cmd, v_xy)
                error = (v_xy - cmd[:, :2]).norm(dim=-1)
                samples.append(
                    (
                        frame,
                        p[:, :2],
                        error,
                        tr["f1"][:, :, 2],
                        ctx["fp"][:, :, 2],
                        ctx["fv"][:, :, :2].norm(dim=-1),
                        qd.square().mean(-1),
                    )
                )
        frames, xy, err, fz, foot_z, speed, qd2 = [torch.stack(x).cpu() for x in zip(*samples)]
        terms = turn_progress_terms(frames, mdp.cfg)
        rows = []
        for i, (vx, vy, wz) in enumerate(COMMANDS):
            times = air_times_ms(fz[:, i], sim.dt)
            loaded = fz[:, i] > 50
            valid = terms.valid[:, i]
            slow = terms.drift_valid[:, i]
            drift = terms.mean_xy[slow, i]
            rows.append(
                {
                    "checkpoint": str(checkpoint),
                    "iteration": ckpt["iteration"],
                    "vx": vx,
                    "vy": vy,
                    "wz": wz,
                    "fell": bool(fell[i]),
                    "mean_wz": float(frames[:, i, 2].mean()),
                    "mean_xy_error_m_s": float(err[:, i].mean()),
                    "displacement_m": float((xy[-1, i] - xy[0, i]).norm()),
                    "air_intervals": times.numel(),
                    "median_air_ms": float(times.quantile(0.5)) if times.numel() else None,
                    "peak_foot_z_mm": float(foot_z[:, i].max() * 1000),
                    "loaded_foot_speed_m_s": float(speed[:, i][loaded].mean()) if loaded.any() else None,
                    "joint_speed_rms": float(qd2[:, i].mean().sqrt()),
                    "turn_progress": float(terms.score[valid, i].mean()) if valid.any() else None,
                    "turn_progress_raw": float(terms.raw[valid, i].mean()) if valid.any() else None,
                    "turn_drift_valid_count": int(slow.sum()),
                    "turn_drift_speed": float(terms.speed[slow, i].mean()) if slow.any() else None,
                    "turn_drift_vx": float(drift[:, 0].mean()) if slow.any() else None,
                    "turn_drift_vy_abs": float(drift[:, 1].abs().mean()) if slow.any() else None,
                    "turn_drift_penalty": float(terms.penalty[slow, i].mean()) if slow.any() else None,
                }
            )
        return rows
    finally:
        sim.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_amp.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config, restore_training_config=False)
    torch.set_num_threads(config.num_threads)
    rows = evaluate(config, args.checkpoint, torch.device(args.device))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
