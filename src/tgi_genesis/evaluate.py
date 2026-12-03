"""Evaluate a trained TGI checkpoint in Genesis (per-terrain success and fall statistics)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import load_config
from .foot_pred import FootholdPredictor
from .g1 import FOOTHOLD_SCAN_DIM, PROPRIO_DIM
from .heightmap import TerrainFeatures
from .kinematics import G1Kinematics
from .mdp import MDP, RewardConfig, bootstrap_footholds
from .policy import Policy
from .sim_genesis import GenesisLocoSim


@torch.no_grad()
def evaluate_checkpoint(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    num_envs: int = 64,
    num_steps: int = 500,
    device: str | None = None,
) -> dict[str, dict[str, float]]:
    config = load_config(config_path, restore_training_config=False)
    dev = torch.device(device or config.device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    saved_cfg = ckpt["config"]

    sim = GenesisLocoSim(
        num_envs,
        dev,
        config.terrain,
        config.simulation,
        config.genesis,
        seed=config.seed,
        episode_seconds=float(config.episode_seconds),
        evaluation=True,
    )
    hm = sim.heightmap(
        dev,
        field_window=float(config.terrain["field_window"]),
        field_hole=float(config.terrain["field_hole"]),
    )
    kin = G1Kinematics(sim.kin_model, sim.joint_names, dev)
    terrain = TerrainFeatures(hm, dev)
    lo, hi = sim.soft_limits
    reward_cfg = RewardConfig(**saved_cfg["reward"])
    mdp = MDP(kin, terrain, sim.default_q, sim.joint_names, lo, hi, sim.action_scale, reward_cfg)
    sim.term_angle = reward_cfg.term_angle

    policy = Policy(
        obs_dim=PROPRIO_DIM,
        history_length=1,
        hidden_dims=tuple(saved_cfg["policy"]["hidden"]),
        extra_dim=FOOTHOLD_SCAN_DIM,
    ).to(dev)
    policy.load_state_dict(ckpt.get("policy_ema") or ckpt["policy"])
    policy.eval()

    fpm = FootholdPredictor(hidden_dims=tuple(saved_cfg["fpm"]["hidden"])).to(dev)
    fpm.load_state_dict(ckpt["fpm"])
    fpm.eval()
    use_fpm = bool(ckpt.get("fpm_active", True))

    falls = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    for _ in range(num_steps):
        state = sim.state()
        cmd = sim.command()
        obs = mdp.proprio(state, sim.a_prev, cmd, sim.xi(), noise=False)
        fh = fpm(mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(num_envs, dev)
        ctx = mdp.context(state)
        extra = mdp.perceive(state, ctx, fh, noise=False)
        action_mj = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)
        tr = sim.step(action_mj)
        falls |= tr["term"]

    dist = (sim.robot.get_pos()[:, :2] - sim.start_xy).norm(dim=-1)
    cmd_dist = sim.cmd_dist.clamp(min=1e-6)
    dist_ratio = (dist / cmd_dist).clamp(max=1.0)
    success = (~falls) & ((dist_ratio >= 0.7) | (sim.cmd_dist < 1.0))

    results: dict[str, dict[str, float]] = {}
    env_types = sim.col_type[sim.terrain_types]
    for type_idx, name in enumerate(sim.terrain_names):
        mask = env_types == type_idx
        if not mask.any():
            continue
        results[name] = {
            "episodes": int(mask.sum()),
            "success_rate": float(success[mask].float().mean()),
            "fall_rate": float(falls[mask].float().mean()),
            "mean_dist_ratio": float(dist_ratio[mask].mean()),
        }
    results["overall"] = {
        "episodes": num_envs,
        "success_rate": float(success.float().mean()),
        "fall_rate": float(falls.float().mean()),
        "mean_dist_ratio": float(dist_ratio.mean()),
    }
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained TGI Genesis checkpoint.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=500)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    results = evaluate_checkpoint(
        args.config, args.checkpoint, num_envs=args.num_envs, num_steps=args.num_steps, device=args.device
    )
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
