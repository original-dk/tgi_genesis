"""Evaluate a trained TGI checkpoint in Genesis: per-terrain metrics and optional MP4 video rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import load_config
from .foot_pred import FootholdPredictor
from .g1 import EXTRA_OBS_DIM, PROPRIO_DIM
from .heightmap import TerrainFeatures
from .kinematics import G1Kinematics
from .mdp import MDP, CommandConfig, RewardConfig, bootstrap_footholds
from .policy import Policy
from .render_genesis import GenesisVideoWriter
from .sim_genesis import GenesisLocoSim
from .terrain_gen import generate_single_terrain


def _load_models(ckpt: dict, device: torch.device) -> tuple[Policy, FootholdPredictor, bool]:
    saved_cfg = ckpt["config"]
    pi_sd = ckpt.get("policy_ema") or ckpt["policy"]
    policy = Policy(
        obs_dim=PROPRIO_DIM,
        history_length=1,
        hidden_dims=tuple(saved_cfg["policy"]["hidden"]),
        extra_dim=EXTRA_OBS_DIM,
    ).to(device)
    policy.load_state_dict(pi_sd)
    policy.eval()

    fpm = FootholdPredictor(hidden_dims=tuple(saved_cfg["fpm"]["hidden"])).to(device)
    fpm.load_state_dict(ckpt["fpm"])
    fpm.eval()
    use_fpm = bool(ckpt.get("fpm_active", True))
    return policy, fpm, use_fpm


def _build_mdp(sim: GenesisLocoSim, config, saved_cfg: dict, device: torch.device) -> MDP:
    hm = sim.heightmap(
        device,
        field_window=float(config.terrain["field_window"]),
        field_hole=float(config.terrain["field_hole"]),
    )
    kin = G1Kinematics(sim.kin_model, sim.joint_names, device)
    terrain = TerrainFeatures(hm, device)
    lo, hi = sim.soft_limits
    reward_cfg = RewardConfig(**saved_cfg["reward"])
    mdp = MDP(kin, terrain, sim.default_q, sim.joint_names, lo, hi, sim.action_scale, reward_cfg)
    sim.term_angle = reward_cfg.term_angle
    sim.term_height = reward_cfg.term_height
    return mdp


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
        command_cfg=CommandConfig(**config.command),
        seed=config.seed,
        episode_seconds=float(config.episode_seconds),
        evaluation=True,
    )
    try:
        mdp = _build_mdp(sim, config, saved_cfg, dev)
        policy, fpm, use_fpm = _load_models(ckpt, dev)

        falls = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        lin_err_sum = torch.zeros(num_envs, device=dev)
        active = torch.ones_like(falls)
        steps = torch.zeros_like(lin_err_sum)
        start = sim.robot.get_pos()[:, :2].clone()
        distance = torch.zeros_like(steps)
        for _ in range(num_steps):
            state = sim.state()
            cmd = sim.command()
            obs = mdp.proprio(state, sim.a_prev, cmd, sim.xi(), noise=False)
            fh = fpm(mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(num_envs, dev)
            ctx = mdp.context(state)
            extra = mdp.perceive(state, ctx, fh, noise=False, command=cmd)
            action_mj = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)
            tr = sim.step(action_mj)
            falls |= active & tr["term"]
            v_yaw = (state[1][:, :2, :2].transpose(-1, -2) @ state[2][:, :2, None]).squeeze(-1)
            lin_err_sum += torch.where(active, (v_yaw - cmd[:, :2]).norm(dim=-1), 0.0)
            steps += active
            distance = torch.where(active, (tr["s1"][:, :2] - start).norm(dim=-1), distance)
            active &= ~tr["done"]
            if not active.any():
                break

        results = {}
        for name, mask in (("flat", ~sim.plank), ("thin_hurdles", sim.plank)):
            if mask.any():
                results[name] = {
                    "episodes": int(mask.sum()),
                    "fall_rate": float(falls[mask].float().mean()),
                    "mean_vel_err": float((lin_err_sum[mask] / steps[mask].clamp_min(1)).mean()),
                    "mean_distance": float(distance[mask].mean()),
                }
        return results
    finally:
        sim.destroy()


@torch.no_grad()
def render_videos(
    config_path: str | Path,
    checkpoint_path: str | Path,
    video_dir: str | Path,
    *,
    terrains: list[str],
    level: int = 2,
    duration: float = 10.0,
    cmd_vel: tuple[float, float, float] = (0.6, 0.0, 0.0),
    resolution: tuple[int, int] = (960, 720),
    device: str | None = None,
    visual_mjcf: str | None = None,
) -> dict[str, dict[str, float | str | bool]]:
    """Render 50 FPS MP4 rollout videos on single-tile terrains using Genesis native camera."""
    config = load_config(config_path, restore_training_config=False)
    dev = torch.device(device or config.device)
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    saved_cfg = ckpt["config"]
    policy, fpm, use_fpm = _load_models(ckpt, dev)

    num_rows = int(config.terrain.get("num_rows", 10))
    difficulty = (max(0, min(level, num_rows - 1)) + 0.5) / max(num_rows, 1)
    fps = round(1.0 / float(config.simulation["control_dt"]))
    num_steps = max(1, round(duration * fps))
    out_dir = Path(video_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd_tensor = torch.tensor([cmd_vel], dtype=torch.float32, device=dev)

    summary: dict[str, dict[str, float | str | bool]] = {}
    for terrain_name in terrains:
        grid = generate_single_terrain(
            terrain_name,
            difficulty=difficulty,
            size=tuple(config.terrain.get("size", (8.0, 8.0))),
            border_width=2.0,
            hm_res=float(config.terrain.get("hm_res", 0.04)),
            seed=config.seed,
            hurdle_max_h=float(config.terrain.get("hurdle_max_h", 0.12)),
            phys_res=config.terrain.get("phys_res"),
        )
        sim = GenesisLocoSim(
            1,
            dev,
            config.terrain,
            config.simulation,
            config.genesis,
            seed=config.seed,
            episode_seconds=max(duration + 1.0, float(config.episode_seconds)),
            evaluation=True,
            terrain_grid=grid,
            render_resolution=resolution,
            visual_mjcf=visual_mjcf,
        )
        try:
            mdp = _build_mdp(sim, config, saved_cfg, dev)
            sim._cmd_state[:, :3] = cmd_tensor
            sim._cmd_state[:, 3:7] = 0.0
            sim._cmd_state[:, 7] = 1e6
            sim.vel_command_b.copy_(cmd_tensor)
            start_xy = sim.robot.get_pos()[0, :2].clone()

            mp4_path = out_dir / f"{terrain_name}_lvl{level}.mp4"
            fell = False
            with GenesisVideoWriter(mp4_path, fps=fps, resolution=resolution) as writer:
                for _ in range(num_steps):
                    sim.vel_command_b.copy_(cmd_tensor)
                    state = sim.state()
                    obs = mdp.proprio(state, sim.a_prev, cmd_tensor, sim.xi(), noise=False)
                    fh = fpm(mdp.system_state(state, cmd_tensor)) if use_fpm else bootstrap_footholds(1, dev)
                    ctx = mdp.context(state)
                    extra = mdp.perceive(state, ctx, fh, noise=False, command=cmd_tensor)
                    action_mj = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)
                    tr = sim.step(action_mj)
                    if bool(tr["term"][0]):
                        fell = True
                    writer.append_data(sim.render_frame(0))

            dist = float((sim.robot.get_pos()[0, :2] - start_xy).norm())
            summary[terrain_name] = {
                "video": str(mp4_path),
                "level": level,
                "distance_m": round(dist, 3),
                "fell": fell,
            }
            print(f"Saved video: {mp4_path} (dist={dist:.2f} m, fell={fell})", flush=True)
        finally:
            sim.destroy()
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained TGI Genesis checkpoint.")
    parser.add_argument("--config", default="config_amp.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=500)
    parser.add_argument("--device", default=None)
    parser.add_argument("--video-dir", default=None, help="If set, render 50 FPS MP4 videos to this directory.")
    parser.add_argument(
        "--terrains",
        default="flat",
        help="Comma-separated terrain names to render when --video-dir is set.",
    )
    parser.add_argument("--level", type=int, default=2, help="Difficulty level (0..9) for video rendering.")
    parser.add_argument("--duration", type=float, default=10.0, help="Video duration in seconds.")
    parser.add_argument("--cmd-vx", type=float, default=0.6, help="Forward velocity command (m/s) for video.")
    parser.add_argument("--cmd-vy", type=float, default=0.0, help="Lateral velocity command (m/s) for video.")
    parser.add_argument("--cmd-yaw", type=float, default=0.0, help="Yaw rate command (rad/s) for video.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--visual-mjcf",
        default=None,
        help="Optional G1 MJCF with visual STL meshes for realistic robot rendering (physics unchanged).",
    )
    args = parser.parse_args(argv)

    if args.video_dir:
        terrain_list = [t.strip() for t in args.terrains.split(",") if t.strip()]
        results = render_videos(
            args.config,
            args.checkpoint,
            args.video_dir,
            terrains=terrain_list,
            level=args.level,
            duration=args.duration,
            cmd_vel=(args.cmd_vx, args.cmd_vy, args.cmd_yaw),
            resolution=(args.width, args.height),
            device=args.device,
            visual_mjcf=args.visual_mjcf,
        )
    else:
        results = evaluate_checkpoint(
            args.config,
            args.checkpoint,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            device=args.device,
        )
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
