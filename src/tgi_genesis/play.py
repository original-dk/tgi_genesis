"""Interactive keyboard-controlled infinite flat-ground playground for TGI Genesis.

Usage:
    uv run python -m tgi_genesis.play \
        --config config_amp.json \
        --checkpoint runs/instantamp_flat8/last.pt \
        --visual-mjcf ~/readable-mimic/data/g1_description/g1_29dof.xml
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import load_config
from .evaluate import _load_models
from .g1 import (
    ACTION_SCALE,
    CONTROL_DT,
    DECIMATION,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    NUM_JOINTS,
    PHYSICS_DT,
    XI_DIM,
    default_joint_pos_list,
    joint_armature,
    joint_damping,
    joint_effort_limit,
    joint_stiffness,
)
from .heightmap import HeightMap, TerrainFeatures
from .kinematics import G1Kinematics
from .mdp import MDP, RewardConfig, bootstrap_footholds, unflatten_state
from .render_genesis import draw_perception_overlay, studio_vis_options
from .rotations import mat_to_quat

YAW_STEP = 0.3  # rad/s per keypress


@dataclass(frozen=True)
class Board:
    """Single rigid board used for matched, fixed-command trials."""
    front: float = 1.58
    width: float = 0.04
    height: float = 0.06
    half_span: float = 1.6
    offset: float = 0.0

    def heightmap(self, device, res):
        x = torch.arange(round(6 / res) + 1, device=device) * res - 1
        y = torch.arange(round(4 / res) + 1, device=device) * res - 2
        inside = (x >= self.front - 1e-6) & (x <= self.front + self.width + 1e-6)
        heights = (inside[:, None] & (y.abs() <= self.half_span)[None, :]).float() * self.height
        hm = HeightMap(heights, (-1.0, -2.0), res)
        hm.build_support_field()
        hm.build_edge_field()
        return hm


class KeyboardController:
    """Tracks latched target velocities (stepped per keypress), cruise toggle, and reset requests."""

    def __init__(
        self,
        cruise_vx: float = 0.6,
        vx_range: tuple[float, float] = (-2.0, 2.0),
        vy_range: tuple[float, float] = (-0.5, 0.5),
        yaw_range: tuple[float, float] = (-1.0, 1.0),
    ):
        self.cruise_vx = float(cruise_vx)
        self.limits = (
            (float(vx_range[0]), float(vx_range[1])),
            (float(vy_range[0]), float(vy_range[1])),
            (float(yaw_range[0]), float(yaw_range[1])),
        )
        self.show_perception = True
        self.reset_requested = False
        self.target_cmd = np.zeros(3, dtype=np.float32)
        self.cmd = np.zeros(3, dtype=np.float32)

    def nudge(self, axis: int, delta: float) -> None:
        lo, hi = self.limits[axis]
        val = round(float(self.target_cmd[axis]) + float(delta), 2)
        self.target_cmd[axis] = float(np.clip(val, lo, hi))
        if abs(self.target_cmd[axis]) < 1e-4:
            self.target_cmd[axis] = 0.0

    def stop(self) -> None:
        self.target_cmd[:] = 0.0
        self.cmd[:] = 0.0

    def toggle_cruise(self) -> None:
        if abs(float(self.target_cmd[0])) > 1e-4:
            self.target_cmd[0] = 0.0
        else:
            lo, hi = self.limits[0]
            self.target_cmd[0] = float(np.clip(round(self.cruise_vx, 2), lo, hi))

    def toggle_perception(self) -> None:
        self.show_perception = not self.show_perception

    def request_reset(self) -> None:
        self.reset_requested = True

    def step_command(self, alpha: float = 0.25) -> np.ndarray:
        self.cmd = (1.0 - alpha) * self.cmd + alpha * self.target_cmd
        close = np.abs(self.cmd - self.target_cmd) < 0.005
        self.cmd[close] = self.target_cmd[close]
        return self.cmd.copy()


def _register_viewer_keybinds(viewer, ctrl: KeyboardController) -> None:
    from genesis.vis.keybindings import Key, KeyAction, Keybind

    binds = [
        Keybind("play_vx_up", Key.UP, KeyAction.PRESS, callback=ctrl.nudge, args=(0, 0.1)),
        Keybind("play_vx_dn", Key.DOWN, KeyAction.PRESS, callback=ctrl.nudge, args=(0, -0.1)),
        Keybind("play_yaw_l", Key.LEFT, KeyAction.PRESS, callback=ctrl.nudge, args=(2, YAW_STEP)),
        Keybind("play_yaw_r", Key.RIGHT, KeyAction.PRESS, callback=ctrl.nudge, args=(2, -YAW_STEP)),
        Keybind("play_vy_l", Key.Q, KeyAction.PRESS, callback=ctrl.nudge, args=(1, 0.1)),
        Keybind("play_vy_r", Key.E, KeyAction.PRESS, callback=ctrl.nudge, args=(1, -0.1)),
        Keybind("play_vx_fast_up", Key.EQUAL, KeyAction.PRESS, callback=ctrl.nudge, args=(0, 0.5)),
        Keybind("play_vx_fast_dn", Key.MINUS, KeyAction.PRESS, callback=ctrl.nudge, args=(0, -0.5)),
        Keybind("play_vx_fast_up2", Key.BRACKETRIGHT, KeyAction.PRESS, callback=ctrl.nudge, args=(0, 0.5)),
        Keybind("play_vx_fast_dn2", Key.BRACKETLEFT, KeyAction.PRESS, callback=ctrl.nudge, args=(0, -0.5)),
        Keybind("play_stop", Key.SPACE, KeyAction.PRESS, callback=ctrl.stop),
        Keybind("play_reset", Key.R, KeyAction.PRESS, callback=ctrl.request_reset),
        Keybind("play_cruise", Key.C, KeyAction.PRESS, callback=ctrl.toggle_cruise),
        Keybind("play_perception", Key.P, KeyAction.PRESS, callback=ctrl.toggle_perception),
    ]
    viewer.register_keybinds(*binds, overwrite=True)


def _auto_visual_mjcf(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.exists() else None
    candidates = (
        Path("~/readable-mimic/data/g1_description/g1_29dof.xml").expanduser(),
        Path(r"D:\pycharm_project\readable-mimic\data\g1_description\g1_29dof.xml"),
    )
    for c in candidates:
        if c.exists():
            return c
    return None


@torch.no_grad()
def run_play(
    *,
    config_path: str,
    checkpoint_path: str,
    device_str: str | None = None,
    visual_mjcf: str | None = None,
    speed: float = 0.6,
    headless_steps: int = 0,
    board: Board | None = None,
    on_control_step=None,
    on_physics_step=None,
) -> dict[str, float | int]:
    import genesis as gs

    config = load_config(config_path, restore_training_config=False)
    dev_name = device_str or (config.device if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy, fpm, use_fpm = _load_models(ckpt, device)
    saved_cfg = ckpt["config"]

    if not gs._initialized:
        gs.init(backend=gs.cuda if device.type == "cuda" else gs.cpu, logging_level="warning")

    vis = headless_steps <= 0
    vis_mjcf_path = _auto_visual_mjcf(visual_mjcf) if vis else None

    sim_cfg = config.simulation
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=PHYSICS_DT, substeps=1),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            integrator=gs.integrator.approximate_implicitfast,
            friction_cone=gs.friction_cone.pyramidal,
            iterations=int(sim_cfg.get("iterations", 50)),
            tolerance=float(sim_cfg.get("tolerance", 1e-6)),
            ls_iterations=int(sim_cfg.get("ls_iterations", 25)),
            max_contacts=int(sim_cfg.get("nconmax", 128)),
            batch_links_info=True,
            batch_dofs_info=True,
            **config.genesis,
        ),
        viewer_options=gs.options.ViewerOptions(
            res=(1280, 760),
            camera_pos=(-2.4, 2.4, 2.0),
            camera_lookat=(0.0, 0.0, 0.75),
            camera_fov=42,
            refresh_rate=50,
        )
        if vis
        else None,
        vis_options=studio_vis_options() if vis else None,
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        show_viewer=vis,
    )

    try:
        plane = scene.add_entity(
            gs.morphs.Plane(visualization=vis, plane_size=(1e4, 1e4), tile_size=(1.0, 1.0))
        )

        boards = []
        if board is not None:
            boards.append(scene.add_entity(gs.morphs.Box(
                pos=(board.front + board.width / 2, 0.0, board.height / 2),
                size=(board.width, 2 * board.half_span, board.height),
                fixed=True, visualization=vis,
            )))
        use_visual = vis and vis_mjcf_path is not None
        robot = scene.add_entity(
            gs.morphs.MJCF(file=G1_MJCF_PATH, align=False, visualization=vis and not use_visual),
            vis_mode="collision" if (vis and not use_visual) else None,
            surface=gs.surfaces.Default(color=(0.22, 0.52, 0.88, 1.0)) if (vis and not use_visual) else None,
        )
        visual_robot = (
            scene.add_entity(gs.morphs.MJCF(file=str(vis_mjcf_path), align=False, collision=False))
            if use_visual
            else None
        )
        scene.build(n_envs=1, env_spacing=(0.0, 0.0))
        plane.set_friction(1.0)
        for entity in boards:
            entity.set_friction(1.0)

        joint_names = list(G1_JOINT_NAMES)
        joints = [robot.get_joint(n) for n in joint_names]
        dof_idx = [j.dofs_idx_local[0] for j in joints]
        qpos_idx = [j.qs_idx_local[0] for j in joints]
        free_joint = next(j for j in robot.joints if j.type == gs.JOINT_TYPE.FREE)
        base_qpos_idx = free_joint.qs_idx_local

        robot.set_dofs_kp([joint_stiffness(n) for n in joint_names], dof_idx)
        robot.set_dofs_kv([joint_damping(n) for n in joint_names], dof_idx)
        effort = torch.tensor([joint_effort_limit(n) for n in joint_names], device=device)
        robot.set_dofs_force_range(-effort, effort, dof_idx)
        robot.set_dofs_armature([joint_armature(n) for n in joint_names], dof_idx)
        robot.set_friction(1.0)

        default_q = torch.tensor(default_joint_pos_list(joint_names), device=device)
        if visual_robot is not None:
            vis_free = next(j for j in visual_robot.joints if j.type == gs.JOINT_TYPE.FREE)
            vis_base_qpos_idx = vis_free.qs_idx_local
            vis_joint_qpos_idx = [visual_robot.get_joint(n).qs_idx_local[0] for n in joint_names]
            vis_qpos = visual_robot.get_qpos().clone()

        res = float(config.terrain.get("hm_res", 0.04))
        hm = board.heightmap(device, res) if board else HeightMap(torch.zeros((4, 4), device=device), (0., 0.), res)
        kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), joint_names, device)
        lo, hi = kin.soft_joint_limits(0.9)
        action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=device)
        valid_rfields = {f.name for f in fields(RewardConfig)}
        reward_cfg = RewardConfig(**{k: v for k, v in saved_cfg["reward"].items() if k in valid_rfields})
        mdp = MDP(kin, TerrainFeatures(hm, device), default_q, joint_names, lo, hi, action_scale, reward_cfg)

        xi = torch.zeros(1, XI_DIM, device=device)
        xi[:, 0] = 1.0
        a_prev = torch.zeros(1, NUM_JOINTS, device=device)

        def place_robot(x: float = 0.0, y: float = 0.0) -> None:
            nonlocal a_prev
            qpos = robot.get_qpos().clone()
            qpos[:, base_qpos_idx] = torch.cat(
                (
                    torch.tensor([[x, y, 0.78]], device=device, dtype=torch.float32),
                    mat_to_quat(torch.eye(3, device=device).unsqueeze(0)),
                ),
                dim=-1,
            )
            qpos[:, qpos_idx] = default_q.unsqueeze(0)
            robot.set_qpos(qpos, zero_velocity=True)
            robot.control_dofs_position(default_q.unsqueeze(0), dof_idx)
            a_prev.zero_()
            if visual_robot is not None:
                vis_qpos[:, vis_base_qpos_idx] = qpos[:, base_qpos_idx]
                vis_qpos[:, vis_joint_qpos_idx] = qpos[:, qpos_idx]
                visual_robot.set_qpos(vis_qpos, zero_velocity=True)

        place_robot(board.offset if board else 0.0, 0.0)
        cmd_cfg = config.command
        vx_rng = tuple(float(x) for x in cmd_cfg.get("lin_vel_x", (-2.0, 2.0)))
        vy_rng = tuple(float(x) for x in cmd_cfg.get("lin_vel_y", (-0.5, 0.5)))
        yaw_rng = tuple(float(x) for x in cmd_cfg.get("ang_vel_z", (-1.0, 1.0)))
        ctrl = KeyboardController(cruise_vx=speed, vx_range=vx_rng, vy_range=vy_rng, yaw_range=yaw_rng)
        if vis and scene.viewer is not None:
            _register_viewer_keybinds(scene.viewer, ctrl)
            scene.viewer.follow_entity(robot, smoothing=0.15)
            print("\n=== TGI Genesis Infinite Flat Playground (Latched Velocity Control) ===", flush=True)
            print(
                f"  Arrow Up/Down : vx  ±0.10 m/s  [{vx_rng[0]:+.1f}, {vx_rng[1]:+.1f}]  |  "
                f"Arrow Left/Right : yaw ±{YAW_STEP:.2f} rad/s [{yaw_rng[0]:+.1f}, {yaw_rng[1]:+.1f}]",
                flush=True,
            )
            print(
                f"  Q / E         : vy  ±0.10 m/s  [{vy_rng[0]:+.1f}, {vy_rng[1]:+.1f}]  |  "
                "= / - (or ] / [) : vx  ±0.50 m/s",
                flush=True,
            )
            print(
                f"  Space         : Stop (0, 0, 0)              |  C : Toggle Cruise ({speed:+.2f} m/s)  |  R : Reset",
                flush=True,
            )
            print("  P             : Toggle Scan Overlay", flush=True)
            print("=======================================================================\n", flush=True)

        fall_seen = False
        step_count = 0
        last_status_t = 0.0
        last_printed_tgt = np.full(3, np.nan, dtype=np.float32)
        while True:
            if headless_steps > 0:
                if step_count >= headless_steps:
                    break
                ctrl.target_cmd[0] = float(np.clip(speed, vx_rng[0], vx_rng[1]))
            elif scene.viewer is not None and not scene.viewer.is_alive():
                break

            t0 = time.perf_counter()
            if ctrl.reset_requested:
                place_robot(board.offset if board else 0.0, 0.0)
                ctrl.reset_requested = False
                ctrl.stop()

            cmd_np = ctrl.step_command()
            cmd = torch.from_numpy(cmd_np).to(device=device, dtype=torch.float32).unsqueeze(0)

            flat_s = torch.cat(
                (
                    robot.get_pos().clone(),
                    robot.get_quat().clone(),
                    robot.get_vel().clone(),
                    robot.get_ang().clone(),
                    robot.get_dofs_position(dof_idx).clone(),
                    robot.get_dofs_velocity(dof_idx).clone(),
                ),
                dim=-1,
            )
            state = unflatten_state(flat_s)
            ctx = mdp.context(state)
            obs = mdp.proprio(state, a_prev, cmd, xi, noise=False)
            fh = fpm(mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(1, device)
            extra = mdp.perceive(state, ctx, fh, noise=False, command=cmd)
            if on_control_step is not None:
                on_control_step(state, ctx, mdp.terrain.foot_grid)
            action_mj = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)

            robot.control_dofs_position(default_q + action_scale * action_mj, dof_idx)
            for _ in range(DECIMATION):
                scene.step()
                if on_physics_step is not None:
                    on_physics_step(robot, boards)
            a_prev = action_mj.clone()

            if visual_robot is not None:
                vis_qpos[:, vis_base_qpos_idx] = torch.cat((robot.get_pos(), robot.get_quat()), dim=-1)
                vis_qpos[:, vis_joint_qpos_idx] = robot.get_dofs_position(dof_idx)
                visual_robot.set_qpos(vis_qpos, zero_velocity=True)

            if vis and step_count % 2 == 0:
                if ctrl.show_perception:
                    draw_perception_overlay(scene, hm, state[0][0], state[1][0], fh[0])
                else:
                    scene.clear_debug_objects()

            pos_t = robot.get_pos()[0]
            px, py, pz = float(pos_t[0].item()), float(pos_t[1].item()), float(pos_t[2].item())
            fell = float(state[1][0, 2, 2].item()) < math.cos(0.75) or (pz < 0.28)
            fall_seen |= fell
            if fell and headless_steps <= 0:
                place_robot(px, py)
                ctrl.stop()

            step_count += 1
            if vis:
                now = time.perf_counter()
                tgt = ctrl.target_cmd
                if now - last_status_t >= 0.15 or not np.allclose(tgt, last_printed_tgt):
                    print(
                        f"\r[Flat] target=[{tgt[0]:+.2f}, {tgt[1]:+.2f}, {tgt[2]:+.2f}] "
                        f"| cmd=[{cmd_np[0]:+.2f}, {cmd_np[1]:+.2f}, {cmd_np[2]:+.2f}] "
                        f"| pos=({px:+6.2f}, {py:+6.2f}, {pz:4.2f})   ",
                        end="",
                        flush=True,
                    )
                    last_status_t = now
                    last_printed_tgt = tgt.copy()
                dt_rem = CONTROL_DT - (time.perf_counter() - t0)
                if dt_rem > 0:
                    time.sleep(dt_rem)

        pos_final = robot.get_pos()[0].detach().cpu().numpy()
        return {
            "steps": step_count,
            "fell": fall_seen,
            "final_x": round(float(pos_final[0]), 2),
            "final_y": round(float(pos_final[1]), 2),
            "final_z": round(float(pos_final[2]), 2),
        }
    finally:
        if vis:
            print(flush=True)
        scene.destroy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive keyboard play on an unbounded flat plane.")
    parser.add_argument("--config", default="config_amp.json")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (e.g. runs/.../last.pt).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--visual-mjcf", default=None, help="Optional realistic visual G1 MJCF.")
    parser.add_argument("--speed", type=float, default=0.6, help="Preset cruise speed for C toggle (m/s).")
    parser.add_argument("--plank-height", type=float, help="Add one 4 cm wide board of this height (m).")
    parser.add_argument("--zone", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    parser.add_argument("--headless-steps", type=int, default=0, help="Run N steps without GUI (for smoke testing).")
    args = parser.parse_args(argv)
    run_play(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        visual_mjcf=args.visual_mjcf,
        speed=args.speed,
        headless_steps=args.headless_steps,
        board=Board(height=args.plank_height) if args.plank_height else None,
    )


if __name__ == "__main__":
    main()
