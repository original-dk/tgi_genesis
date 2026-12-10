"""Dedicated stair diagnostic evaluation: heightfield stairs vs exact rigid-box stairs (+ blind ablation).

Separates heightfield triangle-edge collision artifacts from RL foot-clearance / foothold-placement issues
by testing the exact same staircase geometry as both ``gs.morphs.Terrain`` (heightfield) and exact
``gs.morphs.Box`` rigid steps, while logging stall counts, edge-contact share, and swing clearance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import load_config
from .evaluate import _load_models
from .g1 import (
    ACTION_SCALE,
    CONTACT_BODIES,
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
from .render_genesis import (
    GenesisVideoWriter,
    SmoothFollowCamera,
    build_terrain_texture,
    demo_box_surface,
    draw_perception_overlay,
    studio_vis_options,
)
from .rotations import mat_to_quat


def _stair_params(level: int, num_rows: int = 10) -> tuple[float, float]:
    diff = (max(0, min(level, num_rows - 1)) + 0.5) / max(num_rows, 1)
    step_height = 0.10 + diff * (0.25 - 0.10)
    step_width = 0.25 + diff * (0.30 - 0.25)
    return step_height, step_width


def _straight_stairs_boxes(
    step_height: float,
    step_width: float,
    *,
    num_steps: int = 10,
    descending: bool = False,
    width_y: float = 4.0,
    start_len: float = 2.0,
    end_len: float = 3.0,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, float]:
    """Return list of ((cx, cy, cz), (sx, sy, sz)) boxes, start surface z, and total x span."""
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    start_z = num_steps * step_height if descending else 0.0
    base_floor = -1.0

    def add_block(x0: float, x1: float, top_z: float) -> None:
        sz = max(top_z - base_floor, 0.1)
        boxes.append((((x0 + x1) * 0.5, 0.0, base_floor + sz * 0.5), (x1 - x0, width_y, sz)))

    # Start platform centered around x=0: [-start_len/2, +start_len/2]
    x_cursor = start_len * 0.5
    add_block(-start_len * 0.5, x_cursor, start_z)

    for i in range(1, num_steps + 1):
        z_i = start_z - i * step_height if descending else i * step_height
        add_block(x_cursor, x_cursor + step_width, z_i)
        x_cursor += step_width

    end_z = 0.0 if descending else num_steps * step_height
    add_block(x_cursor, x_cursor + end_len, end_z)
    return boxes, start_z, x_cursor + end_len


def _rasterize_boxes_to_heightfield(
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    res: float = 0.04,
) -> tuple[np.ndarray, tuple[float, float]]:
    nx = round((x_range[1] - x_range[0]) / res) + 1
    ny = round((y_range[1] - y_range[0]) / res) + 1
    xs = x_range[0] + np.arange(nx, dtype=np.float32) * res
    ys = y_range[0] + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    heights = np.full((nx, ny), -1.0, dtype=np.float32)
    for (cx, cy, cz), (sx, sy, sz) in boxes:
        top_z = cz + sz * 0.5
        inside = (np.abs(xx - cx) <= sx * 0.5 + 1e-6) & (np.abs(yy - cy) <= sy * 0.5 + 1e-6)
        heights = np.where(inside, np.maximum(heights, top_z), heights)
    return heights, (float(x_range[0]), float(y_range[0]))


@torch.no_grad()
def run_stair_trial(
    *,
    config,
    saved_cfg: dict,
    policy,
    fpm,
    use_fpm: bool,
    device: torch.device,
    mode: str,
    descending: bool,
    level: int,
    duration: float,
    cmd_vx: float,
    step_height_override: float | None = None,
    step_width_override: float | None = None,
    num_steps_stair: int = 10,
    blind: bool = False,
    video_path: Path | None = None,
    visual_mjcf: str | None = None,
    resolution: tuple[int, int] = (960, 720),
) -> dict[str, float | int | bool | str]:
    """Run one diagnostic trial on straight stairs using either ``heightfield`` or ``box`` physics."""
    import genesis as gs

    if not gs._initialized:
        gs.init(backend=gs.cuda if device.type == "cuda" else gs.cpu, logging_level="warning")

    num_rows = int(config.terrain.get("num_rows", 10))
    res = float(config.terrain.get("hm_res", 0.04))
    step_h, step_w = _stair_params(level, num_rows=num_rows)
    if step_height_override is not None:
        step_h = float(step_height_override)
    if step_width_override is not None:
        step_w = float(step_width_override)
    boxes, start_z, x_max = _straight_stairs_boxes(
        step_h, step_w, num_steps=num_steps_stair, descending=descending
    )
    x_range = (-2.0, x_max + 1.0)
    y_range = (-2.5, 2.5)
    heights_np, origin_xy = _rasterize_boxes_to_heightfield(boxes, x_range=x_range, y_range=y_range, res=res)

    sim_cfg = config.simulation
    vis = video_path is not None
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=PHYSICS_DT, substeps=1),
        rigid_options=gs.options.RigidOptions(
            constraint_solver=gs.constraint_solver.Newton,
            integrator=gs.integrator.approximate_implicitfast,
            friction_cone=gs.friction_cone.pyramidal,
            iterations=int(sim_cfg.get("iterations", 100)),
            tolerance=float(sim_cfg.get("tolerance", 1e-6)),
            ls_iterations=int(sim_cfg.get("ls_iterations", 50)),
            max_contacts=int(sim_cfg.get("nconmax", 128)),
            batch_links_info=True,
            batch_dofs_info=True,
            **config.genesis,
        ),
        vis_options=studio_vis_options() if vis else None,
        profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        show_viewer=False,
    )

    try:
        if mode == "heightfield":
            terrain_surface = None
            if vis:
                tex = build_terrain_texture(heights_np, np.zeros_like(heights_np), res)
                terrain_surface = gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ImageTexture(image_array=tex),
                    roughness=0.85,
                )
            terrain_entity = scene.add_entity(
                gs.morphs.Terrain(
                    height_field=heights_np,
                    horizontal_scale=res,
                    vertical_scale=1.0,
                    uv_scale=1.0,
                    pos=(origin_xy[0], origin_xy[1], 0.0),
                    visualization=vis,
                ),
                material=gs.materials.Rigid(
                    sdf_min_res=16, sdf_max_res=16, sdf_cell_size=10.0, needs_coup=False
                ),
                surface=terrain_surface,
            )
            import trimesh

            for geom in terrain_entity.geoms:
                mesh = geom.desc.mesh
                if "sdf_mesh" in mesh._metadata:
                    verts = mesh.verts.view(np.ndarray)
                    lo, hi = verts.min(axis=0), verts.max(axis=0)
                    mesh._metadata["sdf_mesh"] = trimesh.creation.box(
                        extents=np.maximum(hi - lo, 1e-2),
                        transform=trimesh.transformations.translation_matrix(0.5 * (lo + hi)),
                    )
        elif mode == "box":
            for i, (pos, size) in enumerate(boxes):
                scene.add_entity(
                    gs.morphs.Box(
                        pos=pos,
                        size=size,
                        fixed=True,
                        batch_fixed_verts=False,
                        visualization=vis,
                    ),
                    surface=demo_box_surface(i) if vis else None,
                )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        use_visual = vis and visual_mjcf is not None
        robot = scene.add_entity(
            gs.morphs.MJCF(file=G1_MJCF_PATH, align=False, visualization=vis and not use_visual),
            vis_mode="collision" if (vis and not use_visual) else None,
            surface=gs.surfaces.Default(color=(0.22, 0.52, 0.88, 1.0)) if (vis and not use_visual) else None,
        )
        visual_robot = (
            scene.add_entity(gs.morphs.MJCF(file=str(Path(visual_mjcf).expanduser()), align=False, collision=False))
            if use_visual
            else None
        )
        camera = (
            scene.add_camera(
                res=resolution,
                pos=(-2.1, 2.3, start_z + 1.8),
                lookat=(0.0, 0.0, start_z + 0.7),
                fov=38,
                GUI=False,
                debug=True,
            )
            if vis
            else None
        )
        follow_cam = SmoothFollowCamera(camera) if camera is not None else None
        scene.build(n_envs=1, env_spacing=(0.0, 0.0))

        joint_names = list(G1_JOINT_NAMES)
        joints = [robot.get_joint(n) for n in joint_names]
        dof_idx = [j.dofs_idx_local[0] for j in joints]
        qpos_idx = [j.qs_idx_local[0] for j in joints]
        free_joint = next(j for j in robot.joints if j.type == gs.JOINT_TYPE.FREE)
        base_qpos_idx = free_joint.qs_idx_local
        foot_link_idx = [robot.get_link(n).idx_local for n in CONTACT_BODIES]

        robot.set_dofs_kp([joint_stiffness(n) for n in joint_names], dof_idx)
        robot.set_dofs_kv([joint_damping(n) for n in joint_names], dof_idx)
        effort = torch.tensor([joint_effort_limit(n) for n in joint_names], device=device)
        robot.set_dofs_force_range(-effort, effort, dof_idx)
        robot.set_dofs_armature([joint_armature(n) for n in joint_names], dof_idx)
        robot.set_friction(1.0)

        default_q = torch.tensor(default_joint_pos_list(joint_names), device=device)
        qpos = robot.get_qpos().clone()
        qpos[:, base_qpos_idx] = torch.cat(
            (torch.tensor([[0.0, 0.0, start_z + 0.78]], device=device), mat_to_quat(torch.eye(3, device=device).unsqueeze(0))),
            dim=-1,
        )
        qpos[:, qpos_idx] = default_q.unsqueeze(0)
        robot.set_qpos(qpos, zero_velocity=True)
        robot.control_dofs_position(default_q.unsqueeze(0), dof_idx)

        if visual_robot is not None:
            vis_free = next(j for j in visual_robot.joints if j.type == gs.JOINT_TYPE.FREE)
            vis_base_qpos_idx = vis_free.qs_idx_local
            vis_joint_qpos_idx = [visual_robot.get_joint(n).qs_idx_local[0] for n in joint_names]
            vis_qpos = visual_robot.get_qpos().clone()

        from .g1 import EXTRA_OBS_DIM, TERRAIN_NAME_TO_ID

        stair_tid = TERRAIN_NAME_TO_ID["pyramid_stairs_inv" if descending else "pyramid_stairs"]
        tid_t = torch.full(heights_np.shape, stair_tid, dtype=torch.long, device=device)
        # Heightmap for perception & diagnostics (blind mode flattens perceived heightmap to start_z)
        hm_true = HeightMap(torch.from_numpy(heights_np).to(device), origin_xy, res, terrain_id=tid_t)
        hm_true.build_support_field(
            window=float(config.terrain["field_window"]), hole_depth=float(config.terrain["field_hole"])
        )
        hm_true.build_edge_field()

        if blind:
            flat_h = torch.full_like(hm_true.h, float(start_z))
            hm_policy = HeightMap(flat_h, origin_xy, res)
            hm_policy.build_support_field(
                window=float(config.terrain["field_window"]), hole_depth=float(config.terrain["field_hole"])
            )
            hm_policy.build_edge_field()
        else:
            hm_policy = hm_true

        kin_model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
        kin = G1Kinematics(kin_model, joint_names, device)
        lo, hi = kin.soft_joint_limits(0.9)
        action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=device)
        reward_cfg = RewardConfig(**saved_cfg["reward"])
        use_terrain_id = policy.extra_dim > EXTRA_OBS_DIM or bool(saved_cfg.get("policy", {}).get("terrain_id", False))
        mdp_policy = MDP(
            kin,
            TerrainFeatures(hm_policy, device, use_terrain_id=use_terrain_id),
            default_q,
            joint_names,
            lo,
            hi,
            action_scale,
            reward_cfg,
        )
        mdp_diag = MDP(kin, TerrainFeatures(hm_true, device), default_q, joint_names, lo, hi, action_scale, reward_cfg)

        xi = torch.zeros(1, XI_DIM, device=device)
        xi[:, 0] = 1.0
        a_prev = torch.zeros(1, NUM_JOINTS, device=device)
        cmd = torch.tensor([[cmd_vx, 0.0, 0.0]], dtype=torch.float32, device=device)

        fps = round(1.0 / CONTROL_DT)
        num_steps = max(1, round(duration * fps))
        fell = False
        fall_step = num_steps
        stall_steps = 0
        edge_hits = 0
        stair_steps = 0
        swing_clearances: list[float] = []
        peak_forces: list[float] = []
        last_alive_pos = torch.tensor([0.0, 0.0, start_z + 0.78], device=device)

        writer = GenesisVideoWriter(video_path, fps=fps, resolution=resolution) if video_path is not None else None
        if writer is not None:
            writer.__enter__()
        try:
            for step in range(num_steps):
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
                obs = mdp_policy.proprio(state, a_prev, cmd, xi, noise=False)
                fh = fpm(mdp_policy.system_state(state, cmd)) if use_fpm else bootstrap_footholds(1, device)
                ctx_p = mdp_policy.context(state)
                extra = mdp_policy.perceive(state, ctx_p, fh, noise=False, command=cmd)
                action_mj = mdp_policy.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)

                target = default_q + action_scale * action_mj
                robot.control_dofs_position(target, dof_idx)
                force_acc = torch.zeros(1, 2, 3, device=device)
                for _ in range(DECIMATION):
                    scene.step()
                    force_acc += robot.get_links_net_contact_force()[:, foot_link_idx, :]
                foot_f = force_acc / float(DECIMATION)
                contact = (foot_f.norm(dim=-1) > 1.0)[0]
                a_prev = action_mj.clone()

                # Diagnostics against true stair geometry
                pos = robot.get_pos()[0]
                vel = robot.get_vel()[0]
                rot = unflatten_state(
                    torch.cat((pos.unsqueeze(0), robot.get_quat(), vel.unsqueeze(0), robot.get_ang(),
                               robot.get_dofs_position(dof_idx), robot.get_dofs_velocity(dof_idx)), dim=-1)
                )[1][0]
                if not fell:
                    if float(rot[2, 2]) < math.cos(reward_cfg.term_angle):
                        fell = True
                        fall_step = step
                    else:
                        last_alive_pos = pos.clone()
                        ctx_d = mdp_diag.context(state)
                        peak_forces.append(float(foot_f.norm(dim=-1).max()))
                        if float(pos[0]) >= 0.8:
                            stair_steps += 1
                            if float(vel[0]) < 0.05 and cmd_vx > 0.3:
                                stall_steps += 1
                            if bool(((ctx_d["edge"][0] > 0.25) & contact).any()):
                                edge_hits += 1
                            swing = ~contact
                            if bool(swing.any()):
                                swing_clearances.append(float(ctx_d["gap_min"][0][swing].min()) * 100.0)

                if writer is not None and camera is not None:
                    if visual_robot is not None:
                        vis_qpos[:, vis_base_qpos_idx] = torch.cat((robot.get_pos(), robot.get_quat()), dim=-1)
                        vis_qpos[:, vis_joint_qpos_idx] = robot.get_dofs_position(dof_idx)
                        visual_robot.set_qpos(vis_qpos, zero_velocity=True)
                    draw_perception_overlay(scene, hm_policy, pos, rot, fh[0])
                    follow_cam.update(robot.get_pos()[0].detach().cpu().numpy())
                    rgb, _, _, _ = camera.render(rgb=True, force_render=True)
                    writer.append_data(np.asarray(rgb, dtype=np.uint8).reshape(resolution[1], resolution[0], 3))
        finally:
            if writer is not None:
                writer.__exit__(None, None, None)

        p5_clear = float(np.percentile(swing_clearances, 5)) if swing_clearances else 0.0
        return {
            "mode": f"{mode}_blind" if blind else mode,
            "direction": "down" if descending else "up",
            "level": level,
            "step_height_cm": round(step_h * 100.0, 2),
            "step_width_cm": round(step_w * 100.0, 2),
            "fell": fell,
            "survived_s": round(fall_step * CONTROL_DT, 2),
            "distance_m": round(float(last_alive_pos[0]), 3),
            "height_change_m": round(float(last_alive_pos[2] - (start_z + 0.78)), 3),
            "stall_steps": stall_steps,
            "edge_contact_rate": round(edge_hits / max(stair_steps, 1), 3),
            "swing_clearance_p5_cm": round(p5_clear, 2),
            "mean_peak_force_n": round(float(np.mean(peak_forces)) if peak_forces else 0.0, 1),
        }
    finally:
        scene.destroy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stair diagnostic: heightfield vs exact Box stairs (+ blind ablation).")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--levels", default="2,4,6", help="Comma-separated difficulty levels (0..9).")
    parser.add_argument("--step-height", type=float, default=None, help="Override step rise in meters (e.g. 0.20).")
    parser.add_argument("--step-width", type=float, default=None, help="Override step tread width in meters (e.g. 0.35).")
    parser.add_argument("--num-steps", type=int, default=10, help="Number of stairs in the staircase.")
    parser.add_argument("--directions", default="up,down", help="Comma-separated directions: up,down.")
    parser.add_argument("--modes", default="heightfield,box,box_blind", help="Modes: heightfield,box,box_blind.")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--cmd-vx", type=float, default=0.6)
    parser.add_argument("--device", default=None)
    parser.add_argument("--video-dir", default=None, help="Optional directory to save comparison MP4 videos.")
    parser.add_argument("--visual-mjcf", default=None, help="Optional visual G1 MJCF for realistic video rendering.")
    args = parser.parse_args(argv)

    config = load_config(args.config, restore_training_config=False)
    dev = torch.device(args.device or config.device)
    ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    policy, fpm, use_fpm = _load_models(ckpt, dev)

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    if args.step_height is not None or args.step_width is not None:
        levels = levels[:1]
    directions = [x.strip() for x in args.directions.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    video_dir = Path(args.video_dir) if args.video_dir else None

    rows = []
    for level in levels:
        for direction in directions:
            descending = direction == "down"
            for raw_mode in modes:
                blind = raw_mode.endswith("_blind")
                mode = raw_mode.removesuffix("_blind")
                if args.step_height is not None or args.step_width is not None:
                    h_cm = round((args.step_height or _stair_params(level)[0]) * 100)
                    w_cm = round((args.step_width or _stair_params(level)[1]) * 100)
                    tag = f"h{h_cm}cm_w{w_cm}cm"
                else:
                    tag = f"lvl{level}"
                vpath = (video_dir / f"stairs_{direction}_{tag}_{raw_mode}.mp4") if video_dir else None
                res = run_stair_trial(
                    config=config,
                    saved_cfg=ckpt["config"],
                    policy=policy,
                    fpm=fpm,
                    use_fpm=use_fpm,
                    device=dev,
                    mode=mode,
                    descending=descending,
                    level=level,
                    duration=args.duration,
                    cmd_vx=args.cmd_vx,
                    step_height_override=args.step_height,
                    step_width_override=args.step_width,
                    num_steps_stair=args.num_steps,
                    blind=blind,
                    video_path=vpath,
                    visual_mjcf=args.visual_mjcf,
                )
                rows.append(res)
                print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
