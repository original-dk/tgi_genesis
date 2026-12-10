"""Demo course evaluation & MP4 rendering: 35cm gaps, 10cm rough terrain, and demo stairs."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import load_config
from .eval_stairs import _rasterize_boxes_to_heightfield, _straight_stairs_boxes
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


def _make_gaps_boxes(
    gap_w: float = 0.35,
    bridge_w: float = 0.45,
    num_gaps: int = 3,
    top_z: float = 0.5,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float]]:
    """Start platform -> num_gaps x (gap + bridge) -> end platform over a pit at z=0."""
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((4.0, 0.0, -0.5), (16.0, 6.0, 1.0)),  # pit floor at z=0
        ((-0.25, 0.0, top_z * 0.5), (2.5, 4.0, top_z)),  # start platform [-1.5, 1.0]
    ]
    x = 1.0
    for i in range(num_gaps):
        x += gap_w
        if i < num_gaps - 1:
            boxes.append(((x + bridge_w * 0.5, 0.0, top_z * 0.5), (bridge_w, 4.0, top_z)))
            x += bridge_w
        else:
            boxes.append(((x + 2.5, 0.0, top_z * 0.5), (5.0, 4.0, top_z)))
            x += 5.0
    return boxes, top_z, (-2.0, x + 1.0)


def _make_rough_boxes(
    max_h: float = 0.10,
    cell: float = 0.12,
    seed: int = 42,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float]]:
    """Flat start [-1.5, 0.8], then random discrete blocks up to ``max_h`` over x in [0.8, 7.0]."""
    rng = np.random.default_rng(seed)
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((3.5, 0.0, -0.5), (15.0, 6.0, 1.0)),
    ]
    for x in np.arange(0.8, 7.0, cell):
        for y in np.arange(-1.4, 1.4, cell):
            hz = max(round(float(rng.uniform(0.0, max_h)) / 0.02) * 0.02, 0.005)
            boxes.append(((float(x + cell * 0.5), float(y + cell * 0.5), hz * 0.5), (cell, cell, hz)))
    return boxes, 0.0, (-2.0, 8.0)


def _make_stones_boxes(
    gap_w: float = 0.15,
    stone_size: float = 0.35,
    top_z: float = 0.5,
    seed: int = 42,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float]]:
    """Start platform -> grid of stepping-stone pillars (梅花桩) over a pit -> landing platform."""
    rng = np.random.default_rng(seed)
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((4.0, 0.0, -0.5), (16.0, 6.0, 1.0)),  # pit floor at z=0
        ((-0.25, 0.0, top_z * 0.5), (2.5, 4.0, top_z)),  # start platform [-1.5, 1.0]
    ]
    pitch = stone_size + gap_w
    ys = np.arange(-3, 4, dtype=np.float32) * pitch
    x = 1.0 + gap_w + stone_size * 0.5
    while x < 5.2:
        for y in ys:
            dz = float(rng.uniform(-0.025, 0.025))
            dx = float(rng.uniform(-0.02, 0.02))
            h = top_z + dz
            boxes.append(((float(x + dx), float(y), h * 0.5), (stone_size, stone_size, h)))
        x += pitch
    land_x0 = x - stone_size * 0.5 + gap_w
    boxes.append(((land_x0 + 2.5, 0.0, top_z * 0.5), (5.0, 4.0, top_z)))
    return boxes, top_z, (-2.0, land_x0 + 6.0)


def _make_obstacle_box(
    height: float = 0.20,
    length: float = 1.20,
    width_y: float = 3.0,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float]]:
    """Flat ground with a single raised obstacle box to climb up onto and step back down from."""
    x0 = 1.2
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((3.0, 0.0, -0.5), (14.0, 6.0, 1.0)),  # ground plane at z=0
        ((x0 + length * 0.5, 0.0, height * 0.5), (length, width_y, height)),  # single obstacle box
    ]
    return boxes, 0.0, (-2.0, x0 + length + 4.5)


def _make_mattress_course(
    height: float = 0.16,
    num_pads: int = 4,
    pad_len: float = 0.90,
    width_y: float = 2.6,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float]]:
    """Flat start/end ground + 4 spring-mounted soft mattress pads over a recessed base so pads can sink freely."""
    x0 = 1.0
    x_end = x0 + num_pads * pad_len
    # First 3 boxes are static ground (start floor, end floor, recessed sub-floor under mattress)
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        ((-0.5, 0.0, -0.5), (3.0, 6.0, 1.0)),  # start ground [-2.0, 1.0] at z=0
        ((x_end + 2.5, 0.0, -0.5), (5.0, 6.0, 1.0)),  # end ground [x_end, x_end+5] at z=0
        (((x0 + x_end) * 0.5, 0.0, -0.65), (x_end - x0, 6.0, 1.0)),  # recessed base at z=-0.15
    ]
    for i in range(num_pads):
        cx = x0 + (i + 0.5) * pad_len
        boxes.append(((cx, 0.0, height * 0.5), (pad_len - 0.02, width_y, height)))
    return boxes, 0.0, (-2.0, x_end + 4.5)


def _write_mattress_mjcf(
    pads: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    *,
    stiffness: float = 5500.0,
    damping: float = 350.0,
    max_sink: float = 0.10,
) -> Path:
    """Write a temporary MJCF defining spring-damper vertical-slide soft mattress cushions."""
    bodies = []
    colors = ("0.24 0.54 0.72 1", "0.29 0.60 0.78 1")
    for i, ((cx, cy, cz), (sx, sy, sz)) in enumerate(pads):
        rgba = colors[i % 2]
        bodies.append(
            f'    <body name="pad_{i}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">\n'
            f'      <inertial pos="0 0 0" mass="14.0" diaginertia="2.0 2.0 2.0"/>\n'
            f'      <joint name="pad_z_{i}" type="slide" axis="0 0 1" limited="true" '
            f'range="{-max_sink:.4f} 0.0" stiffness="{stiffness:.1f}" damping="{damping:.1f}"/>\n'
            f'      <geom name="pad_geom_{i}" type="box" size="{sx*0.5:.4f} {sy*0.5:.4f} {sz*0.5:.4f}" '
            f'rgba="{rgba}" friction="1.0 0.005 0.0001"/>\n'
            f"    </body>"
        )
    xml = (
        '<mujoco model="soft_mattress">\n'
        "  <worldbody>\n"
        + "\n".join(bodies)
        + "\n  </worldbody>\n"
        "</mujoco>\n"
    )
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix="_mattress.xml", delete=False, encoding="utf-8")
    tmp.write(xml)
    tmp.close()
    return Path(tmp.name)


def _build_demo_course(
    demo_spec: str,
    seed: int = 42,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], float, tuple[float, float], str]:
    """Parse demo spec into (boxes, start_z, x_range, physics_mode)."""
    name = demo_spec.strip().lower()
    if name == "gaps_35cm":
        return (*_make_gaps_boxes(gap_w=0.35), "box")
    if name.startswith("gaps:"):
        gap_cm = float(name.split(":", 1)[1])
        return (*_make_gaps_boxes(gap_w=gap_cm / 100.0), "box")
    if name in ("stones", "stones_15cm"):
        return (*_make_stones_boxes(gap_w=0.15, stone_size=0.35, seed=seed), "box")
    if name == "stones_20cm":
        return (*_make_stones_boxes(gap_w=0.20, stone_size=0.35, seed=seed), "box")
    if name.startswith("stones:"):
        spec = name.split(":", 1)[1]
        if "x" in spec:
            gap_cm, size_cm = (float(x) for x in spec.split("x", 1))
            return (*_make_stones_boxes(gap_w=gap_cm / 100.0, stone_size=size_cm / 100.0, seed=seed), "box")
        return (*_make_stones_boxes(gap_w=float(spec) / 100.0, stone_size=0.35, seed=seed), "box")
    if name in ("box", "box_20cm"):
        return (*_make_obstacle_box(height=0.20), "box")
    if name == "box_15cm":
        return (*_make_obstacle_box(height=0.15), "box")
    if name == "box_25cm":
        return (*_make_obstacle_box(height=0.25), "box")
    if name.startswith("box:"):
        spec = name.split(":", 1)[1]
        if "x" in spec:
            h_cm, len_cm = (float(x) for x in spec.split("x", 1))
            return (*_make_obstacle_box(height=h_cm / 100.0, length=len_cm / 100.0), "box")
        return (*_make_obstacle_box(height=float(spec) / 100.0), "box")
    if name in ("mattress", "soft_mattress"):
        return (*_make_mattress_course(height=0.16), "mattress")
    if name == "rough_10cm":
        return (*_make_rough_boxes(max_h=0.10, seed=seed), "heightfield")
    if name.startswith("rough:"):
        h_cm = float(name.split(":", 1)[1])
        return (*_make_rough_boxes(max_h=h_cm / 100.0, seed=seed), "heightfield")
    if name == "stairs_20x35":
        boxes, sz, xmax = _straight_stairs_boxes(0.20, 0.35, num_steps=8, descending=False)
        return boxes, sz, (-2.0, xmax + 1.0), "box"
    if name == "stairs_15x35":
        boxes, sz, xmax = _straight_stairs_boxes(0.15, 0.35, num_steps=8, descending=False)
        return boxes, sz, (-2.0, xmax + 1.0), "box"
    if name.startswith("stairs:"):
        rise_cm, run_cm = (float(x) for x in name.split(":", 1)[1].split("x"))
        boxes, sz, xmax = _straight_stairs_boxes(rise_cm / 100.0, run_cm / 100.0, num_steps=8, descending=False)
        return boxes, sz, (-2.0, xmax + 1.0), "box"
    raise ValueError(
        f"Unknown demo '{demo_spec}'. Supported: gaps_35cm, gaps:<cm>, stones, stones_15cm, stones_20cm, "
        "stones:<gap_cm>[x<size_cm>], box, box_15cm, box_20cm, box_25cm, box:<h_cm>[x<len_cm>], "
        "mattress, rough_10cm, rough:<cm>, stairs_20x35, stairs_15x35, stairs:<rise_cm>x<run_cm>."
    )


@torch.no_grad()
def run_demo(
    *,
    demo_spec: str,
    config,
    saved_cfg: dict,
    policy,
    fpm,
    use_fpm: bool,
    device: torch.device,
    duration: float,
    cmd_vx: float,
    video_path: Path | None = None,
    visual_mjcf: str | None = None,
    resolution: tuple[int, int] = (960, 720),
    show_perception: bool = True,
    seed: int = 42,
) -> dict[str, float | bool | str]:
    """Run one demo course rollout and optionally record a 50 FPS MP4 video."""
    import genesis as gs

    if not gs._initialized:
        gs.init(backend=gs.cuda if device.type == "cuda" else gs.cpu, logging_level="warning")

    boxes, start_z, x_range, phys_mode = _build_demo_course(demo_spec, seed=seed)
    res = float(config.terrain.get("hm_res", 0.04))
    heights_np, origin_xy = _rasterize_boxes_to_heightfield(boxes, x_range=x_range, y_range=(-2.5, 2.5), res=res)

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

    mattress_xml: Path | None = None
    mattress_entity = None
    try:
        if phys_mode == "box":
            for i, (pos, size) in enumerate(boxes):
                is_pit = i == 0 and pos[2] < 0.0
                scene.add_entity(
                    gs.morphs.Box(
                        pos=pos,
                        size=size,
                        fixed=True,
                        batch_fixed_verts=False,
                        visualization=vis,
                    ),
                    surface=demo_box_surface(i, is_pit_floor=is_pit) if vis else None,
                )
        elif phys_mode == "mattress":
            # Static start, end, and recessed base floor
            for g_pos, g_size in boxes[:3]:
                scene.add_entity(
                    gs.morphs.Box(pos=g_pos, size=g_size, fixed=True, batch_fixed_verts=False, visualization=vis),
                    surface=demo_box_surface(0, is_pit_floor=True) if vis else None,
                )
            # Spring-mounted compliant soft mattress pads
            mattress_xml = _write_mattress_mjcf(boxes[3:])
            mattress_entity = scene.add_entity(
                gs.morphs.MJCF(file=str(mattress_xml), align=False, visualization=vis),
                surface=gs.surfaces.Rough(color=(0.24, 0.56, 0.74, 1.0), roughness=0.88) if vis else None,
            )
        else:
            import trimesh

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
            for geom in terrain_entity.geoms:
                mesh = geom.desc.mesh
                if "sdf_mesh" in mesh._metadata:
                    verts = mesh.verts.view(np.ndarray)
                    lo, hi = verts.min(axis=0), verts.max(axis=0)
                    mesh._metadata["sdf_mesh"] = trimesh.creation.box(
                        extents=np.maximum(hi - lo, 1e-2),
                        transform=trimesh.transformations.translation_matrix(0.5 * (lo + hi)),
                    )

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
                debug=show_perception,
            )
            if vis
            else None
        )
        follow_cam = SmoothFollowCamera(camera) if camera is not None else None
        scene.build(n_envs=1, env_spacing=(0.0, 0.0))

        if mattress_entity is not None:
            pad_dofs = [j.dofs_idx_local[0] for j in mattress_entity.joints if j.dofs_idx_local]
            mattress_entity.set_dofs_kp([5500.0] * len(pad_dofs), pad_dofs)
            mattress_entity.set_dofs_kv([350.0] * len(pad_dofs), pad_dofs)
            mattress_entity.control_dofs_position(torch.zeros((1, len(pad_dofs)), device=device), pad_dofs)
            mattress_entity.set_friction(1.0)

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

        demo_tid_map = {
            "stairs": "pyramid_stairs",
            "rough": "random_rough",
            "box": "boxes",
            "stones": "stepping_stones",
            "gaps": "stepping_stones_flat",
        }
        tid_name = next((v for k, v in demo_tid_map.items() if k in demo_spec.lower()), "flat")
        from .g1 import EXTRA_OBS_DIM, TERRAIN_NAME_TO_ID

        tid_t = torch.full(heights_np.shape, TERRAIN_NAME_TO_ID[tid_name], dtype=torch.long, device=device)
        hm = HeightMap(torch.from_numpy(heights_np).to(device), origin_xy, res, terrain_id=tid_t)
        hm.build_support_field(
            window=float(config.terrain["field_window"]), hole_depth=float(config.terrain["field_hole"])
        )
        hm.build_edge_field()

        kin_model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
        kin = G1Kinematics(kin_model, joint_names, device)
        lo, hi = kin.soft_joint_limits(0.9)
        action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=device)
        reward_cfg = RewardConfig(**saved_cfg["reward"])
        use_terrain_id = policy.extra_dim > EXTRA_OBS_DIM or bool(saved_cfg.get("policy", {}).get("terrain_id", False))
        mdp = MDP(
            kin,
            TerrainFeatures(hm, device, use_terrain_id=use_terrain_id),
            default_q,
            joint_names,
            lo,
            hi,
            action_scale,
            reward_cfg,
        )

        xi = torch.zeros(1, XI_DIM, device=device)
        xi[:, 0] = 1.0
        a_prev = torch.zeros(1, NUM_JOINTS, device=device)
        cmd = torch.tensor([[cmd_vx, 0.0, 0.0]], dtype=torch.float32, device=device)

        fps = round(1.0 / CONTROL_DT)
        num_steps = max(1, round(duration * fps))
        fell = False
        fall_step = num_steps
        last_alive_pos = torch.tensor([0.0, 0.0, start_z + 0.78], device=device)
        max_force = 0.0
        max_sink = 0.0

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
                obs = mdp.proprio(state, a_prev, cmd, xi, noise=False)
                fh = fpm(mdp.system_state(state, cmd)) if use_fpm else bootstrap_footholds(1, device)
                extra = mdp.perceive(state, mdp.context(state), fh, noise=False, command=cmd)
                action_mj = mdp.jmap.to_mj(policy(obs.unsqueeze(1), extra)).clamp(-10.0, 10.0)

                robot.control_dofs_position(default_q + action_scale * action_mj, dof_idx)
                force_acc = torch.zeros(1, 2, 3, device=device)
                for _ in range(DECIMATION):
                    scene.step()
                    force_acc += robot.get_links_net_contact_force()[:, foot_link_idx, :]
                a_prev = action_mj.clone()
                max_force = max(max_force, float((force_acc / float(DECIMATION)).norm(dim=-1).max()))
                if mattress_entity is not None:
                    max_sink = max(max_sink, float(-mattress_entity.get_dofs_position(pad_dofs).min()))

                pos = robot.get_pos()[0]
                rot = unflatten_state(
                    torch.cat(
                        (
                            pos.unsqueeze(0),
                            robot.get_quat(),
                            robot.get_vel(),
                            robot.get_ang(),
                            robot.get_dofs_position(dof_idx),
                            robot.get_dofs_velocity(dof_idx),
                        ),
                        dim=-1,
                    )
                )[1][0]
                if not fell:
                    if float(rot[2, 2]) < math.cos(reward_cfg.term_angle) or float(pos[2]) < start_z + 0.25:
                        fell = True
                        fall_step = step
                    else:
                        last_alive_pos = pos.clone()

                if writer is not None and camera is not None:
                    if visual_robot is not None:
                        vis_qpos[:, vis_base_qpos_idx] = torch.cat((robot.get_pos(), robot.get_quat()), dim=-1)
                        vis_qpos[:, vis_joint_qpos_idx] = robot.get_dofs_position(dof_idx)
                        visual_robot.set_qpos(vis_qpos, zero_velocity=True)
                    if show_perception:
                        draw_perception_overlay(scene, hm, pos, rot, fh[0])
                    follow_cam.update(robot.get_pos()[0].detach().cpu().numpy())
                    rgb, _, _, _ = camera.render(rgb=True, force_render=True)
                    writer.append_data(np.asarray(rgb, dtype=np.uint8).reshape(resolution[1], resolution[0], 3))
        finally:
            if writer is not None:
                writer.__exit__(None, None, None)

        out: dict[str, float | bool | str] = {
            "demo": demo_spec,
            "fell": fell,
            "survived_s": round(fall_step * CONTROL_DT, 2),
            "end_x_m": round(float(last_alive_pos[0]), 3),
            "end_y_m": round(float(last_alive_pos[1]), 3),
            "end_z_m": round(float(last_alive_pos[2]), 3),
            "max_force_n": round(max_force, 1),
        }
        if video_path is not None:
            out["video"] = str(video_path)
        if mattress_entity is not None:
            out["max_mattress_sink_cm"] = round(max_sink * 100.0, 2)
        return out
    finally:
        scene.destroy()
        if mattress_xml is not None and mattress_xml.exists():
            mattress_xml.unlink(missing_ok=True)


_DEMO_TITLES = {
    "gaps_35cm": "35cm Gaps",
    "stones_15cm": "Stepping Stones (15cm)",
    "stones_20cm": "Stepping Stones (20cm)",
    "box_20cm": "20cm Obstacle Box",
    "box_25cm": "25cm Obstacle Box",
    "mattress": "Soft Mattress",
    "rough_10cm": "10cm Rough Terrain",
    "stairs_20x35": "20x35cm Stairs",
    "stairs_15x35": "15x35cm Stairs",
}


def _load_title_font(size: int = 38):
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _annotate_frame(frame: np.ndarray, title: str) -> np.ndarray:
    """Draw a large, crisp semi-transparent title badge in the top-left corner of an RGB frame."""
    try:
        from PIL import Image, ImageDraw

        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img, "RGBA")
        font_size = max(28, round(frame.shape[0] * 0.055))
        font = _load_title_font(font_size)
        bbox = draw.textbbox((0, 0), title, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 22, 14
        margin = 18
        draw.rounded_rectangle(
            (margin, margin, margin + tw + 2 * pad_x, margin + th + 2 * pad_y),
            radius=10,
            fill=(15, 23, 35, 195),
        )
        draw.text(
            (margin + pad_x - bbox[0], margin + pad_y - bbox[1]),
            title,
            fill=(248, 250, 252, 255),
            font=font,
        )
        return np.asarray(img, dtype=np.uint8)
    except Exception:
        return frame


def _read_video_frames(path: Path) -> list[np.ndarray]:
    import av

    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def merge_demo_videos(
    video_items: list[tuple[str, Path]],
    out_dir: Path,
    *,
    fps: int = 50,
    mode: str = "grid",
) -> list[Path]:
    """Stitch multiple demo MP4s into a single showcase video (2x3 grid and/or sequential concat)."""
    if len(video_items) < 2 or mode == "none":
        return []

    clips: list[tuple[str, list[np.ndarray]]] = []
    for demo_spec, vpath in video_items:
        title = _DEMO_TITLES.get(demo_spec, demo_spec)
        frames = [_annotate_frame(f, title) for f in _read_video_frames(vpath)]
        if frames:
            clips.append((title, frames))
    if not clips:
        return []

    h, w = clips[0][1][0].shape[:2]
    written: list[Path] = []

    if mode in ("grid", "both"):
        n = len(clips)
        cols = 3 if n >= 5 else (2 if n >= 2 else 1)
        rows = math.ceil(n / cols)
        # Scale tiles so the combined grid stays crisp 1080p-class (e.g. 3x640=1920 x 2x480=960)
        tile_w = 640 if cols == 3 else w // 2
        tile_h = round(tile_w * h / w)
        tile_h -= tile_h % 2
        grid_w, grid_h = cols * tile_w, rows * tile_h
        max_frames = max(len(frames) for _, frames in clips)

        from PIL import Image

        grid_path = out_dir / "all_demos_grid.mp4"
        with GenesisVideoWriter(grid_path, fps=fps, resolution=(grid_w, grid_h)) as writer:
            for t in range(max_frames):
                canvas = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)
                for idx, (_, frames) in enumerate(clips):
                    r, c = divmod(idx, cols)
                    fr = frames[min(t, len(frames) - 1)]
                    resized = np.asarray(
                        Image.fromarray(fr).resize((tile_w, tile_h), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                    canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
                writer.append_data(canvas)
        written.append(grid_path)

    if mode in ("concat", "both"):
        concat_path = out_dir / "all_demos_concat.mp4"
        with GenesisVideoWriter(concat_path, fps=fps, resolution=(w, h)) as writer:
            for _, frames in clips:
                for fr in frames:
                    writer.append_data(fr)
        written.append(concat_path)

    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate & render 2.5D demo courses (gaps, stones, box, mattress, rough, stairs).")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--demos",
        default="gaps_35cm,stones_20cm,box_20cm,mattress,rough_10cm,stairs_20x35",
        help="Comma-separated demos: gaps_35cm, stones_20cm, box_20cm, mattress, rough_10cm, stairs_20x35.",
    )
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--cmd-vx", type=float, default=0.6)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--video-dir", default=None, help="Directory to save 50 FPS MP4 videos.")
    parser.add_argument(
        "--merge-mode",
        choices=("grid", "concat", "both", "none"),
        default="grid",
        help="How to stitch multiple demo videos into one combined MP4 (default: grid 2x3).",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip simulation and re-stitch existing MP4s in --video-dir with updated labels/layout.",
    )
    parser.add_argument("--visual-mjcf", default=None, help="Optional visual G1 MJCF for realistic video rendering.")
    parser.add_argument(
        "--no-perception",
        action="store_true",
        help="Hide teal heightmap scan dots and amber FPM foothold markers in rendered video.",
    )
    args = parser.parse_args(argv)

    video_dir = Path(args.video_dir) if args.video_dir else None
    demos = [d.strip() for d in args.demos.split(",") if d.strip()]
    if args.merge_only:
        if video_dir is None:
            raise ValueError("--merge-only requires --video-dir.")
        rendered = [(d, video_dir / f"{d.replace(':', '_')}.mp4") for d in demos]
        rendered = [(d, p) for d, p in rendered if p.exists()]
        fps = round(1.0 / CONTROL_DT)
        merged = merge_demo_videos(rendered, video_dir, fps=fps, mode=args.merge_mode)
        for mp in merged:
            print(json.dumps({"merged_video": str(mp)}), flush=True)
        return

    if not args.checkpoint:
        parser.error("--checkpoint is required unless --merge-only is set.")
    config = load_config(args.config, restore_training_config=False)
    dev = torch.device(args.device or config.device)
    ckpt = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    policy, fpm, use_fpm = _load_models(ckpt, dev)

    rendered: list[tuple[str, Path]] = []
    for demo in demos:
        safe_name = demo.replace(":", "_")
        vpath = (video_dir / f"{safe_name}.mp4") if video_dir else None
        res = run_demo(
            demo_spec=demo,
            config=config,
            saved_cfg=ckpt["config"],
            policy=policy,
            fpm=fpm,
            use_fpm=use_fpm,
            device=dev,
            duration=args.duration,
            cmd_vx=args.cmd_vx,
            video_path=vpath,
            visual_mjcf=args.visual_mjcf,
            resolution=(args.width, args.height),
            show_perception=not args.no_perception,
            seed=args.seed,
        )
        if vpath is not None:
            rendered.append((demo, vpath))
        print(json.dumps(res), flush=True)

    if video_dir is not None and len(rendered) >= 2 and args.merge_mode != "none":
        fps = round(1.0 / CONTROL_DT)
        merged = merge_demo_videos(rendered, video_dir, fps=fps, mode=args.merge_mode)
        for mp in merged:
            print(json.dumps({"merged_video": str(mp)}), flush=True)


if __name__ == "__main__":
    main()
