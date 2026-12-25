"""Batched flat or thin-plank Unitree G1 Genesis simulator with pure motion-frame RSI and AMP_mjlab pushes.

Uses MJCF joint order and wxyz quaternions throughout. Captures pre-reset states, foot contacts, and
substep-averaged net foot contact forces for terminated episodes so replay ``s1`` is never a reset state.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from .g1 import (
    ACTION_SCALE,
    CONTACT_BODIES,
    CONTROL_DT,
    DECIMATION,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    MAX_LAG_STEPS,
    NUM_JOINTS,
    PHYSICS_DT,
    default_joint_pos_list,
    joint_armature,
    joint_damping,
    joint_effort_limit,
    joint_stiffness,
)
from .mdp import (
    CommandConfig,
    eval_command,
    sample_cmd_state,
    tick_cmd_state,
    tick_cmd_state_pre,
    unflatten_state,
)
from .plank_rewards import PlankRewards
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .sgs import TerrainSGS
from .terrain_gen import TerrainGrid, generate_terrain_grid


def delayed_position_target(
    current_target: torch.Tensor,
    previous_target: torch.Tensor,
    lag_steps: torch.Tensor,
    substep: int,
) -> torch.Tensor:
    return torch.where((substep < lag_steps)[:, None], previous_target, current_target)


class GenesisLocoSim:
    """Batched flat or thin-plank G1 Genesis simulator with pure motion-frame RSI and velocity commands."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        terrain_cfg: dict,
        sim_cfg: dict,
        genesis_cfg: dict,
        *,
        command_cfg: CommandConfig | None = None,
        rsi_bank: dict[str, torch.Tensor] | None = None,
        seed: int = 0,
        episode_seconds: float = 20.0,
        evaluation: bool = False,
        terrain_grid: TerrainGrid | None = None,
        render_resolution: tuple[int, int] | None = None,
        visual_mjcf: str | None = None,
    ):
        import genesis as gs

        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            self.device = torch.device("cuda", torch.cuda.current_device())
        if not gs._initialized:
            gs.init(backend=gs.cuda if self.device.type == "cuda" else gs.cpu, logging_level="warning")
        if gs.device != self.device:
            raise ValueError(f"Genesis is already initialized on {gs.device}; requested {self.device}.")

        self.N = num_envs
        self.evaluation = evaluation
        self.dt = float(sim_cfg.get("control_dt", CONTROL_DT))
        self.decimation = int(sim_cfg.get("decimation", DECIMATION))
        self.max_episode_steps = round(episode_seconds / self.dt)
        self.command_cfg = command_cfg or CommandConfig()
        self.rsi_bank = rsi_bank

        mixed = terrain_cfg.get("thin_plank_only", False)
        self.terrain_grid = terrain_grid or generate_terrain_grid(
            size=tuple(terrain_cfg.get("size", (8.0, 8.0))),
            border_width=float(terrain_cfg.get("border_width", 4.0)),
            num_rows=int(terrain_cfg.get("num_rows", 2)),
            num_cols=int(terrain_cfg.get("num_cols", 2)),
            hm_res=float(terrain_cfg.get("hm_res", 0.04)),
            seed=seed,
            flat_only=not mixed,
            thin_plank_only=mixed,
            hurdle_max_h=float(terrain_cfg.get("hurdle_max_h", 0.08)),
            hurdle_spacing=tuple(terrain_cfg["hurdle_spacing"]) if terrain_cfg.get("hurdle_spacing") is not None else None,
            phys_res=terrain_cfg.get("phys_res") if mixed else None,
        )

        grid = self.terrain_grid
        self.has_terrain = bool(np.any(grid.heights))
        self.origins = torch.as_tensor(grid.terrain_origins, device=self.device)
        self.env_origins = torch.zeros(self.N, 3, device=self.device)
        self.level = torch.zeros(self.N, device=self.device, dtype=torch.long)
        self.plank = torch.zeros(self.N, device=self.device, dtype=torch.bool)
        self.is_plank_col = torch.tensor(
            [grid.terrain_names[i] == "thin_hurdles" for i in grid.col_type], device=self.device
        )
        self.sgs = None
        if self.has_terrain and not evaluation and terrain_cfg.get("sgs_spawns"):
            self.sgs = TerrainSGS(grid, terrain_cfg, num_envs, self.device)
        self.tile_half = torch.tensor(grid.tile_size, device=self.device) * 0.5
        self.plank_vx = float(terrain_cfg.get("plank_vx", 1.0))
        self.stall_seconds = float(terrain_cfg.get("stall_seconds", 0.0))
        self.stall_dist = float(terrain_cfg.get("stall_dist", 0.15))
        self.stall_min_cmd = float(terrain_cfg.get("stall_min_cmd", 0.25))
        self.stall_anchor_xy = torch.zeros(self.N, 2, device=self.device)
        self.stall_timer = torch.zeros(self.N, device=self.device)
        self.stall_last_cmd = torch.zeros(self.N, 2, device=self.device)
        self.render_resolution = render_resolution
        vis = render_resolution is not None
        vis_opts = None
        if vis:
            from .render_genesis import build_terrain_texture, studio_vis_options

            vis_opts = studio_vis_options()

        self.scene = gs.Scene(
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
                **genesis_cfg,
            ),
            vis_options=vis_opts,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
            show_viewer=False,
        )

        if self.has_terrain:
            phys_h = self.terrain_grid.phys_heights if self.terrain_grid.phys_heights is not None else self.terrain_grid.heights
            phys_r = self.terrain_grid.phys_res if self.terrain_grid.phys_res is not None else self.terrain_grid.res
            terrain_surface = None
            if vis:
                vis_lava = self.terrain_grid.lava_mask
                if vis_lava.shape != phys_h.shape:
                    vis_lava = np.repeat(np.repeat(vis_lava, 2, axis=0), 2, axis=1)[: phys_h.shape[0], : phys_h.shape[1]]
                tex = build_terrain_texture(phys_h, vis_lava, phys_r)
                terrain_surface = gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ImageTexture(image_array=tex),
                    roughness=0.85,
                )
            self.terrain_entity = self.scene.add_entity(
                gs.morphs.Terrain(
                    height_field=phys_h,
                    horizontal_scale=phys_r,
                    vertical_scale=1.0,
                    uv_scale=1.0,
                    pos=(self.terrain_grid.origin_xy[0], self.terrain_grid.origin_xy[1], 0.0),
                    visualization=vis,
                ),
                material=gs.materials.Rigid(
                    sdf_min_res=16,
                    sdf_max_res=16,
                    sdf_cell_size=10.0,
                    needs_coup=False,
                ),
                surface=terrain_surface,
            )
            # Rigid-vs-terrain collision reads ``terrain_hf`` directly (func_contact_mpr_terrain) and never uses
            # the 3D volumetric SDF grid. Replace the terrain's multi-million-face ``sdf_mesh`` with its 12-face
            # bounding box so ``SDF(rigid_solver)`` skips the >10 min / >20 GB libigl SDF pre-processing.
            self._replace_terrain_sdf_mesh_with_bbox()

        else:
            self.terrain_entity = self.scene.add_entity(gs.morphs.Plane(visualization=vis))

        use_visual_robot = vis and visual_mjcf is not None
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file=G1_MJCF_PATH, align=False, visualization=vis and not use_visual_robot),
            vis_mode="collision" if (vis and not use_visual_robot) else None,
            surface=gs.surfaces.Default(color=(0.22, 0.52, 0.88, 1.0)) if (vis and not use_visual_robot) else None,
        )
        self.visual_robot = (
            self.scene.add_entity(gs.morphs.MJCF(file=str(visual_mjcf), align=False, collision=False))
            if use_visual_robot
            else None
        )
        self.camera = (
            self.scene.add_camera(
                res=render_resolution,
                pos=(-2.2, 2.2, 1.8),
                lookat=(0.0, 0.0, 0.7),
                fov=45,
                GUI=False,
            )
            if vis
            else None
        )
        self.scene.build(n_envs=num_envs, env_spacing=(0.0, 0.0))

        # Kinematics model and joint mapping
        self.kin_model = mujoco.MjModel.from_xml_path(G1_MJCF_PATH)
        self.joint_names = list(G1_JOINT_NAMES)
        joints = [self.robot.get_joint(name) for name in self.joint_names]
        self.joint_dof_indices = [joint.dofs_idx_local[0] for joint in joints]
        self.joint_qpos_indices = [joint.qs_idx_local[0] for joint in joints]
        free_joints = [joint for joint in self.robot.joints if joint.type == gs.JOINT_TYPE.FREE]
        if len(free_joints) != 1:
            raise ValueError("Expected one floating base joint in G1 MJCF.")
        self.base_dof_indices = free_joints[0].dofs_idx_local
        self.base_qpos_indices = free_joints[0].qs_idx_local

        if self.visual_robot is not None:
            vis_free = [joint for joint in self.visual_robot.joints if joint.type == gs.JOINT_TYPE.FREE]
            if len(vis_free) != 1:
                raise ValueError("Expected one floating base joint in visual MJCF.")
            self.vis_base_qpos_indices = vis_free[0].qs_idx_local
            self.vis_joint_qpos_indices = [
                self.visual_robot.get_joint(name).qs_idx_local[0] for name in self.joint_names
            ]
            self.vis_qpos = self.visual_robot.get_qpos().clone()

        self.foot_link_indices = [self.robot.get_link(name).idx_local for name in CONTACT_BODIES]
        self.foot_link_global_indices = torch.tensor(
            [self.robot.get_link(name).idx for name in CONTACT_BODIES], device=self.device, dtype=torch.long
        )
        self.torso_link = self.robot.get_link("torso_link")
        self.torso_link_idx = self.torso_link.idx_local

        # PD gains, effort limits, armature
        self.robot.set_dofs_kp([joint_stiffness(n) for n in self.joint_names], self.joint_dof_indices)
        self.robot.set_dofs_kv([joint_damping(n) for n in self.joint_names], self.joint_dof_indices)
        effort = torch.tensor([joint_effort_limit(n) for n in self.joint_names], device=self.device)
        self.robot.set_dofs_force_range(-effort, effort, self.joint_dof_indices)
        self.robot.set_dofs_armature([joint_armature(n) for n in self.joint_names], self.joint_dof_indices)

        self.default_qpos = self.robot.get_qpos().clone()
        self.default_q = torch.tensor(default_joint_pos_list(self.joint_names), device=self.device)
        self.action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=self.device)
        self.default_torso_com = self.robot.get_links_COM([self.torso_link_idx]).clone()
        self.default_torso_mass = self.torso_link.get_mass().clone()
        self.default_armature = self.robot.get_dofs_armature(self.joint_dof_indices).clone()
        self.default_frictionloss = self.robot.get_dofs_frictionloss(self.joint_dof_indices).clone()

        # Soft joint limits (90% of hard limits)
        lo_list, hi_list = [], []
        for name in self.joint_names:
            j_id = mujoco.mj_name2id(self.kin_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            lo_v, hi_v = self.kin_model.jnt_range[j_id]
            mid = 0.5 * (lo_v + hi_v)
            half = 0.5 * (hi_v - lo_v) * 0.9
            lo_list.append(mid - half)
            hi_list.append(mid + half)
        self.soft_limits = (
            torch.tensor(lo_list, dtype=torch.float32, device=self.device),
            torch.tensor(hi_list, dtype=torch.float32, device=self.device),
        )

        # Command & InstantAMP horizontal push buffers (5-10s interval, world xy overwrite U[-1, 1])
        self._cmd_state = sample_cmd_state(num_envs, self.device, self.command_cfg)
        self.vel_command_b = torch.zeros(num_envs, 3, device=self.device)
        self.push_interval = (5.0, 10.0)
        self.push_vel = 1.0
        self.post_push_cooldown = 0.5
        self.push_timer = torch.zeros(num_envs, device=self.device)
        self.post_push_timer = torch.zeros(num_envs, device=self.device)
        self.next_push = self._sample_push_time(num_envs)

        self.a_prev = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self.prev_target = self.default_q.unsqueeze(0).expand(num_envs, -1).clone()
        self.ep_len = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.last_foot_forces = torch.zeros(num_envs, 2, 3, device=self.device)
        self.last_foot_force_peaks = torch.zeros(num_envs, 2, device=self.device)
        self.last_ground_fz = torch.zeros(num_envs, 2, device=self.device)
        self.last_plank_top_fz = torch.zeros(num_envs, 2, device=self.device)

        self.term_angle = 0.7
        self.term_height = 0.3

        # Domain randomization
        self._randomize(randomize=not evaluation)

        # Initial reset of all environments (staggered episode counters as in InstantAMP)
        all_ids = torch.arange(num_envs, device=self.device, dtype=torch.long)
        self.reset_envs(all_ids)
        if not evaluation:
            self.ep_len = torch.randint(0, self.max_episode_steps, (num_envs,), dtype=torch.int32, device=self.device)

    def _replace_terrain_sdf_mesh_with_bbox(self) -> None:
        import trimesh

        for geom in self.terrain_entity.geoms:
            mesh = geom.desc.mesh
            if "sdf_mesh" not in mesh._metadata:
                continue
            verts = mesh.verts.view(np.ndarray)
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            extents = np.maximum(hi - lo, 1e-2)
            center = 0.5 * (lo + hi)
            bbox = trimesh.creation.box(
                extents=extents,
                transform=trimesh.transformations.translation_matrix(center),
            )
            mesh._metadata["sdf_mesh"] = bbox

    def _randomize(self, randomize: bool = True) -> None:
        n, dev = self.N, self.device

        def uniform(lo: float, hi: float, *shape: int) -> torch.Tensor:
            return torch.empty(*shape, device=dev).uniform_(lo, hi)

        if randomize:
            self.fr = uniform(0.3, 1.2, n)
            self.com = torch.stack((uniform(-0.025, 0.025, n), uniform(-0.025, 0.025, n), uniform(-0.03, 0.03, n)), -1)
            self.dmass = uniform(-1.0, 3.0, n)
            self.jf = uniform(0.0, 0.3, n)
            self.arm = uniform(0.7, 1.5, n)
            self.bias = uniform(-0.015, 0.015, n, NUM_JOINTS)
            self.lag = torch.randint(0, MAX_LAG_STEPS + 1, (n,), device=dev)
        else:
            self.fr = torch.ones(n, device=dev)
            self.com = torch.zeros(n, 3, device=dev)
            self.dmass = torch.zeros(n, device=dev)
            self.jf = torch.zeros(n, device=dev)
            self.arm = torch.ones(n, device=dev)
            self.bias = torch.zeros(n, NUM_JOINTS, device=dev)
            self.lag = torch.zeros(n, dtype=torch.long, device=dev)

        self.terrain_entity.set_friction(1.0)
        self.robot.set_friction(1.0)
        self.robot.set_friction_ratio(self.fr.unsqueeze(-1).expand(n, self.robot.n_links))
        self.robot.set_links_COM(self.default_torso_com + self.com.unsqueeze(1), [self.torso_link_idx])
        target_mass = (self.default_torso_mass + self.dmass).clamp(min=0.5)
        self.torso_link.set_mass(target_mass)
        self.robot.set_dofs_frictionloss(self.default_frictionloss + self.jf.unsqueeze(-1), self.joint_dof_indices)
        self.robot.set_dofs_armature(self.default_armature * self.arm.unsqueeze(-1), self.joint_dof_indices)

    def xi(self) -> torch.Tensor:
        zero_damp = torch.zeros(self.N, 1, device=self.device)
        return torch.cat(
            (
                self.fr.unsqueeze(-1),
                self.com,
                self.bias,
                self.jf.unsqueeze(-1),
                zero_damp,
                self.arm.unsqueeze(-1),
                self.lag.float().unsqueeze(-1),
                self.dmass.unsqueeze(-1),
            ),
            dim=-1,
        )

    def flat_state(self) -> torch.Tensor:
        return torch.cat(
            (
                self.robot.get_pos().clone(),
                self.robot.get_quat().clone(),
                self.robot.get_vel().clone(),
                self.robot.get_ang().clone(),
                self.robot.get_dofs_position(self.joint_dof_indices).clone(),
                self.robot.get_dofs_velocity(self.joint_dof_indices).clone(),
            ),
            dim=-1,
        )

    def state(self) -> tuple[torch.Tensor, ...]:
        return unflatten_state(self.flat_state())

    def command(self) -> torch.Tensor:
        return self.vel_command_b.clone()

    def cmd_state(self) -> torch.Tensor:
        return self._cmd_state.clone()

    def foot_forces(self) -> torch.Tensor:
        return self.last_foot_forces.clone()

    def foot_force_peaks(self) -> torch.Tensor:
        return self.last_foot_force_peaks.clone()

    @staticmethod
    def ground_and_top_fz_from_contacts(
        contacts: dict[str, torch.Tensor],
        geom_start: int,
        geom_end: int,
        foot_link_global_indices: torch.Tensor,
        *,
        min_normal_z: float = 0.5,
        min_top_z: float = 0.025,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum upward vertical force from support contacts (|normal_z| > min_normal_z), plus raised top contacts (pos_z > min_top_z)."""
        geom_a = contacts["geom_a"]
        valid = contacts["valid_mask"]
        link_a = contacts["link_a"]
        link_b = contacts["link_b"]
        normal = contacts["normal"]
        force_a = contacts["force_a"]
        force_b = contacts["force_b"]
        position = contacts.get("position")
        if geom_a.ndim == 1:
            geom_a = geom_a.unsqueeze(0)
            valid = valid.unsqueeze(0)
            link_a = link_a.unsqueeze(0)
            link_b = link_b.unsqueeze(0)
            normal = normal.unsqueeze(0)
            force_a = force_a.unsqueeze(0)
            force_b = force_b.unsqueeze(0)
            if position is not None:
                position = position.unsqueeze(0)
        a_is_robot = (geom_a >= geom_start) & (geom_a < geom_end)
        link = torch.where(a_is_robot, link_a, link_b)
        force_z = torch.where(a_is_robot, force_a[..., 2], force_b[..., 2])
        force_z = torch.nan_to_num(force_z, nan=0.0, posinf=0.0, neginf=0.0)
        ground_surface = valid & (normal[..., 2].abs() > min_normal_z)
        foot_match = link.unsqueeze(-1) == foot_link_global_indices.view(1, 1, -1)
        on_foot = ground_surface.unsqueeze(-1) & foot_match
        ground_fz = (force_z.unsqueeze(-1) * on_foot).sum(dim=1)
        if position is None:
            top_fz = torch.zeros_like(ground_fz)
        else:
            pos_z = torch.nan_to_num(position[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
            top_surface = ground_surface & (pos_z > min_top_z)
            on_foot_top = top_surface.unsqueeze(-1) & foot_match
            top_fz = (force_z.unsqueeze(-1) * on_foot_top).sum(dim=1)
        return ground_fz, top_fz

    @staticmethod
    def ground_fz_from_contacts(
        contacts: dict[str, torch.Tensor],
        geom_start: int,
        geom_end: int,
        foot_link_global_indices: torch.Tensor,
        *,
        min_normal_z: float = 0.5,
    ) -> torch.Tensor:
        """Sum upward vertical force from support-surface contacts (|normal_z| > min_normal_z) per foot."""
        return GenesisLocoSim.ground_and_top_fz_from_contacts(
            contacts, geom_start, geom_end, foot_link_global_indices, min_normal_z=min_normal_z
        )[0]

    def foot_contact(self) -> torch.Tensor:
        return (self.last_foot_forces.norm(dim=-1) > 1.0).float()

    def ground_contact(self) -> torch.Tensor:
        if not self.has_terrain:
            return self.foot_contact()
        return (self.last_ground_fz > 1.0).float()

    def plank_top_contact(self) -> torch.Tensor:
        if not self.has_terrain:
            return torch.zeros(self.N, 2, device=self.device)
        return (self.last_plank_top_fz > 1.0).float()

    def heightmap(self, device: str | torch.device, field_window: float = 0.5, field_hole: float = 0.25):
        return self.terrain_grid.to_heightmap(device, field_window=field_window, field_hole=field_hole)

    def render_frame(self, env_idx: int = 0):
        import numpy as np

        if self.camera is None or self.render_resolution is None:
            raise RuntimeError("GenesisLocoSim was created without render_resolution.")
        if self.visual_robot is not None:
            self.vis_qpos[:, self.vis_base_qpos_indices] = torch.cat(
                (self.robot.get_pos(), self.robot.get_quat()), dim=-1
            )
            self.vis_qpos[:, self.vis_joint_qpos_indices] = self.robot.get_dofs_position(self.joint_dof_indices)
            self.visual_robot.set_qpos(self.vis_qpos, zero_velocity=True)
        lookat = self.robot.get_pos()[env_idx].detach().cpu().numpy()
        self.camera.set_pose(pos=lookat + np.array([-2.2, 2.2, 1.0]), lookat=lookat)
        rgb, _, _, _ = self.camera.render(rgb=True, force_render=True)
        return np.asarray(rgb, dtype=np.uint8).reshape(self.render_resolution[1], self.render_resolution[0], 3)

    def destroy(self) -> None:
        self.scene.destroy()

    def _sample_push_time(self, count: int) -> torch.Tensor:
        lo, hi = self.push_interval
        return torch.empty(count, device=self.device).uniform_(lo, hi)

    def _update_observed_commands(self) -> None:
        if self.has_terrain:
            PlankRewards.clamp_command_state(self._cmd_state, self.plank, self.plank_vx)
        rot = quat_to_mat(self.robot.get_quat())
        self.vel_command_b = eval_command(self._cmd_state, rot, self.command_cfg)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        """Pure AMP_mjlab motion-frame RSI reset (no noise, no shove); clean upright pose in evaluation."""
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device

        if not self.evaluation and self.rsi_bank is not None:
            bank = self.rsi_bank
            idx = torch.randint(0, bank["z"].shape[0], (n,), device=dev)
            base_pos = torch.zeros(n, 3, device=dev)
            base_pos[:, 2] = bank["z"][idx]
            base_quat = bank["quat"][idx]
            base_rot = quat_to_mat(base_quat)
            lin_vel = bank["lin_vel"][idx]
            ang_vel_w = bank["ang_vel"][idx]
            joint_pos = bank["q"][idx].clamp(self.soft_limits[0], self.soft_limits[1])
            joint_vel = bank["qd"][idx]
        else:
            base_pos = torch.zeros(n, 3, device=dev)
            base_pos[:, 2] = 0.78
            base_rot = torch.eye(3, device=dev).unsqueeze(0).expand(n, -1, -1)
            base_quat = mat_to_quat(base_rot)
            lin_vel = torch.zeros(n, 3, device=dev)
            ang_vel_w = torch.zeros(n, 3, device=dev)
            joint_pos = self.default_q.unsqueeze(0).expand(n, -1).clone()
            joint_vel = torch.zeros(n, NUM_JOINTS, device=dev)

        if self.has_terrain:
            rows, cols = self.origins.shape[:2]
            if self.sgs is not None:
                row, col, offset = self.sgs.draw(env_ids)
            elif self.evaluation:
                col, row = env_ids % cols, (env_ids // cols) % rows
            else:
                col = torch.randint(cols, (n,), device=dev)
                row = torch.randint(rows, (n,), device=dev)
                offset = torch.empty(n, 2, device=dev).uniform_(-0.3, 0.3)
            self.level[env_ids] = row
            self.plank[env_ids] = self.is_plank_col[col]
            self.env_origins[env_ids] = self.origins[row, col]
            base_pos += self.env_origins[env_ids]
            if not self.evaluation:
                base_pos[:, :2] += offset
            if self.sgs is not None:
                self.sgs.start_xy[env_ids] = base_pos[:, :2]
                self.sgs.cmd_dist[env_ids] = 0.0
        commands = sample_cmd_state(n, dev, self.command_cfg)
        if self.sgs is not None:
            plank = self.plank[env_ids]
            PlankRewards.clamp_command_state(commands, plank, self.plank_vx)
            self.sgs.align_commands(commands, self.sgs.cfg_id[env_ids], plank)
            # Rotate the whole RSI frame (including world velocities) to match the SGS heading on
            # moving plank spawns and flat direct-yaw spawns so travel starts aligned with the SGS bin.
            moving = (commands[:, 5] == 0) & (commands[:, 6] == 0)
            align_rsi = (plank & moving) | ((~plank) & (commands[:, 4:7] == 0).all(-1))
            yaw = torch.atan2(base_rot[:, 1, 0], base_rot[:, 0, 0])
            axis_angle = torch.zeros_like(base_pos)
            axis_angle[:, 2] = (commands[:, 3] - yaw) * align_rsi
            rotation = so3_exp(axis_angle)
            base_rot = rotation @ base_rot
            base_quat = mat_to_quat(base_rot)
            lin_vel = (rotation @ lin_vel.unsqueeze(-1)).squeeze(-1)
            ang_vel_w = (rotation @ ang_vel_w.unsqueeze(-1)).squeeze(-1)
        qpos = self.default_qpos[env_ids].clone()
        qpos[:, self.base_qpos_indices] = torch.cat((base_pos, base_quat), dim=-1)
        qpos[:, self.joint_qpos_indices] = joint_pos
        ang_vel_b = (base_rot.transpose(-1, -2) @ ang_vel_w.unsqueeze(-1)).squeeze(-1)

        self.robot.set_qpos(qpos, envs_idx=env_ids, zero_velocity=True)
        self.robot.set_dofs_velocity(torch.cat((lin_vel, ang_vel_b), dim=-1), self.base_dof_indices, envs_idx=env_ids)
        self.robot.set_dofs_velocity(joint_vel, self.joint_dof_indices, envs_idx=env_ids)
        self.robot.control_dofs_position(joint_pos, self.joint_dof_indices, envs_idx=env_ids)

        self.last_foot_forces[env_ids] = 0.0
        self.last_foot_force_peaks[env_ids] = 0.0
        self.last_ground_fz[env_ids] = 0.0
        self.last_plank_top_fz[env_ids] = 0.0
        self.a_prev[env_ids] = 0.0
        self.prev_target[env_ids] = joint_pos
        self.ep_len[env_ids] = 0
        self.push_timer[env_ids] = 0.0
        self.post_push_timer[env_ids] = 0.0
        self.next_push[env_ids] = self._sample_push_time(n)
        self._cmd_state[env_ids] = commands
        self._update_observed_commands()
        self.stall_anchor_xy[env_ids] = base_pos[:, :2]
        self.stall_timer[env_ids] = 0.0
        self.stall_last_cmd[env_ids] = self.vel_command_b[env_ids, :2]

    def _apply_pushes(self) -> None:
        if self.evaluation:
            return
        push_mask = self.push_timer >= self.next_push
        ids = push_mask.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        lin_v = self.robot.get_vel()[ids].clone()
        ang_v = self.robot.get_ang()[ids].clone()
        rot = quat_to_mat(self.robot.get_quat()[ids])
        lin_v[:, :2] = (2.0 * torch.rand(ids.numel(), 2, device=self.device) - 1.0) * self.push_vel
        ang_v_b = (rot.transpose(-1, -2) @ ang_v.unsqueeze(-1)).squeeze(-1)
        self.robot.set_dofs_velocity(torch.cat((lin_v, ang_v_b), dim=-1), self.base_dof_indices, envs_idx=ids)
        self.push_timer[ids] = 0.0
        self.post_push_timer[ids] = self.post_push_cooldown
        self.next_push[ids] = self._sample_push_time(ids.numel())

    def _error_envs_mask(self) -> torch.Tensor:
        solver = getattr(self.scene, "rigid_solver", None)
        if solver is None or not hasattr(solver, "get_error_envs_mask"):
            return torch.zeros(self.N, dtype=torch.bool, device=self.device)
        return solver.get_error_envs_mask().to(device=self.device, dtype=torch.bool)

    def step(self, action_mj: torch.Tensor) -> dict[str, torch.Tensor]:
        """Advance one control step (4 physics substeps) with actions in MJCF joint order."""
        import genesis as gs

        s = self.flat_state()
        cmd = self.command()
        cmd_state = self.cmd_state()
        xi = self.xi()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_len.clone()
        plank = self.plank.clone()
        level = self.level.clone()

        target = self.default_q + self.action_scale * action_mj
        prev_target = self.prev_target
        foot_force_acc = torch.zeros(self.N, 2, 3, device=self.device)
        foot_force_peak = torch.zeros(self.N, 2, device=self.device)
        ground_fz_acc = torch.zeros(self.N, 2, device=self.device)
        plank_top_fz_acc = torch.zeros(self.N, 2, device=self.device)
        err_term = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        for substep in range(self.decimation):
            sub_target = delayed_position_target(target, prev_target, self.lag, substep)
            self.robot.control_dofs_position(sub_target, self.joint_dof_indices)
            try:
                self.scene.step()
            except gs.GenesisException as exc:
                msg = str(exc).lower()
                if "not finite" not in msg and "nan" not in msg:
                    raise
                err_mask = self._error_envs_mask()
                err_ids = err_mask.nonzero(as_tuple=False).squeeze(-1)
                if err_ids.numel() == 0:
                    raise
                err_term |= err_mask
                print(
                    f"[sim_genesis] Recovered {int(err_ids.numel())}/{self.N} env(s) from Genesis non-finite contact.",
                    flush=True,
                )
                self.reset_envs(err_ids)
                self.robot.control_dofs_position(sub_target, self.joint_dof_indices)
                self.scene.step()
            net_forces = self.robot.get_links_net_contact_force()
            net_foot = torch.nan_to_num(net_forces[:, self.foot_link_indices, :], nan=0.0, posinf=0.0, neginf=0.0)
            foot_force_acc += net_foot
            foot_force_peak = torch.maximum(foot_force_peak, net_foot.norm(dim=-1))
            if self.has_terrain:
                contacts = self.robot.get_contacts(with_entity=self.terrain_entity, is_padded=True)
                g_fz, top_fz = self.ground_and_top_fz_from_contacts(
                    contacts, self.robot.geom_start, self.robot.geom_end, self.foot_link_global_indices
                )
                ground_fz_acc += g_fz
                plank_top_fz_acc += top_fz
        self.prev_target = target.clone()
        self.last_foot_forces = foot_force_acc / float(self.decimation)
        self.last_foot_force_peaks = foot_force_peak
        self.last_ground_fz = ground_fz_acc / float(self.decimation)
        self.last_plank_top_fz = plank_top_fz_acc / float(self.decimation)

        s1 = self.flat_state()
        c1 = self.foot_contact()
        g1 = self.ground_contact()
        plank_top = self.plank_top_contact()
        f1 = self.foot_forces()
        f1_peak = self.foot_force_peaks()

        err_mask = self._error_envs_mask()
        nan_state = (~torch.isfinite(s1).all(dim=-1)) | err_mask | err_term
        if nan_state.any():
            s1 = torch.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
        state_next = unflatten_state(s1)
        bad_orientation = state_next[1][..., 2, 2] < math.cos(self.term_angle)
        low_height = state_next[0][..., 2] < self.term_height
        term = bad_orientation | low_height | nan_state

        self.ep_len += 1
        timeout = self.ep_len >= self.max_episode_steps
        stalled = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        exited = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if self.has_terrain:
            # A tile exit ends the replay sequence without counting it as a fall.
            delta = state_next[0][:, :2] - self.env_origins[:, :2]
            exited = (delta.abs() >= self.tile_half).any(-1)
            timeout |= exited
            if not self.evaluation and self.stall_seconds > 0.0:
                cmd_xy = cmd[:, :2]
                moving_plank = self.plank & (cmd_xy.norm(dim=-1) >= self.stall_min_cmd)
                cmd_changed = (cmd_xy - self.stall_last_cmd).norm(dim=-1) > 0.15
                pos_xy = state_next[0][:, :2]
                moved = (pos_xy - self.stall_anchor_xy).norm(dim=-1) >= self.stall_dist
                refresh = (~moving_plank) | cmd_changed | moved
                self.stall_anchor_xy = torch.where(refresh.unsqueeze(-1), pos_xy, self.stall_anchor_xy)
                self.stall_timer = torch.where(refresh, torch.zeros_like(self.stall_timer), self.stall_timer + self.dt)
                self.stall_last_cmd = cmd_xy
                stalled = moving_plank & (self.stall_timer >= self.stall_seconds)
                timeout |= stalled
        done = term | timeout

        amp_ok = (self.post_push_timer <= 0.0).float()
        self.push_timer += self.dt
        self.post_push_timer = (self.post_push_timer - self.dt).clamp(min=0.0)
        if self.sgs is not None:
            self.sgs.cmd_dist += cmd[:, :2].norm(dim=-1) * self.dt
            fresh = sample_cmd_state(self.N, self.device, self.command_cfg)
            PlankRewards.clamp_command_state(fresh, self.plank, self.plank_vx)
            self.sgs.align_commands(fresh, self.sgs.cfg_id, self.plank)
            self._cmd_state = tick_cmd_state_pre(self._cmd_state, fresh, self.dt)
        else:
            self._cmd_state = tick_cmd_state(self._cmd_state, self.dt, self.command_cfg)
        self._update_observed_commands()

        out: dict[str, torch.Tensor] = {
            "s": s,
            "a": action_mj.clone(),
            "a_prev": a_prev,
            "s1": s1,
            "c1": c1,
            "g1": g1,
            "plank_top": plank_top,
            "f1": f1,
            "f1_peak": f1_peak,
            "cmd": cmd,
            "cmd_state": cmd_state,
            "xi": xi,
            "term": term.clone(),
            "done": done.clone(),
            "stalled": stalled.clone(),
            "amp_ok": amp_ok,
            "ep_step": ep_step,
            "plank": plank,
            "level": level,
        }

        self.a_prev = action_mj.clone()
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            out["ep_len"] = self.ep_len[done_ids].float().clone()
            out["ep_ids"] = done_ids
            if not self.evaluation:
                if self.sgs is not None:
                    # Error recovery can reset a row mid-step. Do not score the replacement episode.
                    ids = done_ids[~err_term[done_ids]]
                    self.sgs.finish(
                        ids, state_next[0][ids, :2], cmd[ids, :2].norm(dim=-1),
                        self.ep_len[ids], self.max_episode_steps, self.dt,
                        exited=(exited[ids] & ~term[ids] & ~stalled[ids]),
                    )
                self.reset_envs(done_ids)

        self._apply_pushes()
        return out
