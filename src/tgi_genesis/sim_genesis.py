"""Batched Unitree G1 Genesis simulator on 2.5D procedural terrains with SGS curriculum and domain randomization.

Uses MJCF joint order and wxyz quaternions throughout. Captures pre-reset states, foot contacts, and
substep-averaged net foot contact forces for terminated episodes so replay ``s1`` is never a reset state.
"""

from __future__ import annotations

import math

import mujoco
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
from .mdp import unflatten_state
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .sgs import SuccessGuidedSampler
from .terrain_gen import TerrainGrid, generate_terrain_grid


def delayed_position_target(
    current_target: torch.Tensor,
    previous_target: torch.Tensor,
    lag_steps: torch.Tensor,
    substep: int,
) -> torch.Tensor:
    return torch.where((substep < lag_steps)[:, None], previous_target, current_target)


class GenesisLocoSim:
    """Batched G1 locomotion simulator on Genesis with heightfield terrain, SGS curriculum, and velocity commands."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        terrain_cfg: dict,
        sim_cfg: dict,
        genesis_cfg: dict,
        *,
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

        # Generate 2.5D terrain grid (shared identically with HeightMap)
        self.terrain_grid = terrain_grid or generate_terrain_grid(
            size=tuple(terrain_cfg.get("size", (8.0, 8.0))),
            border_width=float(terrain_cfg.get("border_width", 8.0)),
            num_rows=int(terrain_cfg.get("num_rows", 10)),
            num_cols=int(terrain_cfg.get("num_cols", 20)),
            hm_res=float(terrain_cfg.get("hm_res", 0.04)),
            stones_share=float(terrain_cfg.get("stones_share", 0.6)),
            pit_step=float(terrain_cfg.get("pit_step", 0.05)),
            seed=seed,
            flat_only=bool(terrain_cfg.get("flat_only", False)),
            stairs_only=bool(terrain_cfg.get("stairs_only", False)),
            hurdle_only=bool(terrain_cfg.get("hurdle_only", False)),
            thin_plank_only=bool(terrain_cfg.get("thin_plank_only", False)),
            hurdle_cols=int(terrain_cfg.get("hurdle_cols", 0)),
            hurdle_max_h=float(terrain_cfg.get("hurdle_max_h", 0.12)),
            phys_res=float(terrain_cfg["phys_res"]) if terrain_cfg.get("phys_res") is not None else None,
            track_hurdles=terrain_cfg.get("hurdle_replay", "off") != "off",
        )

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
                iterations=int(sim_cfg.get("iterations", 100)),
                tolerance=float(sim_cfg.get("tolerance", 1e-6)),
                ls_iterations=int(sim_cfg.get("ls_iterations", 50)),
                max_contacts=int(sim_cfg.get("nconmax", 128)),
                batch_links_info=True,
                batch_dofs_info=True,
                **genesis_cfg,
            ),
            vis_options=vis_opts,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
            show_viewer=False,
        )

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
        if not vis:
            # Headless training never renders the terrain mesh and Genesis RigidSolver collides directly
            # against ``entity.terrain_hf`` (func_contact_mpr_terrain). Bypassing the multi-million-face
            # trimesh & Qhull convex-hull construction keeps 2cm full-terrain builds at ~7s / <2GB RAM
            # with bit-for-bit identical physics.
            import trimesh
            from genesis.utils import terrain as gt

            orig_to_mesh = gt.convert_heightfield_to_watertight_trimesh

            def _bbox_mesh(hf_raw, horizontal_scale, vertical_scale, surface, slope_threshold=None, uv_scale=None):
                nr, nc = hf_raw.shape
                x1 = max((nr - 1) * horizontal_scale, 1e-2)
                y1 = max((nc - 1) * horizontal_scale, 1e-2)
                z_lo = float(hf_raw.min() * vertical_scale) - 1.0
                z_hi = max(float(hf_raw.max() * vertical_scale), z_lo + 1.05)
                box = trimesh.creation.box(
                    extents=(x1, y1, max(z_hi - z_lo, 1e-2)),
                    transform=trimesh.transformations.translation_matrix((0.5 * x1, 0.5 * y1, 0.5 * (z_lo + z_hi))),
                )
                return box, box

            gt.convert_heightfield_to_watertight_trimesh = _bbox_mesh
            try:
                self.terrain_entity = self.scene.add_entity(
                    gs.morphs.Terrain(
                        height_field=phys_h,
                        horizontal_scale=phys_r,
                        vertical_scale=1.0,
                        uv_scale=1.0,
                        pos=(self.terrain_grid.origin_xy[0], self.terrain_grid.origin_xy[1], 0.0),
                        visualization=False,
                    ),
                    material=gs.materials.Rigid(
                        sdf_min_res=16,
                        sdf_max_res=16,
                        sdf_cell_size=10.0,
                        needs_coup=False,
                    ),
                    surface=terrain_surface,
                )
            finally:
                gt.convert_heightfield_to_watertight_trimesh = orig_to_mesh
        else:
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

        # Terrain curriculum (SGS)
        self.terrain_origins = torch.from_numpy(self.terrain_grid.terrain_origins).to(
            device=self.device, dtype=torch.float32
        )
        self.col_type = torch.from_numpy(self.terrain_grid.col_type).to(device=self.device, dtype=torch.long)
        self.terrain_names = self.terrain_grid.terrain_names
        self.terrain_size = float(self.terrain_grid.tile_size[0])
        rows, cols = self.terrain_origins.shape[:2]
        self.sgs_spawns = int(terrain_cfg.get("sgs_spawns", 4))
        self.sgs_dirs = int(terrain_cfg.get("sgs_dirs", 4))
        k = self.sgs_spawns * self.sgs_dirs
        ids = torch.arange(rows * cols * k, device=self.device)
        cell_col = (ids // k) % cols
        prev = torch.where(ids >= cols * k, ids - cols * k, torch.full_like(ids, -1))
        group_prior = torch.from_numpy(self.terrain_grid.proportions).to(device=self.device, dtype=torch.float32)
        self._sgs = SuccessGuidedSampler(
            rows * cols * k,
            self.device,
            window=int(terrain_cfg.get("sgs_window", 16)),
            target=float(terrain_cfg.get("sgs_target", 0.8)),
            group=self.col_type[cell_col],
            group_prior=group_prior,
            prev=prev,
            neighbor=float(terrain_cfg.get("sgs_neighbor", 0.25)),
        )

        # Episode & command buffers
        self.cfg_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.terrain_levels = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.terrain_types = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.env_origins = torch.zeros(num_envs, 3, device=self.device)
        self.start_xy = torch.zeros(num_envs, 2, device=self.device)
        self.cmd_dist = torch.zeros(num_envs, device=self.device)

        self.vel_command_b = torch.zeros(num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(num_envs, device=self.device)
        self.is_standing_env = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.is_turning_env = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.cmd_time_left = torch.zeros(num_envs, device=self.device)

        self.push_interval = (1.0, 3.0)
        self.push_vel_span = torch.tensor([0.5, 0.5, 0.4, 0.52, 0.52, 0.78], device=self.device)
        self.push_timer = torch.zeros(num_envs, device=self.device)
        self.next_push = self._sample_push_time(num_envs)

        self.a_prev = torch.zeros(num_envs, NUM_JOINTS, device=self.device)
        self.prev_target = self.default_q.unsqueeze(0).expand(num_envs, -1).clone()
        self.ep_len = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.last_foot_forces = torch.zeros(num_envs, 2, 3, device=self.device)

        self.extra_termination = None
        self.term_angle = 0.7

        # Domain randomization
        self._randomize(randomize=not evaluation)

        # Initial reset of all environments
        all_ids = torch.arange(num_envs, device=self.device, dtype=torch.long)
        self.reset_envs(all_ids, record_sgs=False)

    def _replace_terrain_sdf_mesh_with_bbox(self) -> None:
        import numpy as np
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

    def foot_forces(self) -> torch.Tensor:
        return self.last_foot_forces.clone()

    def foot_contact(self) -> torch.Tensor:
        return (self.last_foot_forces.norm(dim=-1) > 1.0).float()

    def sgs_stats(self) -> dict[str, float]:
        return self._sgs.stats()

    def heightmap(self, device: str | torch.device, field_window: float = 0.5, field_hole: float = 0.25):
        return self.terrain_grid.to_heightmap(device, field_window=field_window, field_hole=field_hole)

    def render_frame(self, env_idx: int = 0):
        """Render an RGB frame (H, W, 3) uint8 from the tracking camera."""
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

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        self.vel_command_b[env_ids, 0] = torch.empty(n, device=dev).uniform_(-1.0, 1.0)
        self.vel_command_b[env_ids, 1] = torch.empty(n, device=dev).uniform_(-0.5, 0.5)
        self.vel_command_b[env_ids, 2] = torch.empty(n, device=dev).uniform_(-1.0, 1.0)
        self.heading_target[env_ids] = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
        self.is_standing_env[env_ids] = torch.rand(n, device=dev) <= 0.02
        self.is_turning_env[env_ids] = torch.rand(n, device=dev) <= 0.02
        self.cmd_time_left[env_ids] = 10.0

        # Align heading target with sampled SGS travel-direction bin
        if self.sgs_dirs > 1 and not self.evaluation:
            bin_idx = (self.cfg_id[env_ids] % self.sgs_dirs).float()
            width = 2.0 * math.pi / self.sgs_dirs
            travel = (bin_idx + torch.rand_like(bin_idx)) * width - math.pi
            vx = self.vel_command_b[env_ids, 0]
            vy = self.vel_command_b[env_ids, 1]
            heading = travel - torch.atan2(vy, vx)
            self.heading_target[env_ids] = torch.atan2(torch.sin(heading), torch.cos(heading))

        self._update_heading_commands()

    def _update_heading_commands(self) -> None:
        quat = self.robot.get_quat()
        rot = quat_to_mat(quat)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        err = self.heading_target - yaw
        err = torch.atan2(torch.sin(err), torch.cos(err))
        self.vel_command_b[:, 2] = (0.5 * err).clamp(-1.0, 1.0)
        self.vel_command_b[self.is_turning_env, :2] = 0.0
        self.vel_command_b[self.is_standing_env] = 0.0

    def _evaluate_success(self, env_ids: torch.Tensor) -> torch.Tensor:
        xy = self.robot.get_pos()[env_ids, :2]
        dist = (xy - self.start_xy[env_ids]).norm(dim=-1)
        time_left = (self.max_episode_steps - self.ep_len[env_ids]).clamp(min=0).float() * self.dt
        commanded = self.cmd_dist[env_ids] + self.vel_command_b[env_ids, :2].norm(dim=-1) * time_left
        walked = dist > torch.clamp(0.8 * commanded, max=self.terrain_size / 2.0)
        survived = self.ep_len[env_ids] >= self.max_episode_steps - 1
        return torch.where(commanded >= 1.0, walked, survived)

    def reset_envs(self, env_ids: torch.Tensor, *, record_sgs: bool = True) -> None:
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        if record_sgs and not self.evaluation:
            self._sgs.record(self.cfg_id[env_ids], self._evaluate_success(env_ids))

        rows, cols = self.terrain_origins.shape[:2]
        k = self.sgs_spawns * self.sgs_dirs
        if self.evaluation:
            # Spread evaluation envs across all terrain types and difficulty levels.
            idx = torch.arange(n, device=dev, dtype=torch.long)
            unique_types = torch.unique(self.col_type, sorted=True)
            type_first_col = torch.tensor(
                [int((self.col_type == t).nonzero(as_tuple=False)[0]) for t in unique_types],
                device=dev,
                dtype=torch.long,
            )
            num_types = len(type_first_col)
            col_idx = type_first_col[idx % num_types]
            row_idx = (idx // num_types) % rows
            cfg_ids = (row_idx * cols + col_idx) * k
        else:
            cfg_ids = self._sgs.sample(n)
        self.cfg_id[env_ids] = cfg_ids
        cell = cfg_ids // k
        sub = cfg_ids % k
        self.terrain_levels[env_ids] = cell // cols
        self.terrain_types[env_ids] = cell % cols
        origins = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]].clone()

        pose_span_x = 1.0
        pose_span_y = 1.0
        if self.sgs_spawns > 1 and not self.evaluation:
            grid_n = round(self.sgs_spawns**0.5)
            sp = sub // self.sgs_dirs
            off_x = (sp // grid_n).float()
            off_y = (sp % grid_n).float()
            origins[:, 0] += ((off_x + 0.5) / grid_n - 0.5) * pose_span_x
            origins[:, 1] += ((off_y + 0.5) / grid_n - 0.5) * pose_span_y
            jitter_x = pose_span_x / (2.0 * grid_n)
            jitter_y = pose_span_y / (2.0 * grid_n)
        else:
            jitter_x = 0.0 if self.evaluation else 0.5
            jitter_y = 0.0 if self.evaluation else 0.5

        self.env_origins[env_ids] = origins
        base_pos = origins.clone()
        base_pos[:, 2] += 0.78
        if not self.evaluation:
            base_pos[:, 0] += torch.empty(n, device=dev).uniform_(-jitter_x, jitter_x)
            base_pos[:, 1] += torch.empty(n, device=dev).uniform_(-jitter_y, jitter_y)
            yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
            rot_vec = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), dim=-1)
            base_rot = so3_exp(rot_vec)
            lin_vel = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                    torch.empty(n, device=dev).uniform_(-0.3, 0.3),
                    torch.empty(n, device=dev).uniform_(-0.2, 0.2),
                ),
                dim=-1,
            )
            ang_vel = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                    torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                    torch.empty(n, device=dev).uniform_(-0.2, 0.2),
                ),
                dim=-1,
            )
            joint_vel = torch.empty(n, NUM_JOINTS, device=dev).uniform_(-1.0, 1.0)
        else:
            base_rot = torch.eye(3, device=dev).unsqueeze(0).expand(n, -1, -1)
            lin_vel = torch.zeros(n, 3, device=dev)
            ang_vel = torch.zeros(n, 3, device=dev)
            joint_vel = torch.zeros(n, NUM_JOINTS, device=dev)

        joint_pos = self.default_q.unsqueeze(0).expand(n, -1).clone()
        qpos = self.default_qpos[env_ids].clone()
        qpos[:, self.base_qpos_indices] = torch.cat((base_pos, mat_to_quat(base_rot)), dim=-1)
        qpos[:, self.joint_qpos_indices] = joint_pos
        ang_vel_b = (base_rot.transpose(-1, -2) @ ang_vel.unsqueeze(-1)).squeeze(-1)

        self.robot.set_qpos(qpos, envs_idx=env_ids, zero_velocity=True)
        self.robot.set_dofs_velocity(torch.cat((lin_vel, ang_vel_b), dim=-1), self.base_dof_indices, envs_idx=env_ids)
        self.robot.set_dofs_velocity(joint_vel, self.joint_dof_indices, envs_idx=env_ids)
        self.robot.control_dofs_position(joint_pos, self.joint_dof_indices, envs_idx=env_ids)

        self.a_prev[env_ids] = 0.0
        self.prev_target[env_ids] = joint_pos
        self.ep_len[env_ids] = 0
        self.ep_ret[env_ids] = 0.0
        self.push_timer[env_ids] = 0.0
        self.next_push[env_ids] = self._sample_push_time(n)
        self.cmd_dist[env_ids] = 0.0
        self.start_xy[env_ids] = base_pos[:, :2]
        self._resample_commands(env_ids)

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
        delta = (2.0 * torch.rand(ids.numel(), 6, device=self.device) - 1.0) * self.push_vel_span
        lin_v = lin_v + delta[:, :3]
        ang_v_w = ang_v + delta[:, 3:6]
        ang_v_b = (rot.transpose(-1, -2) @ ang_v_w.unsqueeze(-1)).squeeze(-1)
        self.robot.set_dofs_velocity(torch.cat((lin_v, ang_v_b), dim=-1), self.base_dof_indices, envs_idx=ids)
        self.push_timer[ids] = 0.0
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
        xi = self.xi()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_len.clone()
        self.cmd_dist += cmd[:, :2].norm(dim=-1) * self.dt

        target = self.default_q + self.action_scale * action_mj
        prev_target = self.prev_target
        foot_force_acc = torch.zeros(self.N, 2, 3, device=self.device)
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
                self.reset_envs(err_ids, record_sgs=False)
                self.robot.control_dofs_position(sub_target, self.joint_dof_indices)
                self.scene.step()
            net_forces = self.robot.get_links_net_contact_force()
            foot_force_acc += torch.nan_to_num(net_forces[:, self.foot_link_indices, :], nan=0.0, posinf=0.0, neginf=0.0)
        self.prev_target = target.clone()
        self.last_foot_forces = foot_force_acc / float(self.decimation)

        s1 = self.flat_state()
        c1 = self.foot_contact()
        f1 = self.foot_forces()

        # Terminations: bad orientation, NaN state, Genesis per-env errno, extra terrain terminations (hole margin / lava)
        err_mask = self._error_envs_mask()
        nan_state = (~torch.isfinite(s1).all(dim=-1)) | err_mask | err_term
        if nan_state.any():
            s1 = torch.nan_to_num(s1, nan=0.0, posinf=0.0, neginf=0.0)
        state_next = unflatten_state(s1)
        bad_orientation = state_next[1][..., 2, 2] < math.cos(self.term_angle)
        term = bad_orientation | nan_state
        if self.extra_termination is not None:
            term = term | self.extra_termination(state_next)

        self.ep_len += 1
        timeout = self.ep_len >= self.max_episode_steps
        done = term | timeout

        # Update commands & timers
        self.push_timer += self.dt
        self.cmd_time_left -= self.dt
        resample_ids = (self.cmd_time_left <= 0.0).nonzero(as_tuple=False).squeeze(-1)
        if resample_ids.numel() > 0:
            self._resample_commands(resample_ids)
        self._update_heading_commands()

        out: dict[str, torch.Tensor] = {
            "s": s,
            "a": action_mj.clone(),
            "a_prev": a_prev,
            "s1": s1,
            "c1": c1,
            "f1": f1,
            "cmd": cmd,
            "xi": xi,
            "term": term.clone(),
            "done": done.clone(),
            "ep_step": ep_step,
        }

        self.a_prev = action_mj.clone()
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            out["ep_len"] = self.ep_len[done_ids].float().clone()
            out["ep_level"] = self.terrain_levels[done_ids].clone()
            out["ep_type"] = self.col_type[self.terrain_types[done_ids]].clone()
            out["ep_ids"] = done_ids
            if not self.evaluation:
                self.reset_envs(done_ids, record_sgs=True)

        self._apply_pushes()
        return out
