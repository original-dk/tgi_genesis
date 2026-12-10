"""Interactive keyboard-controlled playground for TGI Genesis on a 10-zone 2.5D obstacle park.

Includes all 6 demo terrains (gaps_35cm, stones_20cm, box_20cm, mattress, rough_10cm, stairs_20x35)
plus descending stairs, 25cm box, 4-sided pyramid stairs, 15-degree slopes, a stepped pit, and a
dedicated hurdles / thin-planks lane — all connected on one seamless walkable park with instant
1-9 & 0 zone teleports and arrow-key control.

Usage:
    uv run python -m tgi_genesis.play \
        --config config_amp.json \
        --checkpoint runs/tgi_g1_25d_amp_wgan_v20_pro/last.pt \
        --visual-mjcf ~/readable-mimic/data/g1_description/g1_29dof.xml
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import load_config
from .eval_demos import _write_mattress_mjcf
from .evaluate import _load_models
from .g1 import (
    ACTION_SCALE,
    CONTACT_BODIES,
    CONTROL_DT,
    DECIMATION,
    EXTRA_OBS_DIM,
    G1_JOINT_NAMES,
    G1_MJCF_PATH,
    NUM_JOINTS,
    PHYSICS_DT,
    TERRAIN_NAME_TO_ID,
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
from .render_genesis import build_terrain_texture, draw_perception_overlay, studio_vis_options
from .rotations import mat_to_quat, yaw_mat


@dataclass(frozen=True)
class ParkZone:
    """Named spawn / teleport landmark in the interactive obstacle park."""

    key: str
    name: str
    spawn_xyz: tuple[float, float, float]
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]


@dataclass
class ParkTerrain:
    """Unified park heightfield (physics + perception) plus compliant mattress pads & crisp hurdle boxes."""

    phys_heights: np.ndarray  # (NX, NY) float32 heightfield for Genesis Terrain (mattress pocket recessed)
    hm_heights: np.ndarray  # (NX, NY) float32 heightfield for policy HeightMap (mattress top + all hurdles included)
    lava_mask: np.ndarray  # (NX, NY) float32 mask for deep pits under gaps/stones
    origin_xy: tuple[float, float]
    res: float
    mattress_pads: list[tuple[tuple[float, float, float], tuple[float, float, float]]]
    hurdle_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]]
    hurdle_info: list[tuple[float, float, float]]  # (cx, width, height)
    zones: list[ParkZone]
    terrain_id: np.ndarray | None = None  # (NX, NY) int64 canonical terrain type ID


def build_obstacle_park(res: float = 0.04, seed: int = 42) -> ParkTerrain:
    """Build a 30 m x 26 m seamless 10-zone 2.5D obstacle park containing all demo terrains + hurdles."""
    x_min, x_max = -4.0, 26.0
    y_min, y_max = -15.0, 11.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    h = np.zeros((nx, ny), dtype=np.float32)
    lava = np.zeros((nx, ny), dtype=np.float32)
    rng = np.random.default_rng(seed)

    def set_box(x0: float, x1: float, y0: float, y1: float, z: float, *, replace: bool = False) -> None:
        m = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        if replace:
            h[m] = z
        else:
            h[m] = np.maximum(h[m], z)

    # ------------------------------------------------------------------
    # CENTER LANE (y in [-2.0, +2.0]):
    #   [1] Flat Plaza -> [2] Stairs Up & Down (20x35) -> [3] Rough 10cm -> [4] Boxes (20cm & 25cm)
    # ------------------------------------------------------------------
    # [2] Stairs Up (6 x 18x28cm) + 1.8m top landing + Stairs Down (6 x 18x28cm)
    sx = 2.0
    step_h, step_w, n_steps = 0.18, 0.28, 6
    for i in range(n_steps):
        set_box(sx + i * step_w, sx + (i + 1) * step_w, -1.8, 1.8, (i + 1) * step_h)
    top_x0 = sx + n_steps * step_w
    top_x1 = top_x0 + 1.8
    set_box(top_x0, top_x1, -1.8, 1.8, n_steps * step_h)
    for i in range(n_steps):
        z_dn = (n_steps - 1 - i) * step_h
        if z_dn > 0.0:
            set_box(top_x1 + i * step_w, top_x1 + (i + 1) * step_w, -1.8, 1.8, z_dn)

    # [3] Rough 10cm discrete random bumps (x in [11.6, 17.6], y in [-1.8, 1.8])
    cell = 0.12
    for bx in np.arange(11.6, 17.6, cell):
        for by in np.arange(-1.8, 1.8, cell):
            hz = max(round(float(rng.uniform(0.0, 0.10)) / 0.02) * 0.02, 0.0)
            if hz > 0.0:
                set_box(float(bx), float(bx + cell), float(by), float(by + cell), hz)

    # [4] Raised Obstacle Boxes: 20cm box + 25cm box
    set_box(19.0, 20.4, -1.6, 1.6, 0.20)
    set_box(22.0, 23.4, -1.6, 1.6, 0.25)

    # ------------------------------------------------------------------
    # LEFT LANE (y in [+4.0, +8.0]):
    #   [5] Gaps 35cm (ramp up to z=0.50m) -> [6] Stepping Stones 20cm -> [7] Pyramid Stairs 15x30cm
    # ------------------------------------------------------------------
    ly0, ly1 = 4.2, 7.8
    deck_z = 0.50
    # Smooth entry ramp from x=0.5 (z=0.0) to x=2.2 (z=0.50)
    m_ramp = (xx >= 0.5) & (xx <= 2.2) & (yy >= ly0) & (yy <= ly1)
    h[m_ramp] = np.maximum(h[m_ramp], deck_z * (xx[m_ramp] - 0.5) / (2.2 - 0.5))
    # [5] Gaps 35cm: start deck -> 3 x (35cm gap + 45cm bridge) -> mid landing
    set_box(2.2, 3.8, ly0, ly1, deck_z)
    gx = 3.8
    gap_w, bridge_w = 0.35, 0.45
    for i in range(3):
        m_pit = (xx > gx) & (xx < gx + gap_w) & (yy >= ly0) & (yy <= ly1)
        lava[m_pit] = 1.0
        gx += gap_w
        if i < 2:
            set_box(gx, gx + bridge_w, ly0, ly1, deck_z)
            gx += bridge_w
        else:
            set_box(gx, 10.6, ly0, ly1, deck_z)

    # [6] Stepping Stones 20cm (x in [10.6, 16.6], y in [4.2, 7.8]) over pit at z=0
    m_stone_pit = (xx > 10.6) & (xx < 16.6) & (yy >= ly0) & (yy <= ly1)
    lava[m_stone_pit] = 1.0
    stone_sz, stone_gap = 0.35, 0.20
    pitch = stone_sz + stone_gap
    px = 10.6 + stone_gap + stone_sz * 0.5
    while px < 16.3:
        for py in np.arange(4.55, 7.55, pitch):
            dz = float(rng.uniform(-0.025, 0.025))
            dx = float(rng.uniform(-0.02, 0.02))
            z_st = deck_z + dz
            x0_s = float(px + dx - stone_sz * 0.5)
            x1_s = float(px + dx + stone_sz * 0.5)
            y0_s = float(py - stone_sz * 0.5)
            y1_s = float(py + stone_sz * 0.5)
            set_box(x0_s, x1_s, y0_s, y1_s, z_st)
            m_st = (xx >= x0_s) & (xx <= x1_s) & (yy >= y0_s) & (yy <= y1_s)
            lava[m_st] = 0.0
        px += pitch
    # Landing + exit ramp down to z=0.0 before Pyramid Stairs
    set_box(16.6, 18.0, ly0, ly1, deck_z)
    m_ramp_dn = (xx >= 18.0) & (xx <= 19.7) & (yy >= ly0) & (yy <= ly1)
    h[m_ramp_dn] = np.maximum(h[m_ramp_dn], deck_z * (19.7 - xx[m_ramp_dn]) / (19.7 - 18.0))

    # [7] 4-Sided Pyramid Stairs (15x30cm, centered at x=22.5, y=6.0)
    cx_p, cy_p = 22.5, 6.0
    for ring in range(4):
        half = 2.1 - ring * 0.30
        set_box(cx_p - half, cx_p + half, cy_p - half, cy_p + half, (ring + 1) * 0.15)

    # ------------------------------------------------------------------
    # RIGHT LANE (y in [-7.8, -4.2]):
    #   [8] Soft Mattress (4 spring pads) -> [9] 15-deg Up/Down Slope & Sunken Pit-Step
    # ------------------------------------------------------------------
    ry0, ry1 = -7.6, -4.4
    # [9] 15-deg Smooth Ramp Up & Down (x in [8.0, 15.0]) + Sunken 15cm Pit-Step (x in [16.5, 22.5])
    m_sl_up = (xx >= 8.0) & (xx <= 10.6) & (yy >= ry0) & (yy <= ry1)
    h[m_sl_up] = np.maximum(h[m_sl_up], 0.70 * (xx[m_sl_up] - 8.0) / 2.6)
    set_box(10.6, 12.4, ry0, ry1, 0.70)
    m_sl_dn = (xx >= 12.4) & (xx <= 15.0) & (yy >= ry0) & (yy <= ry1)
    h[m_sl_dn] = np.maximum(h[m_sl_dn], 0.70 * (15.0 - xx[m_sl_dn]) / 2.6)

    # Stepped pit: recessed -0.15 m basin with a central +0.15 m raised island
    set_box(16.8, 22.4, ry0, ry1, -0.15, replace=True)
    set_box(18.6, 20.6, -6.9, -5.1, 0.15, replace=True)

    # [8] Soft Mattress pads (x in [2.0, 5.6], y in [-7.3, -4.7])
    mat_h = 0.16
    mat_pads: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for i in range(4):
        cx = 2.0 + (i + 0.5) * 0.90
        mat_pads.append(((cx, -6.0, mat_h * 0.5), (0.88, 2.6, mat_h)))

    phys_h = h.copy()
    hm_h = h.copy()
    # Recess physics pocket under mattress so spring pads can freely sink, while HeightMap sees top surface
    m_mat = (xx >= 1.98) & (xx <= 5.62) & (yy >= -7.32) & (yy <= -4.68)
    phys_h[m_mat] = -0.15
    hm_h[m_mat] = mat_h

    # ------------------------------------------------------------------
    # FAR-RIGHT LANE (y in [-13.6, -8.8], center y = -11.2, width = 4.8 m):
    #   [0] Hurdles & Thin Planks: crisp 90-deg rigid boxes (4cm planks 6..15cm, 12cm ridges, double planks, curb)
    #   Kept flat in phys_h and spawned as exact gs.morphs.Box entities; synced to hm_h for policy HeightMap.
    # ------------------------------------------------------------------
    hy_c, hy_w = -11.2, 4.8
    hy0, hy1 = hy_c - 0.5 * hy_w, hy_c + 0.5 * hy_w
    hurdle_specs = [
        (1.60, 0.04, 0.06),  # 4cm thin plank, 6cm tall
        (3.00, 0.04, 0.08),  # 4cm thin plank, 8cm tall
        (4.40, 0.04, 0.10),  # 4cm thin plank, 10cm tall
        (5.80, 0.04, 0.12),  # 4cm thin plank, 12cm tall
        (7.20, 0.04, 0.15),  # 4cm thin plank, 15cm tall
        (8.80, 0.12, 0.10),  # 12cm narrow ridge, 10cm tall
        (10.40, 0.12, 0.14),  # 12cm narrow ridge, 14cm tall
        (12.00, 0.04, 0.10),  # double rapid 4cm planks (80cm spacing)
        (12.80, 0.04, 0.10),
        (14.40, 0.20, 0.12),  # 20cm low curb, 12cm tall
    ]
    hurdle_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    hurdle_info: list[tuple[float, float, float]] = []
    for cx_h, w_h, z_h in hurdle_specs:
        hurdle_boxes.append(((cx_h, hy_c, 0.5 * z_h), (w_h, hy_w, z_h)))
        hurdle_info.append((cx_h, w_h, z_h))
        m_h = (np.abs(xx - cx_h) <= 0.5 * w_h + 1e-5) & (yy >= hy0) & (yy <= hy1)
        hm_h[m_h] = np.maximum(hm_h[m_h], z_h)

    zones = [
        ParkZone("1", "Flat Plaza", (0.0, 0.0, 0.0), (-4.0, 2.0), (-3.5, 3.5)),
        ParkZone("2", "Stairs Up/Down (18x28cm)", (1.0, 0.0, 0.0), (2.0, 11.2), (-2.5, 2.5)),
        ParkZone("3", "Rough 10cm Bumps", (10.8, 0.0, 0.0), (11.2, 18.2), (-2.5, 2.5)),
        ParkZone("4", "Boxes (20cm & 25cm)", (18.2, 0.0, 0.0), (18.2, 25.5), (-2.5, 2.5)),
        ParkZone("5", "Gaps 35cm", (2.6, 6.0, deck_z), (0.5, 10.6), (3.5, 8.5)),
        ParkZone("6", "Stepping Stones 20cm", (9.8, 6.0, deck_z), (10.6, 18.2), (3.5, 8.5)),
        ParkZone("7", "Pyramid Stairs (15x30cm)", (19.6, 6.0, 0.0), (18.2, 25.5), (3.5, 8.5)),
        ParkZone("8", "Soft Mattress", (1.0, -6.0, 0.0), (1.0, 6.5), (-8.5, -3.5)),
        ParkZone("9", "Slopes 15deg & Stepped Pit", (7.0, -6.0, 0.0), (6.5, 25.5), (-8.5, -3.5)),
        ParkZone("0", "Hurdles & Thin Planks", (0.0, hy_c, 0.0), (-1.5, 18.5), (-14.2, -8.5)),
    ]

    tid = np.zeros((nx, ny), dtype=np.int64)

    def set_tid(x0: float, x1: float, y0: float, y1: float, name: str) -> None:
        m = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        tid[m] = TERRAIN_NAME_TO_ID[name]

    set_tid(1.0, top_x1, -2.5, 2.5, "pyramid_stairs")
    set_tid(top_x1, 11.2, -2.5, 2.5, "pyramid_stairs_inv")
    set_tid(11.2, 18.2, -2.5, 2.5, "random_rough")
    set_tid(18.2, 25.5, -2.5, 2.5, "boxes")
    set_tid(0.5, 10.6, 3.5, 8.5, "stepping_stones_flat")
    set_tid(10.6, 18.2, 3.5, 8.5, "stepping_stones")
    set_tid(18.2, 25.5, 3.5, 8.5, "pyramid_stairs")
    set_tid(7.0, 12.4, -8.5, -3.5, "hf_pyramid_slope")
    set_tid(12.4, 16.0, -8.5, -3.5, "hf_pyramid_slope_inv")
    set_tid(16.0, 23.5, -8.5, -3.5, "pit_step")
    set_tid(-1.5, 18.5, -14.2, -8.5, "hurdles")

    return ParkTerrain(
        phys_heights=phys_h,
        hm_heights=hm_h,
        lava_mask=lava,
        origin_xy=(x_min, y_min),
        res=res,
        mattress_pads=mat_pads,
        hurdle_boxes=hurdle_boxes,
        hurdle_info=hurdle_info,
        zones=zones,
        terrain_id=tid,
    )


def _zone_for_xy(zones: list[ParkZone], x: float, y: float) -> str:
    for z in zones:
        if z.x_bounds[0] <= x <= z.x_bounds[1] and z.y_bounds[0] <= y <= z.y_bounds[1]:
            return f"[{z.key}] {z.name}"
    return "Walkway"


class KeyboardController:
    """Tracks held keys, cruise toggle, speed scaling, and teleport/reset requests."""

    def __init__(self, max_vx: float = 0.6, max_vy: float = 0.4, max_yaw: float = 0.8):
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_yaw = float(max_yaw)
        self.held: set[str] = set()
        self.cruise = False
        self.show_perception = True
        self.reset_requested = False
        self.teleport_zone_idx: int | None = None
        self.cmd = np.zeros(3, dtype=np.float32)

    def press(self, name: str) -> None:
        self.held.add(name)

    def release(self, name: str) -> None:
        self.held.discard(name)

    def stop(self) -> None:
        self.held.clear()
        self.cruise = False
        self.cmd[:] = 0.0

    def adjust_speed(self, delta: float) -> None:
        self.max_vx = float(np.clip(self.max_vx + delta, 0.25, 1.10))

    def toggle_cruise(self) -> None:
        self.cruise = not self.cruise

    def toggle_perception(self) -> None:
        self.show_perception = not self.show_perception

    def request_reset(self) -> None:
        self.reset_requested = True

    def request_teleport(self, zone_idx: int) -> None:
        self.teleport_zone_idx = zone_idx

    def step_command(self, alpha: float = 0.25) -> np.ndarray:
        vx = (1.0 if ("up" in self.held or self.cruise) else 0.0) - (1.0 if "down" in self.held else 0.0)
        vy = (1.0 if "strafe_l" in self.held else 0.0) - (1.0 if "strafe_r" in self.held else 0.0)
        yaw = (1.0 if "left" in self.held else 0.0) - (1.0 if "right" in self.held else 0.0)
        target = np.array([vx * self.max_vx, vy * self.max_vy, yaw * self.max_yaw], dtype=np.float32)
        self.cmd = (1.0 - alpha) * self.cmd + alpha * target
        self.cmd[np.abs(self.cmd) < 0.01] = 0.0
        return self.cmd.copy()


def _register_viewer_keybinds(viewer, ctrl: KeyboardController, num_zones: int) -> None:
    from genesis.vis.keybindings import Key, KeyAction, Keybind

    binds: list[Keybind] = []

    def add_hold(tag: str, key: Key) -> None:
        binds.append(Keybind(f"play_{tag}_press", key, KeyAction.PRESS, callback=ctrl.press, args=(tag,)))
        binds.append(Keybind(f"play_{tag}_release", key, KeyAction.RELEASE, callback=ctrl.release, args=(tag,)))

    add_hold("up", Key.UP)
    add_hold("down", Key.DOWN)
    add_hold("left", Key.LEFT)
    add_hold("right", Key.RIGHT)
    add_hold("strafe_l", Key.Q)
    add_hold("strafe_r", Key.E)

    binds.extend(
        [
            Keybind("play_stop", Key.SPACE, KeyAction.PRESS, callback=ctrl.stop),
            Keybind("play_reset", Key.R, KeyAction.PRESS, callback=ctrl.request_reset),
            Keybind("play_cruise", Key.C, KeyAction.PRESS, callback=ctrl.toggle_cruise),
            Keybind("play_perception", Key.P, KeyAction.PRESS, callback=ctrl.toggle_perception),
            Keybind("play_speed_up", Key.EQUAL, KeyAction.PRESS, callback=ctrl.adjust_speed, args=(0.1,)),
            Keybind("play_speed_dn", Key.MINUS, KeyAction.PRESS, callback=ctrl.adjust_speed, args=(-0.1,)),
            Keybind("play_speed_up2", Key.BRACKETRIGHT, KeyAction.PRESS, callback=ctrl.adjust_speed, args=(0.1,)),
            Keybind("play_speed_dn2", Key.BRACKETLEFT, KeyAction.PRESS, callback=ctrl.adjust_speed, args=(-0.1,)),
        ]
    )

    digit_keys = (Key._1, Key._2, Key._3, Key._4, Key._5, Key._6, Key._7, Key._8, Key._9, Key._0)
    for idx in range(min(num_zones, len(digit_keys))):
        key_label = "0" if idx == 9 else str(idx + 1)
        binds.append(
            Keybind(f"play_zone_{key_label}", digit_keys[idx], KeyAction.PRESS, callback=ctrl.request_teleport, args=(idx,))
        )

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
    start_zone: int = 1,
    seed: int = 42,
    headless_steps: int = 0,
    park: ParkTerrain | None = None,
    on_control_step: Callable | None = None,
    on_physics_step: Callable | None = None,
    balance_corridor_gain: bool = False,
) -> dict[str, float | int | bool]:
    import genesis as gs
    import trimesh

    config = load_config(config_path, restore_training_config=False)
    dev_name = device_str or (config.device if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy, fpm, use_fpm = _load_models(ckpt, device)
    if balance_corridor_gain and policy.extra_dim < EXTRA_OBS_DIM:
        raise ValueError("Corridor gain balancing requires a checkpoint with the 16-dimensional corridor scan.")
    policy.balance_corridor_gain = balance_corridor_gain
    saved_cfg = ckpt["config"]

    if not gs._initialized:
        gs.init(backend=gs.cuda if device.type == "cuda" else gs.cpu, logging_level="warning")

    if park is None:
        park = build_obstacle_park(res=float(config.terrain.get("hm_res", 0.04)), seed=seed)
    res = park.res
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

    mattress_xml: Path | None = None
    try:
        terrain_surface = None
        if vis:
            tex = build_terrain_texture(park.phys_heights, park.lava_mask, res)
            terrain_surface = gs.surfaces.Rough(
                diffuse_texture=gs.textures.ImageTexture(image_array=tex),
                roughness=0.85,
            )
        terrain_entity = scene.add_entity(
            gs.morphs.Terrain(
                height_field=park.phys_heights,
                horizontal_scale=res,
                vertical_scale=1.0,
                uv_scale=1.0,
                pos=(park.origin_xy[0], park.origin_xy[1], 0.0),
                visualization=vis,
            ),
            material=gs.materials.Rigid(sdf_min_res=16, sdf_max_res=16, sdf_cell_size=10.0, needs_coup=False),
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

        mattress_entity = None
        if park.mattress_pads:
            mattress_xml = _write_mattress_mjcf(park.mattress_pads)
            mattress_entity = scene.add_entity(
                gs.morphs.MJCF(file=str(mattress_xml), align=False, visualization=vis),
                surface=gs.surfaces.Rough(color=(0.24, 0.56, 0.74, 1.0), roughness=0.88) if vis else None,
            )

        hurdle_surface = gs.surfaces.Rough(color=(0.86, 0.34, 0.16, 1.0), roughness=0.72) if vis else None
        hurdle_entities = [
            scene.add_entity(
                gs.morphs.Box(pos=hpos, size=hsz, fixed=True, visualization=vis),
                surface=hurdle_surface,
            )
            for hpos, hsz in park.hurdle_boxes
        ]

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

        if mattress_entity is not None:
            pad_dofs = [j.dofs_idx_local[0] for j in mattress_entity.joints if j.dofs_idx_local]
            mattress_entity.set_dofs_kp([5500.0] * len(pad_dofs), pad_dofs)
            mattress_entity.set_dofs_kv([350.0] * len(pad_dofs), pad_dofs)
            mattress_entity.control_dofs_position(torch.zeros((1, len(pad_dofs)), device=device), pad_dofs)
            mattress_entity.set_friction(1.0)
        for he in hurdle_entities:
            he.set_friction(1.0)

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

        hm = HeightMap(
            torch.from_numpy(park.hm_heights).to(device),
            park.origin_xy,
            res,
            lava=torch.from_numpy(park.lava_mask).to(device),
            terrain_id=torch.from_numpy(park.terrain_id).to(device) if park.terrain_id is not None else None,
        )
        hm.build_support_field(
            window=float(config.terrain["field_window"]), hole_depth=float(config.terrain["field_hole"])
        )
        hm.build_edge_field()

        kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), joint_names, device)
        lo, hi = kin.soft_joint_limits(0.9)
        action_scale = torch.full((NUM_JOINTS,), ACTION_SCALE, device=device)
        valid_rfields = {f.name for f in fields(RewardConfig)}
        reward_cfg = RewardConfig(**{k: v for k, v in saved_cfg["reward"].items() if k in valid_rfields})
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
        current_zone = next((i for i, z in enumerate(park.zones) if z.key == str(start_zone)), 0)

        def place_robot(zone_idx: int) -> None:
            nonlocal a_prev, current_zone
            current_zone = zone_idx
            sx, sy, sz = park.zones[zone_idx].spawn_xyz
            qpos = robot.get_qpos().clone()
            qpos[:, base_qpos_idx] = torch.cat(
                (
                    torch.tensor([[sx, sy, sz + 0.78]], device=device, dtype=torch.float32),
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

        place_robot(current_zone)
        ctrl = KeyboardController(max_vx=speed)
        if vis and scene.viewer is not None:
            _register_viewer_keybinds(scene.viewer, ctrl, len(park.zones))
            scene.viewer.follow_entity(robot, smoothing=0.15)
            print("\n=== TGI Genesis Interactive Obstacle Park ===", flush=True)
            print("  Arrow Up/Down : Forward / Backward   |  Arrow Left/Right : Turn Left / Right", flush=True)
            print("  Q / E         : Strafe Left / Right  |  = / - (or ] / [) : Speed Up / Down", flush=True)
            print("  Space         : Stop                 |  C : Toggle Cruise  |  R : Reset", flush=True)
            print("  P             : Toggle Scan Overlay  |  1-9, 0 : Teleport to Terrain Zone", flush=True)
            for z in park.zones:
                print(f"    [{z.key}] {z.name:28s}  spawn=({z.spawn_xyz[0]:4.1f}, {z.spawn_xyz[1]:+5.1f})", flush=True)
            print("  Zone [0] Hurdles (100% 90-deg rigid Boxes):", flush=True)
            for idx_h, (cx_h, w_h, z_h) in enumerate(park.hurdle_info, 1):
                print(f"    #{idx_h:02d}  x={cx_h:5.2f}m  w={w_h*100:2.0f}cm  h={z_h*100:2.0f}cm", flush=True)
            print("=============================================\n", flush=True)

        step_count = 0
        last_status_t = 0.0
        while True:
            if headless_steps > 0:
                if step_count >= headless_steps:
                    break
                ctrl.cruise = True
            elif scene.viewer is not None and not scene.viewer.is_alive():
                break

            t0 = time.perf_counter()
            if ctrl.teleport_zone_idx is not None:
                place_robot(ctrl.teleport_zone_idx)
                ctrl.teleport_zone_idx = None
                ctrl.cmd[:] = 0.0
            if ctrl.reset_requested:
                place_robot(current_zone)
                ctrl.reset_requested = False
                ctrl.cmd[:] = 0.0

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
                    on_physics_step(robot, hurdle_entities)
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
            gz = float(hm.query(pos_t[:2].view(1, 2)).item())
            # Auto-recover if fallen or out of park bounds
            out_of_bounds = (
                px < park.origin_xy[0] + 0.5
                or px > 25.5
                or py < park.origin_xy[1] + 0.5
                or py > 10.5
            )
            fell = float(state[1][0, 2, 2].item()) < math.cos(0.75) or (pz - gz < 0.28)
            if (fell or out_of_bounds) and headless_steps <= 0:
                place_robot(current_zone)
                ctrl.cmd[:] = 0.0

            step_count += 1
            if vis:
                now = time.perf_counter()
                if now - last_status_t >= 0.25:
                    zname = _zone_for_xy(park.zones, px, py)
                    mode = "CRUISE" if ctrl.cruise else "MANUAL"
                    print(
                        f"\r[{mode:6s}] {zname:32s} | cmd=[{cmd_np[0]:+.2f}, {cmd_np[1]:+.2f}, {cmd_np[2]:+.2f}] "
                        f"| max_vx={ctrl.max_vx:.2f} | pos=({px:5.2f}, {py:+5.2f}, {pz:4.2f})   ",
                        end="",
                        flush=True,
                    )
                    last_status_t = now
                dt_rem = CONTROL_DT - (time.perf_counter() - t0)
                if dt_rem > 0:
                    time.sleep(dt_rem)

        pos_final = robot.get_pos()[0].detach().cpu().numpy()
        return {
            "steps": step_count,
            "zones": len(park.zones),
            "final_x": round(float(pos_final[0]), 2),
            "final_y": round(float(pos_final[1]), 2),
            "final_z": round(float(pos_final[2]), 2),
        }
    finally:
        if vis:
            print("", flush=True)
        scene.destroy()
        if mattress_xml is not None and mattress_xml.exists():
            mattress_xml.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive keyboard play on the 10-zone 2.5D obstacle park.")
    parser.add_argument("--config", default="config_amp.json")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (e.g. runs/.../last.pt).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--visual-mjcf", default=None, help="Optional realistic visual G1 MJCF.")
    parser.add_argument("--speed", type=float, default=0.6, help="Initial forward walk speed in m/s.")
    parser.add_argument("--zone", type=int, default=1, help="Starting zone 1..9 or 0=Hurdles (default: 1 = Flat Plaza).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless-steps", type=int, default=0, help="Run N steps without GUI (for smoke testing).")
    parser.add_argument("--balance-corridor-gain", action="store_true", help="Test the corridor first-layer gain correction.")
    args = parser.parse_args(argv)
    run_play(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        visual_mjcf=args.visual_mjcf,
        speed=args.speed,
        start_zone=args.zone,
        seed=args.seed,
        headless_steps=args.headless_steps,
        balance_corridor_gain=args.balance_corridor_gain,
    )


if __name__ == "__main__":
    main()
