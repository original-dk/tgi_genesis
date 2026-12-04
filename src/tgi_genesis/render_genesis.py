"""Studio-quality Genesis rendering helpers, perception overlay, and in-process MP4 video writer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Self

import numpy as np
import torch


def studio_vis_options():
    """Return balanced three-point studio lighting + bright sky-slate background for Genesis Rasterizer."""
    import genesis as gs

    return gs.options.VisOptions(
        shadow=True,
        background_color=(0.82, 0.87, 0.93),
        ambient_light=(0.38, 0.40, 0.43),
        lights=[
            {"type": "directional", "dir": (0.45, -0.65, -0.95), "color": (1.00, 0.98, 0.94), "intensity": 2.6},
            {"type": "directional", "dir": (-0.70, 0.55, -0.55), "color": (0.85, 0.92, 1.00), "intensity": 1.2},
            {"type": "directional", "dir": (0.20, 0.85, -0.35), "color": (1.00, 1.00, 1.00), "intensity": 0.7},
        ],
    )


def demo_box_surface(index: int, *, is_pit_floor: bool = False):
    """Architectural warm-sandstone / slate-charcoal surface for crisp rigid-box stairs and platforms."""
    import genesis as gs

    if is_pit_floor:
        return gs.surfaces.Rough(color=(0.20, 0.24, 0.30, 1.0), roughness=0.90)
    palette = (
        (0.84, 0.80, 0.74, 1.0),
        (0.71, 0.67, 0.61, 1.0),
    )
    return gs.surfaces.Plastic(color=palette[index % 2], roughness=0.58)


def build_terrain_texture(heights: np.ndarray, lava_mask: np.ndarray, res: float) -> np.ndarray:
    """Build a crisp procedural RGB texture (H, W, 3) uint8 from heightfield, edges, grid, and pit mask.

    Aligns with Genesis's ``convert_heightfield_to_watertight_trimesh`` UVs: ``u`` along ``x`` (axis 0),
    ``v`` along ``y`` (axis 1), with image row 0 at ``v = 1`` (top).
    """
    nx, ny = heights.shape
    h = heights.astype(np.float32)

    # Subtle 0.5 m architectural tile checkerboard
    ix = np.floor(np.arange(nx, dtype=np.float32) * res / 0.5).astype(np.int32)[:, None]
    iy = np.floor(np.arange(ny, dtype=np.float32) * res / 0.5).astype(np.int32)[None, :]
    checker = ((ix + iy) & 1).astype(np.float32)

    # Elevation shading relative to median solid height
    solid = lava_mask < 0.5
    ref_h = float(np.median(h[solid])) if np.any(solid) else 0.0
    rel_h = np.clip((h - ref_h) / 0.6, -0.45, 1.0)

    # Edge / riser darkening so stair nosings, rough block faces, and stone rims pop crisply
    gx = np.abs(np.gradient(h, axis=0))
    gy = np.abs(np.gradient(h, axis=1))
    slope = np.hypot(gx, gy)
    edge_shade = np.clip(slope / 0.04, 0.0, 1.0)

    # Warm architectural limestone / sandstone base palette (higher saturation & contrast under studio lights)
    base_r = 0.72 + 0.08 * checker + 0.14 * rel_h
    base_g = 0.69 + 0.08 * checker + 0.11 * rel_h
    base_b = 0.64 + 0.07 * checker + 0.06 * rel_h

    # Crisp shadow crease on vertical step risers / edges
    shade = 1.0 - 0.45 * edge_shade
    rgb = np.stack((base_r * shade, base_g * shade, base_b * shade), axis=-1)

    # Deep slate-navy pit floor under stepping stones / gaps for strong figure-ground contrast
    pit = lava_mask > 0.5
    if np.any(pit):
        pit_color = np.array([0.16, 0.20, 0.26], dtype=np.float32)
        rgb[pit] = pit_color * (0.90 + 0.10 * checker[pit, None])

    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    # Map (nx, ny, 3) -> (ny, nx, 3) with v=0 at bottom row to match Genesis UV convention
    return np.ascontiguousarray(np.transpose(rgb_u8, (1, 0, 2))[::-1])


def draw_perception_overlay(
    scene,
    hm,
    pelvis_pos: torch.Tensor,
    pelvis_rot: torch.Tensor,
    fh_body_xy: torch.Tensor | None = None,
) -> None:
    """Draw teal 2.5D heightmap scan dots and amber FPM predicted footholds on the terrain surface."""
    scene.clear_debug_objects()
    px = float(pelvis_pos[0])
    py = float(pelvis_pos[1])
    yaw = math.atan2(float(pelvis_rot[1, 0]), float(pelvis_rot[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Forward-biased egocentric heightmap scan grid around robot (similar to LiDAR dot aesthetic)
    xs = np.linspace(-0.25, 0.95, 11, dtype=np.float32)
    ys = np.linspace(-0.45, 0.45, 9, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    lx = gx.reshape(-1)
    ly = gy.reshape(-1)
    wx = px + cy * lx - sy * ly
    wy = py + sy * lx + cy * ly

    xy_t = torch.from_numpy(np.stack((wx, wy), axis=-1)).to(hm.h.device)
    wz = hm.query(xy_t).detach().cpu().numpy()
    pts = np.stack((wx, wy, wz + 0.015), axis=-1)
    scene.draw_debug_spheres(pts, radius=0.012, color=(0.04, 0.80, 0.78, 0.92))

    # Highlight the two FPM predicted foothold targets in warm coral-amber
    if fh_body_xy is not None:
        fh_np = fh_body_xy.detach().cpu().numpy().reshape(2, 2)
        fx = px + cy * fh_np[:, 0] - sy * fh_np[:, 1]
        fy = py + sy * fh_np[:, 0] + cy * fh_np[:, 1]
        fxy_t = torch.from_numpy(np.stack((fx, fy), axis=-1).astype(np.float32)).to(hm.h.device)
        fz = hm.query(fxy_t).detach().cpu().numpy()
        fpts = np.stack((fx, fy, fz + 0.025), axis=-1)
        scene.draw_debug_spheres(fpts, radius=0.026, color=(1.0, 0.46, 0.14, 0.98))


class SmoothFollowCamera:
    """Exponentially damped third-person tracking camera for jitter-free cinematic videos."""

    def __init__(
        self,
        camera,
        *,
        offset: tuple[float, float, float] = (-2.1, 2.3, 1.05),
        alpha: float = 0.12,
    ):
        self.camera = camera
        self.offset = np.asarray(offset, dtype=np.float64)
        self.alpha = float(alpha)
        self._lookat: np.ndarray | None = None

    def update(self, target_pos: np.ndarray) -> None:
        target = np.asarray(target_pos, dtype=np.float64)
        if self._lookat is None:
            self._lookat = target.copy()
        else:
            self._lookat = (1.0 - self.alpha) * self._lookat + self.alpha * target
        self.camera.set_pose(pos=self._lookat + self.offset, lookat=self._lookat)


class GenesisVideoWriter:
    """Encode RGB frames to H.264 MP4 in-process so native rendering stays isolated from ffmpeg subprocesses."""

    def __init__(self, path: str | Path, fps: int, resolution: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.resolution = resolution
        self._use_av = False
        self._container = None
        self._stream = None
        self._writer = None

    def __enter__(self) -> Self:
        try:
            import av

            self._container = av.open(str(self.path), mode="w")
            self._stream = self._container.add_stream("libx264", rate=self.fps)
            self._stream.width, self._stream.height = self.resolution
            self._stream.pix_fmt = "yuv420p"
            self._use_av = True
        except ImportError:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(str(self.path), fps=self.fps)
        return self

    def append_data(self, rgb: np.ndarray) -> None:
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self._use_av:
            import av

            frame = av.VideoFrame.from_ndarray(rgb_u8, format="rgb24")
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        else:
            self._writer.append_data(rgb_u8)

    def __exit__(self, *args) -> None:
        if self._use_av:
            try:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            finally:
                self._container.close()
        elif self._writer is not None:
            self._writer.close()
