"""In-process MP4 video writer for Genesis camera frames (PyAV primary, imageio fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np


def build_terrain_texture(heights: np.ndarray, lava_mask: np.ndarray, res: float) -> np.ndarray:
    """Build a crisp procedural RGB texture (H, W, 3) uint8 from heightfield, edges, grid, and pit mask.

    Aligns with Genesis's ``convert_heightfield_to_watertight_trimesh`` UVs: ``u`` along ``x`` (axis 0),
    ``v`` along ``y`` (axis 1), with image row 0 at ``v = 1`` (top).
    """
    nx, ny = heights.shape
    h = heights.astype(np.float32)

    # Subtle 0.5 m checkerboard + thin 1.0 m grid lines for clear motion/scale perception
    ix = np.floor(np.arange(nx, dtype=np.float32) * res / 0.5).astype(np.int32)[:, None]
    iy = np.floor(np.arange(ny, dtype=np.float32) * res / 0.5).astype(np.int32)[None, :]
    checker = ((ix + iy) & 1).astype(np.float32)

    # Elevation shading relative to median solid height
    solid = lava_mask < 0.5
    ref_h = float(np.median(h[solid])) if np.any(solid) else 0.0
    rel_h = np.clip((h - ref_h) / 0.8, -0.5, 1.0)

    # Edge / riser darkening so stair nosings, box edges, and stepping stone rims pop crisply
    gx = np.abs(np.gradient(h, axis=0))
    gy = np.abs(np.gradient(h, axis=1))
    slope = np.hypot(gx, gy)
    edge_shade = np.clip(slope / 0.05, 0.0, 1.0)

    # Warm concrete/slate base palette
    base_r = 0.62 + 0.10 * checker + 0.14 * rel_h
    base_g = 0.64 + 0.10 * checker + 0.12 * rel_h
    base_b = 0.68 + 0.09 * checker + 0.08 * rel_h

    # Darken vertical risers / step edges
    shade = 1.0 - 0.42 * edge_shade
    rgb = np.stack((base_r * shade, base_g * shade, base_b * shade), axis=-1)

    # Dark charcoal-blue pit floor under stepping stones for strong figure-ground contrast
    pit = lava_mask > 0.5
    if np.any(pit):
        pit_color = np.array([0.16, 0.19, 0.24], dtype=np.float32)
        rgb[pit] = pit_color * (0.92 + 0.08 * checker[pit, None])

    rgb_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    # Map (nx, ny, 3) -> (ny, nx, 3) with v=0 at bottom row to match Genesis UV convention
    return np.ascontiguousarray(np.transpose(rgb_u8, (1, 0, 2))[::-1])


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
