"""Procedural 2.5D terrain grid generator shared identically by Genesis physics and TGI HeightMap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .heightmap import HeightMap

LAVA_DZ = 0.10
STAIR_TERRAINS = ("pyramid_stairs", "pyramid_stairs_inv")


@dataclass
class TerrainGrid:
    """Generated 2.5D terrain grid with heightfield array, tile origins, column types, lava mask, and stair mask."""

    heights: np.ndarray  # (NX, NY) float32 world z
    lava_mask: np.ndarray  # (NX, NY) float32 in {0, 1}
    origin_xy: tuple[float, float]
    res: float
    tile_size: tuple[float, float]
    terrain_origins: np.ndarray  # (num_rows, num_cols, 3) world xyz of tile centers
    col_type: np.ndarray  # (num_cols,) int64 terrain type index per column
    terrain_names: tuple[str, ...]
    proportions: np.ndarray  # (num_types,) float32
    stair_mask: np.ndarray | None = None  # (NX, NY) float32 in {0, 1} for pyramid_stairs / pyramid_stairs_inv
    hurdle_kind: np.ndarray | None = None  # uint8, 1 = 4 cm plank, 2 = 12 cm ridge
    phys_heights: np.ndarray | None = None  # Optional finer physics heightfield (e.g. 2cm flat-top planks)
    phys_res: float | None = None  # Resolution of phys_heights (defaults to res)

    def to_heightmap(
        self,
        device: str | torch.device,
        field_window: float = 0.5,
        field_hole: float = 0.25,
    ) -> HeightMap:
        hm = HeightMap(
            torch.from_numpy(self.heights).to(device=device, dtype=torch.float32),
            self.origin_xy,
            self.res,
            lava=torch.from_numpy(self.lava_mask).to(device=device, dtype=torch.float32),
            stair=(
                torch.from_numpy(self.stair_mask).to(device=device, dtype=torch.float32)
                if self.stair_mask is not None
                else None
            ),
        )
        hm.build_support_field(window=field_window, hole_depth=field_hole)
        hm.build_edge_field()
        return hm


def stone_rects(
    difficulty: float,
    size: tuple[float, float],
    rng: np.random.Generator,
    width_range: tuple[float, float] = (0.6, 0.2),
    gap_range: tuple[float, float] = (0.02, 0.25),
    height_limit: tuple[float, float] = (0.0, 0.05),
    width_jitter: float = 0.05,
    gap_jitter: float = 0.03,
    transpose: bool = False,
) -> list[tuple[float, float, float, float, float]]:
    """Staggered stepping-stone rectangles (x0, x1, y0, y1, top_z) covering [0, size[0]] x [0, size[1]]."""
    def lerp(bounds: tuple[float, float]) -> float:
        return bounds[0] + difficulty * (bounds[1] - bounds[0])

    width = max(lerp(width_range) + rng.uniform(-width_jitter, width_jitter), min(width_range))
    gap = min(max(lerp(gap_range) + rng.uniform(-gap_jitter, gap_jitter), 0.0), max(gap_range))
    hmax = max(lerp(height_limit), 0.0)
    sx, sy = (size[1], size[0]) if transpose else size
    rects: list[tuple[float, float, float, float, float]] = []
    y = 0.0
    while y < sy - 1e-6:
        y1 = min(sy, y + width)
        x = rng.uniform(0.0, width)
        if x - gap > 1e-6:
            rects.append((0.0, x - gap, y, y1, rng.uniform(-hmax, hmax)))
        while x < sx - 1e-6:
            rects.append((x, min(sx, x + width), y, y1, rng.uniform(-hmax, hmax)))
            x += width + gap
        y += width + gap
    if transpose:
        rects = [(y0, y1, x0, x1, z) for x0, x1, y0, y1, z in rects]
    return rects


def _tile_coords(nx: int, ny: int, res: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(nx, dtype=np.float32) * res
    ys = np.arange(ny, dtype=np.float32) * res
    return np.meshgrid(xs, ys, indexing="ij")


def _pyramid_stairs_tile(
    nx: int, ny: int, res: float, difficulty: float, inverted: bool = False
) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    step_height = 0.10 + difficulty * (0.25 - 0.10)
    step_width = 0.25 + difficulty * (0.30 - 0.25)
    platform_half = 1.0
    border = 1.0
    dist_edge = np.minimum(np.minimum(xx, sx - xx), np.minimum(yy, sy - yy))
    dist_center = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
    max_steps = max(1, int((min(cx, cy) - border - platform_half) / step_width))
    ring = np.floor(np.maximum(dist_edge - border, 0.0) / step_width)
    ring = np.clip(ring, 0.0, float(max_steps))
    ring = np.where(dist_center <= platform_half, float(max_steps), ring)
    z = ring * step_height
    if inverted:
        z = -z
    center_z = float(max_steps * step_height * (-1.0 if inverted else 1.0))
    return z.astype(np.float32), center_z


def _boxes_tile(
    nx: int, ny: int, res: float, difficulty: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    grid_w = 0.45
    max_h = 0.05 + difficulty * (0.30 - 0.05)
    gx = int(np.ceil(sx / grid_w)) + 1
    gy = int(np.ceil(sy / grid_w)) + 1
    cell_h = rng.uniform(0.0, max_h, size=(gx, gy)).astype(np.float32)
    ix = np.clip((xx / grid_w).astype(np.int32), 0, gx - 1)
    iy = np.clip((yy / grid_w).astype(np.int32), 0, gy - 1)
    z = cell_h[ix, iy]
    platform = (np.abs(xx - cx) <= 1.0) & (np.abs(yy - cy) <= 1.0)
    z = np.where(platform, 0.0, z)
    return z.astype(np.float32), 0.0


def _random_rough_tile(
    nx: int, ny: int, res: float, difficulty: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    noise_max = 0.02 + difficulty * (0.10 - 0.02)
    noise_step = 0.02
    # Official symmetric [-noise_max, +noise_max] rough grid (peak-to-peak 4..20cm) with central 2m x 2m flat spawn platform
    coarse_step = max(1, round(0.10 / res))
    cx_n = (nx + coarse_step - 1) // coarse_step + 1
    cy_n = (ny + coarse_step - 1) // coarse_step + 1
    levels = max(1, round(2.0 * noise_max / noise_step))
    coarse = rng.integers(-levels // 2, levels // 2 + 1, size=(cx_n, cy_n)).astype(np.float32) * noise_step
    ix = np.arange(nx) // coarse_step
    iy = np.arange(ny) // coarse_step
    z = coarse[ix[:, None], iy[None, :]]
    platform = (np.abs(xx - cx) <= 1.0) & (np.abs(yy - cy) <= 1.0)
    z = np.where(platform, 0.0, z)
    border_cells = max(1, round(0.25 / res))
    z[:border_cells, :] = 0.0
    z[-border_cells:, :] = 0.0
    z[:, :border_cells] = 0.0
    z[:, -border_cells:] = 0.0
    return z.astype(np.float32), 0.0


def _upsample_flat_top_2x(h: np.ndarray, step_thresh: float = 0.03) -> np.ndarray:
    """2x-refine a heightfield (e.g. 4cm -> 2cm) preserving exact flat tops on thin planks/steps & smooth ramps."""
    nx, ny = h.shape
    out = np.empty((2 * nx - 1, 2 * ny - 1), dtype=np.float32)
    out[0::2, 0::2] = h
    # X-midpoints: take max across steep edges (>3cm) so a 1-node 4cm plank becomes a crisp 4cm flat top + 81-deg wall
    hx0, hx1 = h[:-1, :], h[1:, :]
    out[1::2, 0::2] = np.where(np.abs(hx1 - hx0) > step_thresh, np.maximum(hx0, hx1), 0.5 * (hx0 + hx1))
    # Y-midpoints
    hy0, hy1 = h[:, :-1], h[:, 1:]
    out[0::2, 1::2] = np.where(np.abs(hy1 - hy0) > step_thresh, np.maximum(hy0, hy1), 0.5 * (hy0 + hy1))
    # Cell-center midpoints (2x2 corners)
    c00, c10, c01, c11 = h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]
    c_max = np.maximum(np.maximum(c00, c10), np.maximum(c01, c11))
    c_min = np.minimum(np.minimum(c00, c10), np.minimum(c01, c11))
    out[1::2, 1::2] = np.where((c_max - c_min) > step_thresh, c_max, 0.25 * (c00 + c10 + c01 + c11))
    return out


def _hurdles_tile(
    nx: int, ny: int, res: float, difficulty: float, rng: np.random.Generator,
    hurdle_kind: np.ndarray | None = None,
    thin_only: bool = False,
    max_h: float = 0.12,
    hurdle_spacing: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float]:
    """Concentric vertical hurdles (4cm thin planks & optional 12cm ridges) around a 2m x 2m flat spawn platform."""
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    h = float(0.04 + difficulty * (max_h - 0.04))
    d = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
    z = np.zeros((nx, ny), dtype=np.float32)
    max_r = min(cx, cy) - 0.30
    thin_first = bool(rng.integers(2))
    if hurdle_spacing is not None:
        lo, hi = float(hurdle_spacing[0]), float(hurdle_spacing[1])
        if not (0.0 < lo <= hi):
            raise ValueError(f"hurdle_spacing must satisfy 0 < lo <= hi, got {hurdle_spacing}")
        base_radii: list[float] = []
        r = 1.15
        while r <= max_r:
            base_radii.append(r)
            r += float(rng.uniform(lo, hi))
    else:
        base_radii = [1.15, 1.70, 2.25, 2.80, 3.35]
    for k, base_r in enumerate(base_radii):
        r0 = base_r + float(rng.uniform(-0.06, 0.06))
        thin = True if thin_only else ((k % 2 == 0) == thin_first)
        w = 0.04 if thin else 0.12
        if r0 + w <= max_r:
            strip = (d >= r0) & (d <= r0 + w + 1e-5)
            z[strip] = h
            if hurdle_kind is not None:
                hurdle_kind[strip] = 1 if thin else 2
    platform = (np.abs(xx - cx) <= 1.0) & (np.abs(yy - cy) <= 1.0)
    z = np.where(platform, 0.0, z)
    return z.astype(np.float32), 0.0


def _pyramid_slope_tile(
    nx: int, ny: int, res: float, difficulty: float, inverted: bool = False
) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    slope = difficulty * 0.55
    border = 0.25
    platform_half = 1.0
    dist_edge = np.minimum(np.minimum(xx, sx - xx), np.minimum(yy, sy - yy))
    max_run = max(0.1, min(cx, cy) - border - platform_half)
    run = np.clip(dist_edge - border, 0.0, max_run)
    z = run * slope
    if inverted:
        z = -z
    center_z = float(max_run * slope * (-1.0 if inverted else 1.0))
    return z.astype(np.float32), center_z


def _stepping_stones_tile(
    nx: int,
    ny: int,
    res: float,
    difficulty: float,
    rng: np.random.Generator,
    flat_tops: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    prog_diff = difficulty**1.5
    depth = float(rng.uniform(0.15, 2.0))
    z = np.full((nx, ny), -depth, dtype=np.float32)

    height_limit = (0.0, 0.0) if flat_tops else (0.0, 0.05)
    rects = stone_rects(
        prog_diff,
        (sx, sy),
        rng,
        width_range=(0.6, 0.2),
        gap_range=(0.02, 0.25),
        height_limit=height_limit,
        width_jitter=0.05,
        gap_jitter=0.03,
        transpose=bool(rng.integers(2)),
    )
    a = 1.0  # half of 2.0 m start platform
    for x0, x1, y0, y1, top in rects:
        if x0 < cx + a and x1 > cx - a and y0 < cy + a and y1 > cy - a:
            top = 0.0
        i0 = max(0, int(np.floor(x0 / res)))
        i1 = min(nx, int(np.ceil(x1 / res)) + 1)
        j0 = max(0, int(np.floor(y0 / res)))
        j1 = min(ny, int(np.ceil(y1 / res)) + 1)
        z[i0:i1, j0:j1] = np.maximum(z[i0:i1, j0:j1], top)

    platform = (np.abs(xx - cx) <= a) & (np.abs(yy - cy) <= a)
    z = np.where(platform, 0.0, z)
    lava = (z < -LAVA_DZ).astype(np.float32)
    return z.astype(np.float32), 0.0, lava


def _pit_tile(nx: int, ny: int, res: float, difficulty: float) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    pit_depth = 0.10 + difficulty * (0.40 - 0.10)
    gap_w = 0.10 + difficulty * (0.40 - 0.10)
    pit_half = 3.5 / 2.0
    ground_w = 0.6
    d = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
    z = np.zeros((nx, ny), dtype=np.float32)
    # Central platform at 0, surrounded by a gap of depth 1.0 m, then pit floor
    in_gap = (d > pit_half - ground_w - gap_w) & (d <= pit_half - ground_w)
    in_rim = (d > pit_half - ground_w) & (d <= pit_half)
    z = np.where(in_gap, -1.0, z)
    z = np.where(in_rim, pit_depth, z)
    return z.astype(np.float32), 0.0


def _pit_step_tile(nx: int, ny: int, res: float, difficulty: float) -> tuple[np.ndarray, float]:
    xx, yy = _tile_coords(nx, ny, res)
    sx, sy = (nx - 1) * res, (ny - 1) * res
    cx, cy = sx / 2.0, sy / 2.0
    depth = 0.05 + difficulty * (0.40 - 0.05)
    inside = (np.abs(xx - cx) <= 1.0) & (np.abs(yy - cy) <= 1.0)
    z = np.where(inside, -depth, 0.0).astype(np.float32)
    return z, float(-depth)


def _allocate_columns(
    num_cols: int, stones_share: float, pit_step: float, hurdle_cols: int = 0
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Allocate columns across terrain types, matching upstream ``isaac_terrains_cfg``."""
    base_weights = {
        "pyramid_stairs": 0.15,
        "pyramid_stairs_inv": 0.15,
        "boxes": 0.15,
        "random_rough": 0.05,
        "hf_pyramid_slope": 0.075,
        "hf_pyramid_slope_inv": 0.05,
        "flat": 0.025,
        "pit": 0.05,
    }
    names = list(base_weights.keys()) + ["stepping_stones", "stepping_stones_flat"]
    if pit_step > 0:
        names.append("pit_step")
    n_hurdles = max(0, int(hurdle_cols))
    if n_hurdles > 0:
        names.append("hurdles")

    n_stones = round(stones_share * num_cols)
    total_cols = num_cols + (1 if pit_step > 0 else 0)
    n_flat_stones = n_stones // 2
    n_rough_stones = n_stones - n_flat_stones

    others = list(base_weights.keys())
    if pit_step > 0:
        others.append("pit_step")
    if total_cols < n_stones + len(others):
        # Small test grids: distribute proportionally across available columns
        col_types = np.arange(total_cols + n_hurdles) % len(names)
        counts = np.bincount(col_types, minlength=len(names)).astype(np.float32)
        return names, col_types.astype(np.int64), counts / counts.sum()

    weights = np.array([base_weights.get(k, pit_step) for k in others], dtype=np.float64)
    free = total_cols - n_stones - len(others)
    share = weights / weights.sum() * free
    counts_other = 1 + np.floor(share).astype(int)
    rem = free - int(np.floor(share).sum())
    if rem > 0:
        for idx in np.argsort(-(share - np.floor(share)))[:rem]:
            counts_other[idx] += 1

    col_list: list[int] = []
    name_to_idx = {name: i for i, name in enumerate(names)}
    for name, count in zip(others, counts_other):
        col_list.extend([name_to_idx[name]] * int(count))
    col_list.extend([name_to_idx["stepping_stones"]] * int(n_rough_stones))
    col_list.extend([name_to_idx["stepping_stones_flat"]] * int(n_flat_stones))
    if n_hurdles > 0:
        col_list.extend([name_to_idx["hurdles"]] * n_hurdles)

    col_type = np.array(col_list, dtype=np.int64)
    proportions = np.bincount(col_type, minlength=len(names)).astype(np.float32) / len(col_type)
    return names, col_type, proportions


def _build_tile(
    terrain_name: str,
    nx: int,
    ny: int,
    res: float,
    difficulty: float,
    rng: np.random.Generator,
    hurdle_kind: np.ndarray | None = None,
    hurdle_max_h: float = 0.12,
    hurdle_spacing: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    lava: np.ndarray | None = None
    if terrain_name == "flat":
        tile = np.zeros((nx, ny), dtype=np.float32)
        center_z = 0.0
    elif terrain_name == "pyramid_stairs":
        tile, center_z = _pyramid_stairs_tile(nx, ny, res, difficulty, inverted=False)
    elif terrain_name == "pyramid_stairs_inv":
        tile, center_z = _pyramid_stairs_tile(nx, ny, res, difficulty, inverted=True)
    elif terrain_name == "boxes":
        tile, center_z = _boxes_tile(nx, ny, res, difficulty, rng)
    elif terrain_name == "random_rough":
        tile, center_z = _random_rough_tile(nx, ny, res, difficulty, rng)
    elif terrain_name == "hurdles":
        tile, center_z = _hurdles_tile(nx, ny, res, difficulty, rng, hurdle_kind, max_h=hurdle_max_h)
    elif terrain_name == "thin_hurdles":
        tile, center_z = _hurdles_tile(
            nx, ny, res, difficulty, rng, hurdle_kind, thin_only=True,
            max_h=hurdle_max_h, hurdle_spacing=hurdle_spacing,
        )
    elif terrain_name == "hf_pyramid_slope":
        tile, center_z = _pyramid_slope_tile(nx, ny, res, difficulty, inverted=False)
    elif terrain_name == "hf_pyramid_slope_inv":
        tile, center_z = _pyramid_slope_tile(nx, ny, res, difficulty, inverted=True)
    elif terrain_name == "stepping_stones":
        tile, center_z, lava = _stepping_stones_tile(nx, ny, res, difficulty, rng, flat_tops=False)
    elif terrain_name == "stepping_stones_flat":
        tile, center_z, lava = _stepping_stones_tile(nx, ny, res, difficulty, rng, flat_tops=True)
    elif terrain_name == "pit":
        tile, center_z = _pit_tile(nx, ny, res, difficulty)
    elif terrain_name == "pit_step":
        tile, center_z = _pit_step_tile(nx, ny, res, difficulty)
    else:
        raise ValueError(f"Unknown terrain type: {terrain_name}")
    return tile, center_z, lava


def generate_single_terrain(
    terrain_name: str,
    difficulty: float = 0.25,
    size: tuple[float, float] = (8.0, 8.0),
    border_width: float = 2.0,
    hm_res: float = 0.04,
    seed: int = 0,
    hurdle_max_h: float = 0.12,
    hurdle_spacing: tuple[float, float] | None = None,
    phys_res: float | None = None,
) -> TerrainGrid:
    """Generate a lightweight single-tile TerrainGrid for fast visualization or focused evaluation."""
    rng = np.random.default_rng(seed)
    sx, sy = float(size[0]), float(size[1])
    tile_nx = round(sx / hm_res)
    tile_ny = round(sy / hm_res)
    border_n = round(border_width / hm_res)
    total_nx = tile_nx + 2 * border_n + 1
    total_ny = tile_ny + 2 * border_n + 1
    heights = np.zeros((total_nx, total_ny), dtype=np.float32)
    lava_mask = np.zeros((total_nx, total_ny), dtype=np.float32)
    stair_mask = np.zeros((total_nx, total_ny), dtype=np.float32)

    tile, center_z, lava = _build_tile(terrain_name, tile_nx + 1, tile_ny + 1, hm_res, difficulty, rng, hurdle_max_h=hurdle_max_h)
    heights[border_n : border_n + tile_nx + 1, border_n : border_n + tile_ny + 1] = tile
    if lava is not None:
        lava_mask[border_n : border_n + tile_nx + 1, border_n : border_n + tile_ny + 1] = lava
    if terrain_name in STAIR_TERRAINS:
        stair_mask[border_n : border_n + tile_nx + 1, border_n : border_n + tile_ny + 1] = 1.0

    origin_x = -sx / 2.0 - border_n * hm_res
    origin_y = -sy / 2.0 - border_n * hm_res
    terrain_origins = np.array([[[0.0, 0.0, center_z]]], dtype=np.float32)
    refine = phys_res is not None and phys_res < hm_res
    if refine and abs(phys_res - hm_res / 2) > 1e-6:
        raise ValueError("Only 2x terrain refinement is supported")
    return TerrainGrid(
        heights=heights,
        lava_mask=lava_mask,
        origin_xy=(origin_x, origin_y),
        res=hm_res,
        tile_size=(sx, sy),
        terrain_origins=terrain_origins,
        col_type=np.array([0], dtype=np.int64),
        terrain_names=(terrain_name,),
        proportions=np.array([1.0], dtype=np.float32),
        stair_mask=stair_mask,
        phys_heights=_upsample_flat_top_2x(heights) if refine else None,
        phys_res=phys_res if refine else None,
    )


def generate_terrain_grid(
    size: tuple[float, float] = (8.0, 8.0),
    border_width: float = 8.0,
    num_rows: int = 10,
    num_cols: int = 20,
    hm_res: float = 0.04,
    stones_share: float = 0.6,
    pit_step: float = 0.05,
    seed: int = 0,
    flat_only: bool = False,
    stairs_only: bool = False,
    hurdle_only: bool = False,
    thin_plank_only: bool = False,
    flat_share: float = 0.3,
    hurdle_cols: int = 0,
    hurdle_max_h: float = 0.12,
    hurdle_spacing: tuple[float, float] | None = None,
    phys_res: float | None = None,
    track_hurdles: bool = False,
) -> TerrainGrid:
    """Generate a curriculum grid of 2.5D terrains at resolution ``hm_res``."""
    rng = np.random.default_rng(seed)
    sx, sy = float(size[0]), float(size[1])
    tile_nx = round(sx / hm_res)
    tile_ny = round(sy / hm_res)
    border_n = round(border_width / hm_res)

    if flat_only:
        terrain_names = ["flat"]
        col_type = np.zeros(num_cols, dtype=np.int64)
        proportions = np.ones(1, dtype=np.float32)
    elif stairs_only:
        terrain_names = ["pyramid_stairs", "pyramid_stairs_inv", "flat"]
        n_flat = max(1, round(0.2 * num_cols))
        n_up = (num_cols - n_flat) // 2
        n_dn = num_cols - n_flat - n_up
        col_type = np.array([0] * n_dn + [1] * n_up + [2] * n_flat, dtype=np.int64)
        proportions = np.array([n_dn, n_up, n_flat], dtype=np.float32) / float(num_cols)
    elif thin_plank_only:
        if not 0.0 < flat_share < 1.0:
            raise ValueError(f"flat_share must be in (0, 1), got {flat_share}")
        terrain_names = ["thin_hurdles", "flat"]
        n_flat = max(1, round(flat_share * num_cols))
        n_thin = max(1, num_cols - n_flat)
        col_type = np.array([0] * n_thin + [1] * n_flat, dtype=np.int64)
        proportions = np.array([n_thin, n_flat], dtype=np.float32) / float(len(col_type))
    elif hurdle_only:
        terrain_names = ["hurdles", "random_rough", "flat"]
        n_flat = max(1, round(0.3 * num_cols))
        n_rough = max(1, round(0.2 * num_cols))
        n_hurdle = max(1, num_cols - n_flat - n_rough)
        col_type = np.array([0] * n_hurdle + [1] * n_rough + [2] * n_flat, dtype=np.int64)
        proportions = np.array([n_hurdle, n_rough, n_flat], dtype=np.float32) / float(len(col_type))
    else:
        terrain_names, col_type, proportions = _allocate_columns(num_cols, stones_share, pit_step, hurdle_cols=hurdle_cols)

    actual_cols = len(col_type)
    total_nx = num_rows * tile_nx + 2 * border_n + 1
    total_ny = actual_cols * tile_ny + 2 * border_n + 1
    heights = np.zeros((total_nx, total_ny), dtype=np.float32)
    lava_mask = np.zeros((total_nx, total_ny), dtype=np.float32)
    stair_mask = np.zeros((total_nx, total_ny), dtype=np.float32)
    hurdle_kind = np.zeros((total_nx, total_ny), dtype=np.uint8) if track_hurdles else None

    origin_x = -(num_rows * sx) / 2.0 - border_n * hm_res
    origin_y = -(actual_cols * sy) / 2.0 - border_n * hm_res
    terrain_origins = np.zeros((num_rows, actual_cols, 3), dtype=np.float32)

    for row in range(num_rows):
        difficulty = (row + 0.5) / max(num_rows, 1)
        for col in range(actual_cols):
            t_name = terrain_names[int(col_type[col])]
            x0 = border_n + row * tile_nx
            y0 = border_n + col * tile_ny
            region = (slice(x0, x0 + tile_nx + 1), slice(y0, y0 + tile_ny + 1))
            tile, center_z, lava = _build_tile(
                t_name, tile_nx + 1, tile_ny + 1, hm_res, difficulty, rng,
                hurdle_kind[region] if hurdle_kind is not None else None,
                hurdle_max_h=hurdle_max_h,
                hurdle_spacing=hurdle_spacing,
            )
            heights[region] = tile
            if lava is not None:
                lava_mask[x0 : x0 + tile_nx + 1, y0 : y0 + tile_ny + 1] = lava
            if t_name in STAIR_TERRAINS:
                stair_mask[x0 : x0 + tile_nx + 1, y0 : y0 + tile_ny + 1] = 1.0

            center_x = origin_x + (x0 + tile_nx / 2.0) * hm_res
            center_y = origin_y + (y0 + tile_ny / 2.0) * hm_res
            terrain_origins[row, col] = (center_x, center_y, center_z)

    p_heights: np.ndarray | None = None
    p_res: float | None = None
    if phys_res is not None and phys_res < hm_res - 1e-6:
        ratio = round(hm_res / phys_res)
        if ratio != 2 or abs(hm_res / 2.0 - phys_res) > 1e-6:
            raise ValueError(f"phys_res must equal hm_res or hm_res/2, got phys_res={phys_res}, hm_res={hm_res}")
        p_heights = _upsample_flat_top_2x(heights)
        p_res = float(phys_res)

    return TerrainGrid(
        heights=heights,
        lava_mask=lava_mask,
        origin_xy=(origin_x, origin_y),
        res=hm_res,
        tile_size=(sx, sy),
        terrain_origins=terrain_origins,
        col_type=col_type,
        terrain_names=tuple(terrain_names),
        proportions=proportions,
        stair_mask=stair_mask,
        hurdle_kind=hurdle_kind,
        phys_heights=p_heights,
        phys_res=p_res,
    )
