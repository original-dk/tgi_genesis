"""Differentiable global 2.5D heightmap and terrain features for world model, rewards, and critic."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .g1 import NUM_TERRAIN_IDS
from .rotations import yaw_mat

NOMINAL_HEIGHT = 0.75


def _bilinear_sample(grid: torch.Tensor, xy: torch.Tensor, ox: float, oy: float, res: float) -> torch.Tensor:
    nx, ny = grid.shape
    u = ((xy[..., 0] - ox) / res).clamp(0.0, nx - 1.001)
    v = ((xy[..., 1] - oy) / res).clamp(0.0, ny - 1.001)
    i0 = u.floor().long()
    j0 = v.floor().long()
    fu = u - i0
    fv = v - j0
    g00 = grid[i0, j0]
    g10 = grid[i0 + 1, j0]
    g01 = grid[i0, j0 + 1]
    g11 = grid[i0 + 1, j0 + 1]
    return (g00 * (1.0 - fu) + g10 * fu) * (1.0 - fv) + (g01 * (1.0 - fu) + g11 * fu) * fv


class HeightMap:
    """2D heightfield on GPU/CPU with differentiable bilinear queries, support field, edge field, and lava mask."""

    def __init__(
        self,
        heights: torch.Tensor,
        origin_xy: tuple[float, float],
        res: float,
        lava: torch.Tensor | None = None,
        stair: torch.Tensor | None = None,
        terrain_id: torch.Tensor | None = None,
    ):
        self.h = heights.float()
        self.ox, self.oy = float(origin_xy[0]), float(origin_xy[1])
        self.res = float(res)
        self.nx, self.ny = self.h.shape
        self.lava = lava.float().to(self.h.device) if lava is not None else None
        self.stair = stair.float().to(self.h.device) if stair is not None else None
        self.terrain_id = terrain_id.long().to(self.h.device) if terrain_id is not None else None
        self.support: torch.Tensor | None = None
        self.edge: torch.Tensor | None = None

    def query(self, xy: torch.Tensor) -> torch.Tensor:
        """Bilinear terrain height at world xy (..., 2); differentiable w.r.t. xy."""
        return _bilinear_sample(self.h, xy, self.ox, self.oy, self.res)

    def query_nearest(self, xy: torch.Tensor) -> torch.Tensor:
        """Nearest-node terrain height at world xy (..., 2)."""
        return self.h[self.nearest_indices(xy)]

    def nearest_indices(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i = ((xy[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((xy[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        return i, j

    def build_support_field(self, window: float = 0.5, hole_depth: float = 0.25, sigma: float = 0.05) -> None:
        """Smooth map in [0, 1]: 1 on supportable surface, blurred by Gaussian(sigma) for gradient guidance."""
        kernel = max(3, round(window / self.res) | 1)
        h_cpu = self.h[None, None].cpu()
        local_top = F.max_pool2d(h_cpu, kernel, stride=1, padding=kernel // 2)
        solid = (h_cpu > local_top - hole_depth).float()
        if self.lava is not None:
            solid = solid * (1.0 - self.lava[None, None].cpu())
        radius = max(1, round(3.0 * sigma / self.res))
        xs = torch.arange(-radius, radius + 1, dtype=torch.float32) * self.res
        gauss = torch.exp(-0.5 * (xs / sigma) ** 2)
        gauss = gauss / gauss.sum()
        blurred = F.conv2d(F.pad(solid, (0, 0, radius, radius), mode="replicate"), gauss.view(1, 1, -1, 1))
        blurred = F.conv2d(F.pad(blurred, (radius, radius, 0, 0), mode="replicate"), gauss.view(1, 1, 1, -1))
        self.support = blurred[0, 0].to(self.h.device)

    def build_edge_field(self, dz: float = 0.03, radius: float = 0.04) -> None:
        """Map in [0, 1]: 1 where height changes by more than ``dz`` within ``radius`` (nosings, stone rims)."""
        kernel = 2 * max(1, round(radius / self.res)) + 1
        h_cpu = self.h[None, None].cpu()
        hi = F.max_pool2d(h_cpu, kernel, stride=1, padding=kernel // 2)
        lo = -F.max_pool2d(-h_cpu, kernel, stride=1, padding=kernel // 2)
        self.edge = ((hi - lo) > dz).float()[0, 0].to(self.h.device)

    def query_support(self, xy: torch.Tensor) -> torch.Tensor:
        if self.support is None:
            return torch.ones_like(xy[..., 0])
        return _bilinear_sample(self.support, xy, self.ox, self.oy, self.res)

    def query_edge(self, xy: torch.Tensor) -> torch.Tensor:
        if self.edge is None:
            return torch.zeros_like(xy[..., 0])
        return _bilinear_sample(self.edge, xy, self.ox, self.oy, self.res)

    def query_lava(self, xy: torch.Tensor) -> torch.Tensor:
        if self.lava is None:
            return torch.zeros_like(xy[..., 0])
        return _bilinear_sample(self.lava, xy, self.ox, self.oy, self.res)

    def query_stair(self, xy: torch.Tensor) -> torch.Tensor:
        if self.stair is None:
            return torch.zeros_like(xy[..., 0])
        return _bilinear_sample(self.stair, xy, self.ox, self.oy, self.res)

    def query_terrain_id(self, xy: torch.Tensor) -> torch.Tensor:
        """Nearest-node canonical terrain type ID in [0, NUM_TERRAIN_IDS - 1] (0 = flat if unset)."""
        if self.terrain_id is None:
            return torch.zeros(xy.shape[:-1], dtype=torch.long, device=self.h.device)
        return self.terrain_id[self.nearest_indices(xy.detach())].clamp(0, NUM_TERRAIN_IDS - 1)

    def query_terrain_onehot(self, xy: torch.Tensor) -> torch.Tensor:
        """Detached NUM_TERRAIN_IDS-dim one-hot terrain type indicator at world xy."""
        return F.one_hot(self.query_terrain_id(xy), NUM_TERRAIN_IDS).float()


class TerrainFeatures:
    """Terrain lookups around pelvis and soles for world model, rewards, terminations, and critic."""

    FOOT_X = (-0.1, 0.1, 5)  # sole spans -0.094..0.092 m around foot site
    FOOT_Y = (-0.04, 0.04, 3)
    BASE_X = (-0.3, 0.9, 7)
    BASE_Y = (-0.4, 0.4, 5)
    CRITIC_X = (-0.5, 0.9, 8)
    CRITIC_Y = (-0.4, 0.4, 5)

    def __init__(self, heightmap: HeightMap, device: str | torch.device, *, use_terrain_id: bool = False):
        self.hm = heightmap
        self.use_terrain_id = bool(use_terrain_id)
        self.foot_grid = self._rect(self.FOOT_X, self.FOOT_Y, device)
        self.base_grid = self._rect(self.BASE_X, self.BASE_Y, device)
        self.foot_center = (self.FOOT_X[2] // 2) * self.FOOT_Y[2] + self.FOOT_Y[2] // 2
        self.critic_grid = self._rect(self.CRITIC_X, self.CRITIC_Y, device)
        self.hole_grid = self._rect((-0.3, 0.3, 5), (-0.3, 0.3, 5), device)
        nf = self.foot_grid.shape[0]
        nb = self.base_grid.shape[0]
        self.wm_dim = 1 + nb + 2 * (1 + nf) + (NUM_TERRAIN_IDS if self.use_terrain_id else 0)
        self.critic_dim = self.critic_grid.shape[0]

    @staticmethod
    def _rect(x_range: tuple[float, float, int], y_range: tuple[float, float, int], device) -> torch.Tensor:
        xs = torch.linspace(*x_range, device=device)
        ys = torch.linspace(*y_range, device=device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack((gx.flatten(), gy.flatten()), dim=-1)

    @staticmethod
    def _yaw2(rotation_matrix: torch.Tensor) -> torch.Tensor:
        return yaw_mat(rotation_matrix)[..., :2, :2]

    @staticmethod
    def _points(center_xy: torch.Tensor, rot_2d: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return center_xy.unsqueeze(-2) + (rot_2d.unsqueeze(-3) @ grid.unsqueeze(-1)).squeeze(-1)

    def hole_margin(self, base_pos_w: torch.Tensor, base_rot_mat_w: torch.Tensor) -> torch.Tensor:
        """Pelvis height above highest terrain within +-0.3 m (small/negative = fallen into gap)."""
        pts = self._points(base_pos_w[..., :2], self._yaw2(base_rot_mat_w), self.hole_grid)
        heights = self.hm.query(pts)
        top = heights.gather(-1, heights.detach().argmax(-1, keepdim=True)).squeeze(-1)
        return base_pos_w[..., 2] - top

    def wm_features(
        self,
        base_pos_w: torch.Tensor,
        base_rot_mat_w: torch.Tensor,
        foot_pos_w: torch.Tensor,
        foot_rot_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (features, foot_clearance, sole_roughness, unsupported_pair)."""
        rot_2d = self._yaw2(base_rot_mat_w)
        h_base = self.hm.query(base_pos_w[..., :2])
        pelvis_height = (base_pos_w[..., 2] - h_base).unsqueeze(-1)
        base_scan = (
            self.hm.query(self._points(base_pos_w[..., :2], rot_2d, self.base_grid)) - h_base.unsqueeze(-1)
        ).clamp(-1.0, 1.0)

        pts = self._points(foot_pos_w[..., :2], self._yaw2(foot_rot_w), self.foot_grid)
        heights = self.hm.query(pts)
        h_center = heights[..., self.foot_center]
        clearance = foot_pos_w[..., 2] - h_center
        rel = (heights - h_center.unsqueeze(-1)).clamp(-1.0, 1.0)
        roughness = rel.std(-1)

        # Straight-through estimator: exact nearest-node forward, smooth bilinear backward
        h_nearest = self.hm.query_nearest(pts)
        rel_nearest = (h_nearest - h_nearest[..., self.foot_center].unsqueeze(-1)).clamp(-1.0, 1.0)
        rel_st = rel + (rel_nearest - rel).detach()
        unsupported_sole = torch.sigmoid((rel_st.abs() - 0.03) / 0.01).mean(-1)
        unsupported_field = 1.0 - self.hm.query_support(pts).mean(-1)
        unsupported = torch.stack((unsupported_sole, unsupported_field), dim=-1)

        features = torch.cat((pelvis_height, base_scan, clearance, rel.flatten(-2)), dim=-1)
        if self.use_terrain_id:
            features = torch.cat((features, self.hm.query_terrain_onehot(base_pos_w[..., :2])), dim=-1)
        return features, clearance, roughness, unsupported

    def foot_contact_geometry(self, foot_pos_w: torch.Tensor, foot_rot_w: torch.Tensor) -> dict[str, torch.Tensor]:
        """Exact sole contact geometry on heightmap for ImpulseWorldModel contact wrenches."""
        pts = self._points(foot_pos_w[..., :2], self._yaw2(foot_rot_w), self.foot_grid)
        heights = self.hm.query(pts)
        h_top = heights.gather(-1, heights.detach().argmax(-1, keepdim=True)).squeeze(-1)
        normal = torch.zeros_like(foot_pos_w)
        normal[..., 2] = 1.0
        return {"phi": foot_pos_w[..., 2] - h_top, "n": normal, "x": foot_pos_w, "foot_R": foot_rot_w}

    def critic_scan(self, base_pos_w: torch.Tensor, base_rot_mat_w: torch.Tensor) -> torch.Tensor:
        pts = self._points(base_pos_w[..., :2], self._yaw2(base_rot_mat_w), self.critic_grid)
        return (base_pos_w[..., 2, None] - self.hm.query(pts) - NOMINAL_HEIGHT).clamp(-1.0, 1.0)
