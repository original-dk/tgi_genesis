"""Local column geometry for G1 soles, used only by the optional impulse WM.

The nearest-column query follows the G1 3D terrain representation described in
https://github.com/leggedrobotics/terrain-grounded-imagination/tree/main/tgi_g1_3d .
An independent search for exposed vertical faces preserves walls near the floor.
"""

from __future__ import annotations

import math

import torch

from .heightmap import HeightMap, TerrainFeatures


class FootColumnField:
    RANGE = 0.12
    STEP = 0.03

    def __init__(self, hm: HeightMap, grid: torch.Tensor):
        self.hm = hm
        self.grid = grid
        # A 4 cm plank can fit between the 5 cm rows of the feature grid. Subdivide
        # for the cheap support-height lookup only, keeping WM feature sizes fixed.
        x0, x1, nx = TerrainFeatures.FOOT_X
        y0, y1, ny = TerrainFeatures.FOOT_Y
        self.support_grid = TerrainFeatures._rect((x0, x1, 2 * nx - 1), (y0, y1, 2 * ny - 1), grid.device)
        # Per sole: (distance, normal) for each point and the independent wall.
        self.feature_dim = 2 * (len(grid) + 1) * 4
        # Lightweight WM input adapter: column distances + heading-frame normals + dense support phi.
        self.wm_feature_dim = self.feature_dim + 2
        radius = math.ceil(self.RANGE / hm.res)
        offsets = torch.arange(-radius, radius + 1, device=grid.device)
        self.di, self.dj = (v.flatten() for v in torch.meshgrid(offsets, offsets, indexing="ij"))
        # Search along both grid axes. Include the current cell for shallow penetrations.
        dirs = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], device=grid.device)
        self.dirs = dirs.repeat_interleave(radius + 1, dim=0)
        self.steps = self.dirs * torch.arange(radius + 1, device=grid.device).repeat(4)[:, None]

    def _nearest(self, points, i, j):
        """One closest column per sole sample. Only the chosen distance needs a gradient."""
        hm = self.hm
        with torch.no_grad():
            ix = (i[..., None] + self.di).clamp(0, hm.nx - 1)
            iy = (j[..., None] + self.dj).clamp(0, hm.ny - 1)
            x, y, z = points.unbind(-1)
            dx = x[..., None] - (hm.ox + ix * hm.res)
            dy = y[..., None] - (hm.oy + iy * hm.res)
            dz = z[..., None] - hm.h[ix, iy]
            half = hm.res * 0.5
            sx = dx - dx.clamp(-half, half)
            sy = dy - dy.clamp(-half, half)
            horizontal = sx.square() + sy.square()
            # Inside a column use signed depth below its top, as in G1 3D.
            score = torch.where((horizontal == 0) & (dz <= 0), dz, horizontal + dz.relu().square())
            best = score.argmin(-1, keepdim=True)
            delta = torch.cat([v.gather(-1, best) for v in (sx, sy, dz.relu())], -1)
            length = delta.norm(dim=-1, keepdim=True)
            up = torch.zeros_like(delta)
            up[..., 2] = 1
            normal = torch.where(length > 0, delta / length.clamp_min(1e-9), up)
            distance = torch.where(length > 0, length, dz.gather(-1, best)).squeeze(-1)
        # Exact first derivative along the selected normal; never backprop through the search.
        distance = distance + ((points - points.detach()) * normal).sum(-1)
        return distance.clamp(-self.RANGE, self.RANGE), normal * (distance < self.RANGE)[..., None]

    def _wall(self, points, center, i, j):
        """Closest exposed face facing the sole, with signed gap and point of application."""
        hm = self.hm
        with torch.no_grad():
            dx, dy = self.dirs.unbind(-1)
            ix = (i[..., None] + self.steps[:, 0]).clamp(0, hm.nx - 1)
            iy = (j[..., None] + self.steps[:, 1]).clamp(0, hm.ny - 1)
            top = hm.h[ix, iy]
            bottom = hm.h[(ix - dx).clamp(0, hm.nx - 1), (iy - dy).clamp(0, hm.ny - 1)]
            x, y, z = points.unbind(-1)
            face = (hm.ox + ix * hm.res) * dx + (hm.oy + iy * hm.res) * dy - hm.res / 2
            gap = face - (x[..., None] * dx + y[..., None] * dy)
            center_proj = center[..., 0:1] * dx + center[..., 1:2] * dy
            valid = (
                (top - bottom > self.STEP)
                & (face >= center_proj.unsqueeze(-2))
                & (z[..., None] >= bottom - 0.01)
                & (z[..., None] < top)
                & (gap.abs() < self.RANGE)
            )
            # Choose by unsigned distance so a deep overlap cannot eclipse a closer face.
            score = gap.abs().masked_fill(~valid, torch.inf).flatten(-2)
            dist, idx = score.min(-1)
            present = dist.isfinite()
            direction = self.dirs[idx % len(self.dirs)]
            normal = torch.nn.functional.pad(-direction.float(), (0, 1)) * present[..., None]
            signed = gap.flatten(-2).gather(-1, idx[..., None]).squeeze(-1)
            signed = torch.where(present, signed, self.RANGE)
            # A square-on impact can tie across the toe. Avoid a spurious yaw moment from
            # always taking the same corner. Only average points on the selected face.
            aligned = (self.dirs == direction.unsqueeze(-2)).all(-1)
            tied = (gap - signed[..., None, None]).abs() < 1e-5
            weights = (valid & tied & aligned.unsqueeze(-2)).any(-1).float()
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        contact = center + ((points - center.unsqueeze(-2)) * weights[..., None]).sum(-2)
        phi = signed + ((contact - contact.detach()) * normal).sum(-1)
        return phi, normal, contact

    def geometry(self, center, rotation):
        points = center.unsqueeze(-2) + self.grid @ rotation[..., :, :2].transpose(-1, -2)
        if self.hm.is_flat:
            # The Genesis plane extends beyond the heightmap. Its nearest point is
            # directly below each sample, with no exposed walls anywhere.
            z = points[..., 2]
            distance = z.clamp(-self.RANGE, self.RANGE)
            normal = torch.zeros_like(points)
            normal[..., 2] = z < self.RANGE
            wall_gap = torch.full_like(center[..., 2], self.RANGE)
            wall_normal = torch.zeros_like(center)
            wall_point = center
        else:
            i, j = self.hm.nearest_indices(points[..., :2])
            distance, normal = self._nearest(points, i, j)
            wall_gap, wall_normal, wall_point = self._wall(points, center, i, j)
        # A toe crossing a tall board's footprint is not standing on its top.
        support = center.unsqueeze(-2) + self.support_grid @ rotation[..., :, :2].transpose(-1, -2)
        vertical = support[..., 2] - self.hm.query_nearest(support[..., :2])
        usable = vertical >= -self.STEP
        ground = torch.where(usable, vertical, torch.inf)
        ground = torch.where(usable.any(-1, keepdim=True), ground, vertical)
        phi = ground.gather(-1, ground.detach().argmin(-1, keepdim=True)).squeeze(-1)
        up = torch.zeros_like(center)
        up[..., 2] = 1
        return {
            "phi": phi,
            "n": up,
            "x": center,
            "foot_R": rotation,
            "wall_phi": wall_gap,
            "wall_n": wall_normal,
            "wall_x": wall_point,
            "column_d": torch.cat((distance, wall_gap.unsqueeze(-1)), -1) / self.RANGE,
            "column_n": torch.cat((normal, wall_normal.unsqueeze(-2)), -2),
        }

    def wm_features(self, center: torch.Tensor, rotation: torch.Tensor, heading_rot: torch.Tensor) -> torch.Tensor:
        """Heading-frame normalized 3D column, vertical-face, and dense-support features in [-1, 1]."""
        geo = self.geometry(center, rotation)
        d = geo["column_d"].flatten(-2)
        normals = (geo["column_n"].flatten(-3, -2) @ heading_rot).flatten(-2)
        phi = (geo["phi"] / self.RANGE).clamp(-1.0, 1.0)
        return torch.cat((d, normals, phi), dim=-1)
