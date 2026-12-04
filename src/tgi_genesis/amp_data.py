"""BONES-SEED G1 CSV motion preprocessing and GPU-resident AMP transition dataset.

Converts 120 Hz BONES-SEED G1 CSV files (cm, degrees, xyz Euler) into 50 Hz (dt=0.02 s)
terrain-invariant 66-dim AMP transition pairs ``(o_t, o_{t+1})`` where:
    o_amp = [q (29), qd (29), g_b (3), v_b_xy (2), w_b (3)]
matching ``mdp.amp_obs(state)`` exactly.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .g1 import CONTROL_DT, G1_JOINT_NAMES, NUM_JOINTS

AMP_OBS_DIM = NUM_JOINTS + NUM_JOINTS + 3 + 2 + 3  # 66

# Curated clean moving locomotion clips from BONES-SEED (each paired with *_M.csv mirror).
# Standing (idle_loop) is intentionally excluded so AMP never rewards standing still under walking commands.
DEFAULT_BONES_SEED_CLIPS: tuple[str, ...] = (
    "220713/walk_forward_start_001__A021.csv",
    "220713/walk_forward_loop_001__A021.csv",
    "220713/walk_forward_loop_002__A021.csv",
    "220713/walk_forward_stop_001__A021.csv",
    "220713/walk_backward_loop_001__A021.csv",
    "220713/walk_sideway_045_loop_001__A021.csv",
    "221010/walk_arc_cw_loop_001__A046.csv",
    "221010/turn_walk_360_002__A046.csv",
    "221010/idle_turn_360_001__A046.csv",
    "220713/jog_forward_start_001__A021.csv",
    "220713/jog_forward_loop_001__A021.csv",
    "220713/jog_forward_stop_001__A021.csv",
    "221010/jog_arc_cw_loop_001__A045.csv",
)


def _trim_active_window(
    pos_m: np.ndarray,
    eul_deg: np.ndarray,
    *,
    src_fps: float,
    is_idle: bool,
    margin_s: float = 0.20,
) -> tuple[int, int]:
    """Trim dead stationary lead-in / lead-out from locomotion clips while keeping idle clips intact."""
    n = len(pos_m)
    if is_idle or n < 20:
        return 0, n
    v_xy = np.linalg.norm(np.diff(pos_m[:, :2], axis=0), axis=1) * src_fps
    yaw = np.unwrap(np.deg2rad(eul_deg[:, 2]))
    wz = np.abs(np.diff(yaw)) * src_fps
    active = (v_xy > 0.15) | (wz > 0.25)
    idx = np.flatnonzero(active)
    if len(idx) < 10:
        return 0, n
    margin = int(round(margin_s * src_fps))
    lo = max(0, int(idx[0]) - margin)
    hi = min(n, int(idx[-1]) + 2 + margin)
    return lo, hi


def load_bones_seed_csv(
    csv_path: Path,
    *,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
    trim: bool = True,
) -> np.ndarray:
    """Load one BONES-SEED G1 CSV and return 50 Hz 66-dim ``o_amp`` array of shape ``(T, 66)``."""
    with csv_path.open("r", encoding="utf-8") as f:
        header = [c.strip() for c in f.readline().split(",")]
    expected = [f"{name}_dof" for name in G1_JOINT_NAMES]
    if header[7 : 7 + NUM_JOINTS] != expected:
        raise ValueError(f"Unexpected joint column order in {csv_path}: {header[7:12]}...")

    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 7 + NUM_JOINTS:
        raise ValueError(f"Invalid CSV shape {raw.shape} in {csv_path}")

    pos_m = raw[:, 1:4] / 100.0
    eul_deg = raw[:, 4:7]
    q_rad = np.deg2rad(raw[:, 7 : 7 + NUM_JOINTS])

    is_idle = "idle_loop" in csv_path.stem.lower()
    if trim:
        lo, hi = _trim_active_window(pos_m, eul_deg, src_fps=src_fps, is_idle=is_idle)
        pos_m, eul_deg, q_rad = pos_m[lo:hi], eul_deg[lo:hi], q_rad[lo:hi]

    n_src = len(pos_m)
    dur = (n_src - 1) / src_fps
    n_tgt = max(2, int(math.floor(dur * target_fps)) + 1) if (dur > 0) else 2
    t_src = np.arange(n_src, dtype=np.float64) / src_fps
    t_tgt = np.linspace(0.0, (n_tgt - 1) / target_fps, n_tgt)
    t_tgt = np.clip(t_tgt, 0.0, t_src[-1])

    # Resample positions and joints linearly, root orientation via SLERP
    pos_50 = np.stack([np.interp(t_tgt, t_src, pos_m[:, k]) for k in range(3)], axis=-1)
    q_50 = np.stack([np.interp(t_tgt, t_src, q_rad[:, k]) for k in range(NUM_JOINTS)], axis=-1)
    rot_src = Rotation.from_euler("xyz", eul_deg, degrees=True)
    rot_50 = Slerp(t_src, rot_src)(t_tgt)
    R_50 = rot_50.as_matrix()  # (T, 3, 3)

    dt = 1.0 / target_fps
    lin_vel_w = np.gradient(pos_50, dt, axis=0)
    qd_50 = np.gradient(q_50, dt, axis=0)

    # Exact SO(3) body-frame angular velocity from consecutive rotations
    dR = np.einsum("tij,tjk->tik", R_50[:-1].transpose(0, 2, 1), R_50[1:])
    ang_vel_b = np.zeros((n_tgt, 3), dtype=np.float64)
    ang_vel_b[:-1] = Rotation.from_matrix(dR).as_rotvec() / dt
    ang_vel_b[-1] = ang_vel_b[-2]

    lin_vel_b = np.einsum("tji,tj->ti", R_50, lin_vel_w)
    g_b = -R_50[:, 2, :]

    o_amp = np.concatenate((q_50, qd_50, g_b, lin_vel_b[:, :2], ang_vel_b), axis=-1)
    return o_amp.astype(np.float32)


def build_amp_dataset(
    src_root: str | Path,
    out_path: str | Path,
    *,
    clips: tuple[str, ...] = DEFAULT_BONES_SEED_CLIPS,
    include_mirrored: bool = True,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
) -> dict[str, float | int | str]:
    """Pack curated BONES-SEED CSVs into a compact 50 Hz AMP transition ``.npz`` file."""
    root = Path(src_root)
    obs_t_list: list[np.ndarray] = []
    obs_next_list: list[np.ndarray] = []
    clip_names: list[str] = []
    clip_lengths: list[int] = []

    for rel in clips:
        paths = [root / rel]
        if include_mirrored:
            mp = paths[0].with_name(paths[0].stem + "_M.csv")
            if mp.exists():
                paths.append(mp)
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing BONES-SEED CSV: {p}")
            seq = load_bones_seed_csv(p, src_fps=src_fps, target_fps=target_fps, trim=True)
            if len(seq) < 2:
                continue
            obs_t_list.append(seq[:-1])
            obs_next_list.append(seq[1:])
            clip_names.append(str(p.relative_to(root)).replace("\\", "/"))
            clip_lengths.append(len(seq) - 1)

    obs_t = np.concatenate(obs_t_list, axis=0)
    obs_next = np.concatenate(obs_next_list, axis=0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        obs_t=obs_t,
        obs_next=obs_next,
        clip_names=np.asarray(clip_names),
        clip_lengths=np.asarray(clip_lengths, dtype=np.int32),
        fps=np.float32(target_fps),
        amp_obs_dim=np.int32(AMP_OBS_DIM),
    )
    v_norm = np.linalg.norm(obs_t[:, 2 * NUM_JOINTS + 3 : 2 * NUM_JOINTS + 5], axis=-1)
    return {
        "out": str(out),
        "num_clips": len(clip_names),
        "num_transitions": int(len(obs_t)),
        "duration_s": round(len(obs_t) / target_fps, 2),
        "v_xy_min": round(float(v_norm.min()), 3),
        "v_xy_p50": round(float(np.median(v_norm)), 3),
        "v_xy_p95": round(float(np.percentile(v_norm, 95)), 3),
    }


class AMPMotionDataset:
    """GPU-resident bank of expert AMP transition pairs ``(obs_t, obs_next)``."""

    def __init__(self, npz_path: str | Path, device: torch.device):
        data = np.load(npz_path, allow_pickle=False)
        self.obs_t = torch.from_numpy(data["obs_t"]).to(device=device, dtype=torch.float32)
        self.obs_next = torch.from_numpy(data["obs_next"]).to(device=device, dtype=torch.float32)
        self.num_transitions = int(self.obs_t.shape[0])
        self.obs_dim = int(self.obs_t.shape[1])
        if self.obs_dim != AMP_OBS_DIM:
            raise ValueError(f"Expected AMP obs dim {AMP_OBS_DIM}, got {self.obs_dim} in {npz_path}")

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.num_transitions, (batch_size,), device=self.obs_t.device)
        return self.obs_t[idx], self.obs_next[idx]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pack BONES-SEED G1 CSV motions into a 50 Hz AMP .npz dataset.")
    parser.add_argument("--src", default=r"D:\Downloads\g1\g1\csv", help="Root directory of BONES-SEED G1 CSVs.")
    parser.add_argument("--out", default="data/amp_g1_locomotion.npz", help="Output .npz path.")
    parser.add_argument("--no-mirror", action="store_true", help="Do not include *_M.csv mirrored clips.")
    args = parser.parse_args(argv)
    stats = build_amp_dataset(args.src, args.out, include_mirrored=not args.no_mirror)
    print(stats)


if __name__ == "__main__":
    main()
