"""BONES-SEED G1 CSV motion preprocessing and GPU-resident multi-frame InstantAMP dataset.

Converts 120 Hz BONES-SEED G1 CSV files (cm, degrees, xyz Euler) into 50 Hz (dt=0.02 s)
76-dim InstantAMP frame features:
    frame = [q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]
matching ``InstantAMP/instantamp/amp.py`` and ``mdp.MDP.amp_frame(state)`` verbatim.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .g1 import CONTROL_DT, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS
from .kinematics import G1Kinematics
from .rotations import mv3, yaw_mat

AMP_FRAME_DIM = NUM_JOINTS + NUM_JOINTS + 3 + 3 + 12  # 76
AMP_LOCO_MODES: tuple[str, ...] = ("turn", "walk_fwd", "jog_fwd", "walk_bwd", "jog_bwd", "side")
AMP_COND_DIM = len(AMP_LOCO_MODES)  # 6

# Curated clean locomotion clips from BONES-SEED (each paired with *_M.csv mirror).
DEFAULT_BONES_SEED_CLIPS: tuple[str, ...] = (
    "220713/walk_forward_start_001__A021.csv",
    "220713/walk_forward_loop_001__A021.csv",
    "220713/walk_forward_loop_002__A021.csv",
    "220713/walk_forward_stop_001__A021.csv",
    "220713/walk_backward_loop_001__A021.csv",
    "220713/walk_backward_loop_002__A021.csv",
    "220713/walk_sideway_045_loop_001__A021.csv",
    "221010/walk_arc_cw_loop_001__A046.csv",
    "221010/turn_walk_360_002__A046.csv",
    "221010/idle_turn_360_001__A046.csv",
    "220713/jog_forward_start_001__A021.csv",
    "220713/jog_forward_loop_001__A021.csv",
    "220713/jog_forward_stop_001__A021.csv",
    "221010/jog_arc_cw_loop_001__A045.csv",
    "220713/jog_backward_start_001__A021.csv",
    "220713/jog_backward_loop_001__A021.csv",
    "220713/jog_backward_loop_002__A021.csv",
    "220713/jog_backward_stop_001__A021.csv",
)


def infer_loco_mode(clip_name: str) -> int:
    """Map a BONES-SEED locomotion clip path to its mode index in ``AMP_LOCO_MODES``."""
    low = clip_name.lower()
    if "idle_turn" in low:
        return 0  # turn
    if "jog_backward" in low or "backward_jog" in low:
        return 4  # jog_bwd
    if "walk_backward" in low or "backward_walk" in low:
        return 3  # walk_bwd
    if "jog" in low:
        return 2  # jog_fwd
    if "sideway" in low:
        return 5  # side
    return 1  # walk_fwd

# Curated pure stair-climbing UP clips from BONES-SEED (symmetric, hands-free, each paired with *_M.csv).
STAIRS_UP_BONES_SEED_CLIPS: tuple[str, ...] = (
    "230323/stairs_climbing_up_start_R_001__A300.csv",
    "230323/stairs_climbing_up_start_R_002__A300.csv",
    "230323/stairs_climbing_up_start_R_003__A300.csv",
    "230323/stairs_climbing_up_start_R_101__A301.csv",
    "230323/stairs_climbing_up_start_R_102__A301.csv",
    "230323/stairs_climbing_up_start_R_103__A301.csv",
    "230323/stairs_climbing_jog_up_start_R_001__A300.csv",
    "230323/stairs_climbing_jog_up_start_R_002__A300.csv",
    "230323/stairs_climbing_jog_up_start_R_003__A300.csv",
    "230323/stairs_climbing_jog_up_start_R_101__A301.csv",
    "230323/stairs_climbing_jog_up_start_R_102__A301.csv",
    "230323/stairs_climbing_jog_up_start_R_103__A301.csv",
)

# Curated pure stair-climbing DOWN loop clips from BONES-SEED (symmetric, hands-free, each paired with *_M.csv).
STAIRS_DOWN_BONES_SEED_CLIPS: tuple[str, ...] = (
    "230323/stairs_climbing_down_loop_R_001__A300.csv",
    "230323/stairs_climbing_down_loop_R_002__A300.csv",
    "230323/stairs_climbing_down_loop_R_102__A301.csv",
    "230323/stairs_climbing_down_loop_R_104__A301.csv",
    "230323/stairs_climbing_jog_down_loop_R_001__A300.csv",
    "230323/stairs_climbing_jog_down_loop_R_002__A300.csv",
    "230323/stairs_climbing_jog_down_loop_R_003__A300.csv",
    "230323/stairs_climbing_jog_down_loop_R_102__A301.csv",
    "230323/stairs_climbing_jog_down_loop_R_103__A301.csv",
    "230323/stairs_climbing_jog_down_loop_R_104__A301.csv",
)

# Curated natural standing idle clip from BONES-SEED (paired with *_M.csv mirror, no motion trimming).
IDLE_BONES_SEED_CLIPS: tuple[str, ...] = (
    "220714/step_rotate_idle_000_002__A026.csv",
)


def _trim_active_window(
    pos_m: np.ndarray,
    eul_deg: np.ndarray,
    *,
    src_fps: float,
    margin_s: float = 0.20,
) -> tuple[int, int]:
    """Trim dead stationary lead-in / lead-out from locomotion clips."""
    n = len(pos_m)
    if n < 20:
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
    kin: G1Kinematics,
    *,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
    trim: bool = True,
) -> np.ndarray:
    """Load one BONES-SEED G1 CSV and return 50 Hz 76-dim InstantAMP frames ``(T, 76)``."""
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

    if trim:
        lo, hi = _trim_active_window(pos_m, eul_deg, src_fps=src_fps)
        pos_m, eul_deg, q_rad = pos_m[lo:hi], eul_deg[lo:hi], q_rad[lo:hi]

    n_src = len(pos_m)
    dur = (n_src - 1) / src_fps
    n_tgt = max(2, int(math.floor(dur * target_fps)) + 1) if dur > 0 else 2
    t_src = np.arange(n_src, dtype=np.float64) / src_fps
    t_tgt = np.clip(np.linspace(0.0, (n_tgt - 1) / target_fps, n_tgt), 0.0, t_src[-1])

    pos_50 = np.stack([np.interp(t_tgt, t_src, pos_m[:, k]) for k in range(3)], axis=-1)
    q_50 = np.stack([np.interp(t_tgt, t_src, q_rad[:, k]) for k in range(NUM_JOINTS)], axis=-1)
    rot_src = Rotation.from_euler("xyz", eul_deg, degrees=True)
    R_50 = Slerp(t_src, rot_src)(t_tgt).as_matrix()

    dt = 1.0 / target_fps
    qd_50 = np.gradient(q_50, dt, axis=0)

    dR = np.einsum("tij,tjk->tik", R_50[:-1].transpose(0, 2, 1), R_50[1:])
    ang_vel_b = np.zeros((n_tgt, 3), dtype=np.float64)
    ang_vel_b[:-1] = Rotation.from_matrix(dR).as_rotvec() / dt
    ang_vel_b[-1] = ang_vel_b[-2]
    g_b = -R_50[:, 2, :]

    # Key body positions relative to pelvis in heading frame (exact InstantAMP formula)
    with torch.no_grad():
        p_t = torch.from_numpy(pos_50.astype(np.float32))
        R_t = torch.from_numpy(R_50.astype(np.float32))
        q_t = torch.from_numpy(q_50.astype(np.float32))
        kp_w = kin.key_positions(p_t, R_t, q_t)  # (T, 4, 3)
        yaw_inv = yaw_mat(R_t).transpose(-1, -2).unsqueeze(-3)  # (T, 1, 3, 3)
        kp_rel = mv3(yaw_inv, kp_w - p_t.unsqueeze(-2)).reshape(n_tgt, 12).numpy()

    feats = np.concatenate((q_50, qd_50, ang_vel_b, g_b, kp_rel), axis=-1)
    return feats.astype(np.float32)


def build_amp_dataset(
    src_root: str | Path,
    out_path: str | Path,
    *,
    clips: tuple[str, ...] = DEFAULT_BONES_SEED_CLIPS,
    include_mirrored: bool = True,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
    trim: bool = True,
    save_modes: bool = False,
) -> dict[str, float | int | str]:
    """Pack curated BONES-SEED CSVs into a 50 Hz 76-dim InstantAMP multi-frame ``.npz`` file."""
    root = Path(src_root)
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), torch.device("cpu"))

    frame_list: list[np.ndarray] = []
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
            seq = load_bones_seed_csv(p, kin, src_fps=src_fps, target_fps=target_fps, trim=trim)
            if len(seq) < 12:
                continue
            frame_list.append(seq)
            clip_names.append(str(p.relative_to(root)).replace("\\", "/"))
            clip_lengths.append(len(seq))

    frames = np.concatenate(frame_list, axis=0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "frames": frames,
        "clip_names": np.asarray(clip_names),
        "clip_lengths": np.asarray(clip_lengths, dtype=np.int32),
        "fps": np.float32(target_fps),
        "frame_dim": np.int32(AMP_FRAME_DIM),
    }
    if save_modes:
        payload["clip_modes"] = np.asarray([infer_loco_mode(c) for c in clip_names], dtype=np.int32)
        payload["mode_names"] = np.asarray(AMP_LOCO_MODES)
    np.savez_compressed(out, **payload)
    return {
        "out": str(out),
        "num_clips": len(clip_names),
        "num_frames": int(len(frames)),
        "duration_s": round(len(frames) / target_fps, 2),
        "frame_dim": AMP_FRAME_DIM,
    }


class AMPMotionDataset:
    """GPU-resident bank of 76-dim InstantAMP frames sampling contiguous ``(B, window, 76)`` clips."""

    def __init__(self, npz_path: str | Path, window: int, device: torch.device):
        data = np.load(npz_path, allow_pickle=False)
        self.frames = torch.from_numpy(data["frames"]).to(device=device, dtype=torch.float32)
        self.window = int(window)
        self.frame_dim = int(self.frames.shape[1])
        if self.frame_dim != AMP_FRAME_DIM:
            raise ValueError(f"Expected AMP frame dim {AMP_FRAME_DIM}, got {self.frame_dim} in {npz_path}")

        starts: list[np.ndarray] = []
        has_modes = "clip_modes" in data
        clip_modes = data["clip_modes"] if has_modes else None
        num_modes = len(data["mode_names"]) if "mode_names" in data else (int(clip_modes.max()) + 1 if has_modes else 0)
        per_mode: list[list[np.ndarray]] = [[] for _ in range(num_modes)]

        cursor = 0
        for ci, length in enumerate(data["clip_lengths"]):
            n = int(length)
            if n >= self.window:
                st = np.arange(cursor, cursor + n - self.window + 1, dtype=np.int64)
                starts.append(st)
                if has_modes:
                    per_mode[int(clip_modes[ci])].append(st)
            cursor += n
        if not starts:
            raise ValueError(f"No clips in {npz_path} are at least {self.window} frames long.")
        self.starts = torch.from_numpy(np.concatenate(starts)).to(device=device, dtype=torch.long)
        self.offsets = torch.arange(self.window, device=device, dtype=torch.long)

        self.num_modes = num_modes
        if num_modes > 0:
            mode_arrays = [np.concatenate(arrs) if arrs else np.empty(0, dtype=np.int64) for arrs in per_mode]
            if any(len(a) == 0 for a in mode_arrays):
                empty = [k for k, a in enumerate(mode_arrays) if len(a) == 0]
                raise ValueError(f"Empty AMP mode buckets {empty} in {npz_path}")
            max_len = max(len(a) for a in mode_arrays)
            pad = np.zeros((num_modes, max_len), dtype=np.int64)
            lens = np.empty(num_modes, dtype=np.int64)
            for k, a in enumerate(mode_arrays):
                pad[k, : len(a)] = a
                lens[k] = len(a)
            self.mode_starts_pad: torch.Tensor | None = torch.from_numpy(pad).to(device=device, dtype=torch.long)
            self.mode_lens: torch.Tensor | None = torch.from_numpy(lens).to(device=device, dtype=torch.long)
        else:
            self.mode_starts_pad = None
            self.mode_lens = None

    def sample(self, batch_size: int) -> torch.Tensor:
        """Return ``(batch_size, window, 76)`` expert motion windows."""
        pick = torch.randint(0, self.starts.shape[0], (batch_size,), device=self.starts.device)
        idx = self.starts[pick].unsqueeze(-1) + self.offsets.unsqueeze(0)
        return self.frames[idx]

    def sample_by_mode(self, mode_ids: torch.Tensor) -> torch.Tensor:
        """Sample ``(*mode_ids.shape, window, 76)`` expert windows matching each integer mode id."""
        if self.mode_starts_pad is None or self.mode_lens is None:
            return self.sample(mode_ids.numel()).reshape(*mode_ids.shape, self.window, self.frame_dim)
        flat_modes = mode_ids.reshape(-1).long()
        lens = self.mode_lens[flat_modes]
        r = (torch.rand(flat_modes.shape[0], device=self.starts.device) * lens.float()).long()
        r = torch.minimum(r, lens - 1)
        pick_starts = self.mode_starts_pad[flat_modes, r]
        idx = pick_starts.unsqueeze(-1) + self.offsets.unsqueeze(0)
        return self.frames[idx].reshape(*mode_ids.shape, self.window, self.frame_dim)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pack BONES-SEED G1 CSV motions into 50 Hz 76-dim InstantAMP .npz.")
    parser.add_argument("--src", default=r"D:\Downloads\g1\g1\csv", help="Root directory of BONES-SEED G1 CSVs.")
    parser.add_argument(
        "--preset",
        choices=("locomotion", "stairs_up", "stairs_down", "idle"),
        default="locomotion",
        help="Curated clip preset.",
    )
    parser.add_argument("--out", default=None, help="Output .npz path (defaults to data/amp_g1_wgan_<preset>.npz).")
    parser.add_argument("--no-mirror", action="store_true", help="Do not include *_M.csv mirrored clips.")
    args = parser.parse_args(argv)
    presets = {
        "locomotion": (DEFAULT_BONES_SEED_CLIPS, True, True),
        "stairs_up": (STAIRS_UP_BONES_SEED_CLIPS, True, False),
        "stairs_down": (STAIRS_DOWN_BONES_SEED_CLIPS, True, False),
        "idle": (IDLE_BONES_SEED_CLIPS, False, False),
    }
    clips, trim, save_modes = presets[args.preset]
    out_path = args.out or f"data/amp_g1_wgan_{args.preset}.npz"
    stats = build_amp_dataset(
        args.src,
        out_path,
        clips=clips,
        include_mirrored=not args.no_mirror,
        trim=trim,
        save_modes=save_modes,
    )
    print(stats)


if __name__ == "__main__":
    main()
