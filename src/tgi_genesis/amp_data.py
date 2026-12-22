"""BONES-SEED G1 CSV motion preprocessing and GPU-resident 9-mode InstantAMP + RSI dataset.

Converts 120 Hz BONES-SEED G1 CSV files (cm, degrees, xyz Euler) into 50 Hz (dt=0.02 s):
- 76-dim InstantAMP frame features: ``[q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]``
- 9-mode conditional labels: ``(idle, turn_l, turn_r, walk_fwd, jog_fwd, walk_bwd, jog_bwd, side, slow_walk_fwd)``
- Pure motion-frame RSI states: ``root_z``, ``root_quat (wxyz)``, ``root_lin_vel (world)``, ``root_ang_vel (world)``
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
from .rotations import mat_to_quat, mv3, quat_to_mat, yaw_mat

AMP_FRAME_DIM = NUM_JOINTS + NUM_JOINTS + 3 + 3 + 12  # 76
AMP_MODES: tuple[str, ...] = (
    "idle",
    "turn_l",
    "turn_r",
    "walk_fwd",
    "jog_fwd",
    "walk_bwd",
    "jog_bwd",
    "side",
    "slow_walk_fwd",
)
AMP_COND_DIM = len(AMP_MODES)  # 9

IDLE_CLIPS: tuple[str, ...] = (
    "220714/step_rotate_idle_000_002__A026.csv",
)

LOCOMOTION_CLIPS: tuple[str, ...] = (
    "220713/walk_forward_start_001__A021.csv",
    "220713/walk_forward_loop_001__A021.csv",
    "220713/walk_forward_loop_002__A021.csv",
    "220713/walk_forward_stop_001__A021.csv",
    "230905/walk_ff_loop_180_R_very_slow_001__A446.csv",
    "230905/walk_ff_loop_180_R_slow_001__A446.csv",
    "220713/walk_backward_loop_001__A021.csv",
    "220713/walk_backward_loop_002__A021.csv",
    "220713/walk_sideway_left_loop_001__A021.csv",
    "220713/walk_sideway_right_loop_001__A021.csv",
    "221010/idle_turn_360_001__A046.csv",
    "221010/idle_turn_360_002__A046.csv",
    "221010/idle_turn_360_003__A046.csv",
    "220728/step_rotate_idle_135_001__A043.csv",
    "221010/idle_turn_270_001__A047.csv",
    "220728/step_rotate_idle_090_006__A042.csv",
    "230102/idle_turn_270_003__A095.csv",
    "220713/jog_forward_start_001__A021.csv",
    "220713/jog_forward_loop_001__A021.csv",
    "220713/jog_forward_loop_003__A021.csv",
    "220713/jog_forward_stop_001__A021.csv",
    "220714/jog_forward_loop_001__A026.csv",
    "220714/jog_forward_loop_002__A026.csv",
    "220714/jog_forward_loop_003__A026.csv",
    "220714/jog_forward_loop_004__A026.csv",
    "220714/jog_forward_loop_005__A026.csv",
    "220713/jog_backward_start_001__A021.csv",
    "220713/jog_backward_loop_001__A021.csv",
    "220713/jog_backward_loop_002__A021.csv",
    "220713/jog_backward_stop_001__A021.csv",
)


def infer_amp_mode(clip_name: str, mean_wz: float | None = None, *, is_idle: bool = False) -> int:
    """Map a BONES-SEED clip path (and optional mean yaw rate) to its mode index in ``AMP_MODES``."""
    if is_idle:
        return 0  # Explicit idle clips and their mirrors can also have step_rotate_idle names.
    low = clip_name.lower()
    if "idle_turn" in low or "step_rotate_idle" in low:
        if mean_wz is not None:
            return 1 if mean_wz >= 0.0 else 2  # turn_l (+wz) vs turn_r (-wz)
        if "step_rotate_idle" in low:
            return 2 if "_m." in low else 1
        return 1 if "_m." in low else 2
    if "idle" in low:
        return 0  # idle
    if "jog_backward" in low or "backward_jog" in low:
        return 6  # jog_bwd
    if "walk_backward" in low or "backward_walk" in low:
        return 5  # walk_bwd
    if "jog" in low:
        return 4  # jog_fwd
    if "sideway" in low:
        return 7  # side
    if "slow" in low:
        return 8  # slow_walk_fwd
    return 3  # walk_fwd


def _trim_active_window(
    pos_m: np.ndarray,
    eul_deg: np.ndarray,
    *,
    src_fps: float,
    margin_s: float = 0.20,
    max_gap_s: float = 1.0,
) -> tuple[int, int]:
    """Trim dead stationary lead-in / lead-out from locomotion clips, ignoring isolated tail fidgets."""
    n = len(pos_m)
    if n < 20:
        return 0, n
    v_xy = np.linalg.norm(np.diff(pos_m[:, :2], axis=0), axis=1) * src_fps
    yaw = np.unwrap(np.deg2rad(eul_deg[:, 2]))
    wz = np.abs(np.diff(yaw)) * src_fps
    win = max(1, round(0.20 * src_fps))
    ker = np.ones(win, dtype=np.float64) / win
    vs = np.convolve(v_xy, ker, mode="same")
    ws = np.convolve(wz, ker, mode="same")
    active = (vs > 0.15) | (ws > 0.25)
    idx = np.flatnonzero(active)
    if len(idx) < 10:
        return 0, n
    max_gap = round(max_gap_s * src_fps)
    splits = np.flatnonzero(np.diff(idx) > max_gap) + 1
    best = max(np.split(idx, splits), key=lambda g: int(g[-1] - g[0]))
    margin = round(margin_s * src_fps)
    lo = max(0, int(best[0]) - margin)
    hi = min(n, int(best[-1]) + 2 + margin)
    return lo, hi


def load_bones_seed_csv(
    csv_path: Path,
    kin: G1Kinematics,
    *,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
    trim: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load one BONES-SEED G1 CSV -> (50 Hz 76-dim frames, RSI root states)."""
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
    n_tgt = max(2, math.floor(dur * target_fps) + 1) if dur > 0 else 2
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

    with torch.no_grad():
        p_t = torch.from_numpy(pos_50.astype(np.float32))
        R_t = torch.from_numpy(R_50.astype(np.float32))
        q_t = torch.from_numpy(q_50.astype(np.float32))
        kp_w = kin.key_positions(p_t, R_t, q_t)  # (T, 4, 3)
        yaw_inv = yaw_mat(R_t).transpose(-1, -2).unsqueeze(-3)  # (T, 1, 3, 3)
        kp_rel = mv3(yaw_inv, kp_w - p_t.unsqueeze(-2)).reshape(n_tgt, 12).numpy()
        quat_wxyz = mat_to_quat(R_t).numpy().astype(np.float32)

    feats = np.concatenate((q_50, qd_50, ang_vel_b, g_b, kp_rel), axis=-1).astype(np.float32)
    rsi = {
        "root_z": pos_50[:, 2].astype(np.float32),
        "root_quat": quat_wxyz,
        "root_lin_vel": np.gradient(pos_50, dt, axis=0).astype(np.float32),
        "root_ang_vel": np.einsum("tij,tj->ti", R_50, ang_vel_b).astype(np.float32),
    }
    return feats, rsi


def build_amp_dataset(
    src_root: str | Path,
    out_path: str | Path = "data/amp_g1_wgan_flat9_pure.npz",
    *,
    idle_clips: tuple[str, ...] = IDLE_CLIPS,
    loco_clips: tuple[str, ...] = LOCOMOTION_CLIPS,
    include_mirrored: bool = True,
    src_fps: float = 120.0,
    target_fps: float = round(1.0 / CONTROL_DT),
) -> dict[str, float | int | str]:
    """Pack BONES-SEED CSVs into a 50 Hz 9-mode 76-dim InstantAMP + RSI ``.npz`` file."""
    root = Path(src_root)
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), torch.device("cpu"))

    frame_list: list[np.ndarray] = []
    rsi_lists: dict[str, list[np.ndarray]] = {
        "root_z": [],
        "root_quat": [],
        "root_lin_vel": [],
        "root_ang_vel": [],
    }
    clip_names: list[str] = []
    clip_lengths: list[int] = []
    clip_modes: list[int] = []

    jobs = [(rel, True) for rel in idle_clips] + [(rel, False) for rel in loco_clips]
    for rel, is_idle in jobs:
        paths = [root / rel]
        if include_mirrored:
            mp = paths[0].with_name(paths[0].stem + "_M.csv")
            if mp.exists():
                paths.append(mp)
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing BONES-SEED CSV: {p}")
            seq, rsi = load_bones_seed_csv(p, kin, src_fps=src_fps, target_fps=target_fps, trim=not is_idle)
            if len(seq) < 12:
                continue
            name_rel = str(p.relative_to(root)).replace("\\", "/")
            frame_list.append(seq)
            for rk, lst in rsi_lists.items():
                lst.append(rsi[rk])
            clip_names.append(name_rel)
            clip_lengths.append(len(seq))
            mean_wz = float(rsi["root_ang_vel"][:, 2].mean())
            clip_modes.append(infer_amp_mode(name_rel, mean_wz=mean_wz, is_idle=is_idle))

    frames = np.concatenate(frame_list, axis=0)
    root_z = np.concatenate(rsi_lists["root_z"], axis=0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=frames,
        clip_names=np.asarray(clip_names),
        clip_lengths=np.asarray(clip_lengths, dtype=np.int32),
        clip_modes=np.asarray(clip_modes, dtype=np.int32),
        mode_names=np.asarray(AMP_MODES),
        fps=np.float32(target_fps),
        frame_dim=np.int32(AMP_FRAME_DIM),
        root_z=root_z,
        root_quat=np.concatenate(rsi_lists["root_quat"], axis=0),
        root_lin_vel=np.concatenate(rsi_lists["root_lin_vel"], axis=0),
        root_ang_vel=np.concatenate(rsi_lists["root_ang_vel"], axis=0),
    )
    return {
        "out": str(out),
        "num_clips": len(clip_names),
        "num_frames": len(frames),
        "duration_s": round(len(frames) / target_fps, 2),
        "frame_dim": AMP_FRAME_DIM,
        "num_modes": AMP_COND_DIM,
        "root_z_min": round(float(root_z.min()), 4),
        "root_z_mean": round(float(root_z.mean()), 4),
        "root_z_max": round(float(root_z.max()), 4),
    }


def _filter_mode_windows(
    mode: int,
    st: np.ndarray,
    v_yaw: np.ndarray,
    wz: np.ndarray,
    window: int,
    *,
    clip_start: int = 0,
    clip_len: int | None = None,
    turn_window: int = 50,
) -> np.ndarray:
    """Zero-splice physical activity filter: keep only contiguous ``window``-frame starts matching ``mode``."""
    if len(st) == 0:
        return st
    idx = st[:, None] + np.arange(window, dtype=np.int64)[None, :]
    vx_m = v_yaw[idx, 0].mean(axis=1)
    vy_m = v_yaw[idx, 1].mean(axis=1)
    vxy_m = np.hypot(v_yaw[idx, 0], v_yaw[idx, 1]).mean(axis=1)
    wz_m = wz[idx].mean(axis=1)
    abs_wz_m = np.abs(wz[idx]).mean(axis=1)

    # 1-second (~50 frames at 50 Hz) net yaw-rate filter inside the current clip so natural
    # step-by-step pelvic yaw oscillation cancels out while sustained turns are still rejected.
    n = len(wz) - clip_start if clip_len is None else int(clip_len)
    wz_clip = wz[clip_start : clip_start + n]
    cs = np.concatenate(([0.0], np.cumsum(wz_clip, dtype=np.float64)))
    tw = max(int(turn_window), int(window))
    center = (st - clip_start) + (window // 2)
    lo = np.maximum(0, center - (tw // 2))
    hi = np.minimum(n, lo + tw)
    lo = np.maximum(0, hi - tw)
    wz_net = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)

    if mode == 0:  # idle
        keep = (vxy_m < 0.08) & (abs_wz_m < 0.08)
    elif mode == 1:  # turn_l
        keep = (wz_m >= 0.30) & (vxy_m < 0.45)
    elif mode == 2:  # turn_r
        keep = (wz_m <= -0.30) & (vxy_m < 0.45)
    elif mode == 3:  # walk_fwd
        keep = (vx_m >= 0.65) & (vx_m <= 1.35) & (np.abs(wz_net) < 0.50)
    elif mode == 4:  # jog_fwd
        keep = (vx_m >= 1.15) & (np.abs(wz_net) < 0.50)
    elif mode == 5:  # walk_bwd
        keep = (vx_m <= -0.35) & (vx_m >= -1.35) & (np.abs(wz_net) < 0.50)
    elif mode == 6:  # jog_bwd
        keep = (vx_m <= -1.05) & (np.abs(wz_net) < 0.50)
    elif mode == 7:  # side
        keep = (np.abs(vy_m) >= 0.30) & (np.abs(wz_net) < 0.50)
    elif mode == 8:  # slow_walk_fwd
        keep = (vx_m >= 0.25) & (vx_m <= 0.75) & (np.abs(wz_net) < 0.50)
    else:
        keep = np.ones(len(st), dtype=bool)
    return st[keep]


class AMPMotionDataset:
    """GPU-resident 9-mode 76-dim InstantAMP + RSI dataset with zero-splice window-level purity filtering."""

    def __init__(self, npz_path: str | Path, window: int, device: torch.device):
        data = np.load(npz_path, allow_pickle=False)
        self.frames = torch.from_numpy(data["frames"]).to(device=device, dtype=torch.float32)
        self.window = int(window)
        self.frame_dim = int(self.frames.shape[1])
        if self.frame_dim != AMP_FRAME_DIM:
            raise ValueError(f"Expected AMP frame dim {AMP_FRAME_DIM}, got {self.frame_dim} in {npz_path}")

        clip_modes = data["clip_modes"]
        num_modes = len(data["mode_names"]) if "mode_names" in data else int(clip_modes.max()) + 1
        if num_modes != AMP_COND_DIM:
            raise ValueError(f"Expected {AMP_COND_DIM} modes in {npz_path}, got {num_modes}")
        self.num_modes = num_modes

        # Compute per-frame pelvis yaw-frame linear velocity and world yaw rate for zero-splice window filtering
        with torch.no_grad():
            q_wxyz = torch.from_numpy(data["root_quat"]).float()
            lin_w = torch.from_numpy(data["root_lin_vel"]).float()
            v_yaw = mv3(yaw_mat(quat_to_mat(q_wxyz)).transpose(-1, -2), lin_w).numpy()
        wz = data["root_ang_vel"][:, 2]

        starts: list[np.ndarray] = []
        per_mode: list[list[np.ndarray]] = [[] for _ in range(num_modes)]
        cursor = 0
        turn_window = max(self.window, round(float(data["fps"]))) if "fps" in data else max(self.window, 50)
        for ci, length in enumerate(data["clip_lengths"]):
            n = int(length)
            if n >= self.window:
                raw_st = np.arange(cursor, cursor + n - self.window + 1, dtype=np.int64)
                mode = int(clip_modes[ci])
                st = _filter_mode_windows(
                    mode, raw_st, v_yaw, wz, self.window, clip_start=cursor, clip_len=n, turn_window=turn_window
                )
                if len(st) > 0:
                    starts.append(st)
                    per_mode[mode].append(st)
            cursor += n
        if not starts:
            raise ValueError(f"No valid active windows of length {self.window} in {npz_path}.")
        all_starts_np = np.concatenate(starts)
        self.starts = torch.from_numpy(all_starts_np).to(device=device, dtype=torch.long)
        self.offsets = torch.arange(self.window, device=device, dtype=torch.long)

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
        self.mode_starts_pad = torch.from_numpy(pad).to(device=device, dtype=torch.long)
        self.mode_lens = torch.from_numpy(lens).to(device=device, dtype=torch.long)

        # Pure RSI bank: sample only from frames belonging to valid active windows
        active_frames = np.unique((all_starts_np[:, None] + np.arange(self.window, dtype=np.int64)[None, :]).reshape(-1))
        af_t = torch.from_numpy(active_frames).to(device=device, dtype=torch.long)
        self._rsi = {
            "z": torch.from_numpy(data["root_z"][active_frames]).to(device=device, dtype=torch.float32),
            "quat": torch.from_numpy(data["root_quat"][active_frames]).to(device=device, dtype=torch.float32),
            "lin_vel": torch.from_numpy(data["root_lin_vel"][active_frames]).to(device=device, dtype=torch.float32),
            "ang_vel": torch.from_numpy(data["root_ang_vel"][active_frames]).to(device=device, dtype=torch.float32),
            "q": self.frames[af_t, :NUM_JOINTS],
            "qd": self.frames[af_t, NUM_JOINTS : 2 * NUM_JOINTS],
        }

    def rsi_bank(self) -> dict[str, torch.Tensor]:
        """Return GPU-resident flat frame bank for pure motion-frame RSI."""
        return self._rsi

    def sample(self, batch_size: int) -> torch.Tensor:
        """Return ``(batch_size, window, 76)`` expert motion windows."""
        pick = torch.randint(0, self.starts.shape[0], (batch_size,), device=self.starts.device)
        idx = self.starts[pick].unsqueeze(-1) + self.offsets.unsqueeze(0)
        return self.frames[idx]

    def sample_by_mode(self, mode_ids: torch.Tensor) -> torch.Tensor:
        """Sample ``(*mode_ids.shape, window, 76)`` expert windows matching each integer mode id."""
        flat_modes = mode_ids.reshape(-1).long()
        lens = self.mode_lens[flat_modes]
        r = (torch.rand(flat_modes.shape[0], device=self.starts.device) * lens.float()).long()
        r = torch.minimum(r, lens - 1)
        pick_starts = self.mode_starts_pad[flat_modes, r]
        idx = pick_starts.unsqueeze(-1) + self.offsets.unsqueeze(0)
        return self.frames[idx].reshape(*mode_ids.shape, self.window, self.frame_dim)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pack BONES-SEED G1 CSV motions into 9-mode InstantAMP + RSI .npz.")
    parser.add_argument("--src", default=r"D:\Downloads\g1\g1\csv", help="Root directory of BONES-SEED G1 CSVs.")
    parser.add_argument("--out", default="data/amp_g1_wgan_flat9_pure.npz", help="Output .npz path.")
    parser.add_argument("--no-mirror", action="store_true", help="Do not include *_M.csv mirrored clips.")
    args = parser.parse_args(argv)
    stats = build_amp_dataset(args.src, args.out, include_mirrored=not args.no_mirror)
    print(stats)


if __name__ == "__main__":
    main()
