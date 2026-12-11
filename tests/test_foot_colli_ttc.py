"""v0.5.6: toe-origin time-to-collision foot-collision penalty and stance toe-wall penalty."""

from __future__ import annotations

import mujoco
import torch

from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP, RewardConfig

DEV = torch.device("cpu")
KIN = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), DEV)
LO, HI = KIN.soft_joint_limits(0.9)
DEFAULT_Q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES), device=DEV)
OFF = RewardConfig(w_foot_colli=0.0, w_toe_wall=0.0)


def ttc_cfg(**kw) -> RewardConfig:
    base = dict(
        w_foot_colli=-25.0, foot_colli_dist=0.50, foot_colli_margin=0.05, foot_colli_slope=0.8, foot_colli_mode="ttc"
    )
    base.update(kw)
    return RewardConfig(**base)


def legacy_cfg() -> RewardConfig:
    return RewardConfig(w_foot_colli=-25.0, foot_colli_dist=0.40, foot_colli_margin=0.05, foot_colli_slope=0.8)


def plank(height: float = 0.10, idx: int = 55) -> torch.Tensor:
    """4cm plank whose nearest-node face starts at x = -1 + (idx - 0.5) * 0.04 (1.18 m for idx=55)."""
    h = torch.zeros(120, 40)
    h[idx : idx + 1, :] = height
    return h


def evaluate(h_grid, rcfg, fp_r, fv_r, contact_r, clear_r, cmd=(0.6, 0.0), is_stair=None):
    """Return (delta_reward, d/d fp_r, |d/d fv|) for the right foot; left foot is planted far behind."""
    hm = HeightMap(h_grid, (-1.0, -0.8), 0.04)
    hm.build_support_field()
    hm.build_edge_field()
    args = (KIN, TerrainFeatures(hm, DEV), DEFAULT_Q, G1_JOINT_NAMES, LO, HI, torch.full((NUM_JOINTS,), ACTION_SCALE))
    mdp_on, mdp_off = MDP(*args, rcfg), MDP(*args, OFF)
    st = (
        torch.tensor([[0.40, 0.0, 0.78]]),
        torch.eye(3).unsqueeze(0),
        torch.tensor([[cmd[0], cmd[1], 0.0]]),
        torch.zeros(1, 3),
        DEFAULT_Q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    command = torch.tensor([[cmd[0], cmd[1], 0.0]])
    a = torch.zeros(1, NUM_JOINTS)
    contact = torch.tensor([[1.0, contact_r]])
    ctx = mdp_on.context(st)
    fp = torch.tensor([[(0.30, 0.10, 0.0), fp_r]], dtype=torch.float32, requires_grad=True)
    fv = torch.tensor([[(0.0, 0.0, 0.0), fv_r]], dtype=torch.float32, requires_grad=True)
    ctx["fp"], ctx["fv"] = fp, fv
    ctx["sole_min_z"] = fp[..., 2]
    ctx["clear"] = torch.tensor([[0.0, clear_r]])
    ctx["ff"] = torch.zeros(1, 2)
    if is_stair is not None:
        ctx["is_stair"] = torch.tensor([is_stair])
    t_on, _ = mdp_on.reward_components(st, ctx, contact, a, a, command, dt=1.0)
    t_off, _ = mdp_off.reward_components(st, ctx, contact, a, a, command, dt=1.0)
    diff = t_on - t_off
    g_fp, g_fv = torch.autograd.grad(diff.sum(), (fp, fv), allow_unused=True)
    g_fp = torch.zeros(1, 2, 3) if g_fp is None else g_fp
    gv = 0.0 if g_fv is None else float(g_fv.abs().sum())
    return float(diff.detach()), g_fp[0, 1].tolist(), gv


def test_ttc_mode_keeps_legacy_invariants():
    swing = dict(fv_r=(1.5, 0.0, 0.0), contact_r=0.0, clear_r=0.04)
    assert evaluate(torch.zeros(120, 40), ttc_cfg(), (1.00, -0.10, 0.04), **swing)[0] == 0.0
    xs = torch.arange(120, dtype=torch.float32) * 0.04
    ramp = (xs.unsqueeze(1) * 0.55).expand(120, 40).clone()
    assert evaluate(ramp, ttc_cfg(), (1.00, -0.10, float(ramp[50, 20]) + 0.04), **swing)[0] == 0.0
    down = torch.zeros(120, 40)
    down[52:, :] = -0.15
    assert evaluate(down, ttc_cfg(), (1.00, -0.10, 0.04), **swing)[0] == 0.0
    # Planted stance foot right in front of the plank: no swing-collision cost
    assert evaluate(plank(), ttc_cfg(), (1.00, -0.10, 0.0), (0.0, 0.0, 0.0), 1.0, 0.0)[0] == 0.0
    # Clears h + margin -> exactly zero cost and zero gradient
    d, g, _ = evaluate(plank(), ttc_cfg(), (1.00, -0.10, 0.155), (1.2, 0.0, 0.0), 0.0, 0.155)
    assert d == 0.0 and g[2] == 0.0


def test_ttc_fires_earlier_than_legacy_with_pure_lift_gradient():
    # Skimming swing foot (sole at ground level, 2.2 m/s) with its toe ~25cm from the plank face.
    fp, fv = (0.86, -0.10, 0.0), (2.2, 0.0, 0.0)
    d_ttc, g_ttc, gv_ttc = evaluate(plank(), ttc_cfg(), fp, fv, 0.0, 0.0)
    d_old, _, _ = evaluate(plank(), legacy_cfg(), fp, fv, 0.0, 0.0)
    assert d_ttc < -5.0, d_ttc
    assert d_ttc < 3.0 * d_old, (d_ttc, d_old)
    assert g_ttc[2] > 10.0 and gv_ttc == 0.0, (g_ttc, gv_ttc)


def test_ttc_active_at_liftoff_via_speed_floor():
    # Foot just unloaded: mostly vertical velocity, horizontal speed below the 0.1 m/s direction threshold.
    fp, fv = (0.95, -0.10, 0.0), (0.05, 0.0, 0.5)
    d_ttc, g_ttc, gv = evaluate(plank(), ttc_cfg(), fp, fv, 0.0, 0.0)
    d_old, _, _ = evaluate(plank(), legacy_cfg(), fp, fv, 0.0, 0.0)
    assert d_ttc < -2.0 and g_ttc[2] > 5.0 and gv == 0.0, (d_ttc, g_ttc, gv)
    assert d_old > -0.5, d_old


def test_ttc_clearance_requirement_ramps_with_time_to_collision():
    # Far (toe ~40cm, 1.6 m/s -> ttc ~0.25s): ~73% of 15cm required, so 12cm sole is already enough.
    assert evaluate(plank(), ttc_cfg(), (0.70, -0.10, 0.12), (1.6, 0.0, 0.0), 0.0, 0.12)[0] == 0.0
    assert evaluate(plank(), ttc_cfg(), (0.70, -0.10, 0.05), (1.6, 0.0, 0.0), 0.0, 0.05)[0] < -0.5
    # Near (toe ~10cm): the full h + margin = 15cm is required
    assert evaluate(plank(), ttc_cfg(), (1.00, -0.10, 0.12), (1.6, 0.0, 0.0), 0.0, 0.12)[0] < -0.5
    # Beyond ttc_max the cost vanishes
    assert evaluate(plank(), ttc_cfg(foot_colli_dist=1.0), (0.30, -0.10, 0.0), (1.6, 0.0, 0.0), 0.0, 0.0)[0] == 0.0


def test_toe_wall_penalizes_parked_toe_and_pushes_foothold_back():
    cfg = RewardConfig(w_foot_colli=0.0, w_toe_wall=-1.0, toe_wall_dist=0.08)
    still = dict(fv_r=(0.0, 0.0, 0.0), contact_r=1.0, clear_r=0.0)
    d_near, g_near, _ = evaluate(plank(), cfg, (1.06, -0.10, 0.0), **still)
    assert d_near < -0.3, d_near
    assert g_near[0] < 0.0, g_near  # moving the foot forward (toward the plank) lowers the reward
    assert evaluate(plank(), cfg, (0.88, -0.10, 0.0), **still)[0] == 0.0  # toe ~11cm away
    assert evaluate(plank(), cfg, (1.06, -0.10, 0.0), (0.0, 0.0, 0.0), 0.0, 0.05)[0] == 0.0  # swing foot
    assert evaluate(plank(), cfg, (1.06, -0.10, 0.0), is_stair=1.0, **still)[0] == 0.0  # stair risers allowed
