"""Cross/land reward timing and terrain training configuration."""

from pathlib import Path

import mujoco
import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
from tgi_genesis.heightmap import TerrainFeatures
from tgi_genesis.kinematics import G1Kinematics
from tgi_genesis.mdp import MDP, RewardConfig
from tgi_genesis.plank_monitor import PlankMonitor
from tgi_genesis.plank_rewards import recovery_trace, shorten_recovery, touchdown_velocity
from tgi_genesis.play import Board

ROOT = Path(__file__).resolve().parents[1]


def test_plank_monitor_filters_walks_and_captures_intermediate_spikes():
    monitor = PlankMonitor()
    cmd = torch.tensor([[0.6, 0, 0]] * 6)
    cmd[3, 1] = 0.1
    cmd[4, 2] = 0.1
    cmd[5, 0] = 1.5
    ctx = {
        "torso_R": torch.eye(3).repeat(6, 1, 1),
        "fp": torch.ones(6, 2, 3),
        "sole_min_z": torch.ones(6, 2),
    }
    ctx["fp"][0, :, 2] = torch.tensor([0.0, 0.08])
    ctx["sole_min_z"][0] = torch.tensor([0.0, 0.06])
    ctx["torso_R"][0, 2, 1:] = 0.5**0.5
    noisy = torch.tensor([False, True, False, False, False, False])
    monitor.observe_gait(cmd, torch.zeros(6), noisy, ctx)
    assert monitor.report() == {"flat_walk_samples": 0, "pi_updates_window": 0, "gn_gated_count": 0}
    monitor.observe_gait(cmd, torch.tensor([1, 1, 0, 1, 1, 1]), noisy, ctx)
    monitor.observe_update(100, 1)
    monitor.observe_update(float("inf"), 0)
    monitor.observe_update(1, 0)
    metrics = monitor.report()
    assert metrics["pi_updates_window"] == 3 and metrics["gn_gated_count"] == 1
    assert metrics["grad_norm_max"] == 100
    assert metrics["flat_walk_samples"] == 1
    assert metrics["flat_walk_roll_rms_deg"] == pytest.approx(45)
    assert metrics["flat_walk_foot_p95_mm"] == pytest.approx(80)
    assert metrics["flat_walk_clearance_p95_mm"] == pytest.approx(60)


def make_mdp(disable=False, *, legacy=False):
    cfg = load_config(ROOT / "config_amp_plank.json")
    if legacy:
        cfg.reward["cross"].pop("motion")
        cfg.reward["land"].pop("impact")
        cfg.reward["cross"]["swing"]["weights"]["gait_flight"] = -1.0
    if disable:
        cfg.reward["cross"]["enabled"] = False
        cfg.reward["land"]["enabled"] = False
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), G1_JOINT_NAMES, "cpu")
    return MDP(
        kin,
        TerrainFeatures(Board().heightmap("cpu", 0.04), "cpu"),
        torch.tensor(default_joint_pos_list(G1_JOINT_NAMES)),
        G1_JOINT_NAMES,
        *kin.soft_joint_limits(0.9),
        torch.full((NUM_JOINTS,), ACTION_SCALE),
        RewardConfig(**cfg.reward),
    )


def trajectory(mdp, positions):
    n = len(positions)
    base = torch.zeros(n, 3)
    rot = torch.eye(3).expand(n, 3, 3)
    q = mdp.default_q.expand(n, -1)
    state = base, rot, torch.zeros_like(base), torch.zeros_like(base), q, torch.zeros_like(q)
    foot = torch.zeros(n, 2, 3)
    foot[:, 0, 0] = torch.tensor(positions)
    foot[..., 2] = 0.02
    foot.requires_grad_()
    ctx = {"fp": foot, "rot": rot[:, None].expand(n, 3, 3, 3), "fv": torch.ones_like(foot)}
    if mdp.plank_rewards.requires_forces:
        ctx["foot_force_peaks"] = torch.zeros_like(foot[..., 0])
    if mdp.plank_rewards.requires_wall_prob:
        ctx["wall_prob"] = torch.zeros_like(foot[..., 0])
    if mdp.plank_rewards.requires_plank_top:
        ctx["plank_top_prob"] = torch.zeros_like(foot[..., 0])
    contact = torch.zeros(n, 2)
    command = torch.tensor([[0.6, 0.0, 0.0]]).expand(n, 3)
    return state, ctx, contact, command


def test_recovery_is_causal_per_foot_and_chunk_independent():
    overlap = torch.zeros(21, 2, 2, dtype=torch.bool)
    overlap[1, 0, 0] = True
    overlap[4, 1, 1] = True
    overlap[7, 0, 0] = True
    initial = torch.zeros(2, 2)
    expected = recovery_trace(overlap, initial, 0.02, 0.30)
    assert expected[0].sum() == 0
    assert expected[1, 0, 0] == 1
    assert expected[5, 0, 0] < expected[2, 0, 0]
    assert expected[7, 0, 0] == 1
    assert expected[-1, 1, 1] == 0
    assert not expected[:, 0, 1].any()
    for signal, target in zip(overlap, expected, strict=True):
        initial = recovery_trace(signal[None], initial, 0.02, 0.30)[0]
        torch.testing.assert_close(initial, target)
    expected_short = recovery_trace(overlap, torch.zeros(2, 2), 0.02, 0.15)
    torch.testing.assert_close(shorten_recovery(expected, 0.30, 0.15), expected_short)


def test_touchdown_penalizes_fast_descent_only_at_contact_onset():
    c = torch.tensor([1.0, 1.0, 1.0, 0.0], requires_grad=True)
    prev = torch.tensor([0.0, 1.0, 0.0, 1.0])
    vz = torch.tensor([-1.0, -1.0, -0.3, -1.0], requires_grad=True)
    cost = touchdown_velocity(c, prev, vz, 0.4)
    torch.testing.assert_close(cost, torch.tensor([0.36, 0.0, 0.0, 0.0]))
    cost.sum().backward()
    assert c.grad is None and vz.grad[0] < 0 and not vz.grad[1:].any()


def test_motion_and_impact_gates_and_gradients():
    mdp = make_mdp()
    # Flat, approach, close, overlap, post-board 0.30s recovery (dt=0.02: i=4..17 nonzero, i=18..19 flat).
    state, ctx, c, cmd = trajectory(mdp, [0.0, 1.08, 1.36, 1.60] + [2.0] * 16)
    vel = torch.tensor([[0.9, 0.0, -0.5]] * len(c), requires_grad=True)
    state = (*state[:2], vel, *state[3:])
    # Only foot 0 crosses the board; both feet receive peak-force impact during crossing and recovery.
    # Excesses above 850 N: (990 - 850)/100 + (950 - 850)/100 = 1.4 + 1.0 = 2.4.
    force_peaks = torch.tensor([[990.0, 950.0]] * len(c), requires_grad=True)
    ctx["foot_force_peaks"] = force_peaks
    _, _, _, m = mdp.plank_rewards.compute(mdp, state, ctx, c, c, c, cmd, torch.zeros(1, 2), 0.02)
    cross, impact, lin_z_gate, land = m["gate/cross"], m["gate/impact"], m["gate/lin_z"], m["gate/land"]
    assert not cross.requires_grad and not impact.requires_grad and not lin_z_gate.requires_grad
    assert 0 < cross[1] < 1 and impact[1] == 0 and lin_z_gate[1] == 0
    assert cross[2] == 1 and 0 < impact[2] < 1 and impact[2] == lin_z_gate[2] and land[2] == 0
    assert cross[3] == impact[3] == lin_z_gate[3] == land[3] == 1
    assert cross[4] == land[4] == impact[4] == lin_z_gate[4] and land[4].item() == pytest.approx(14 / 15)
    assert impact[11].item() == pytest.approx(7 / 15) and lin_z_gate[11].item() == pytest.approx(7 / 15)
    assert impact[17].item() == pytest.approx(1 / 15) and impact[18].item() == 0.0 and lin_z_gate[18].item() == 0.0
    for key in ("lin_z", "overspeed", "impact"):
        assert m[f"reward/{key}"][0] == m[f"reward/{key}"][-1] == 0
    cs, ls = mdp.plank_rewards.cross_scale, mdp.plank_rewards.land_scale
    torch.testing.assert_close(m["reward/lin_z"], -0.125 * cs * lin_z_gate)
    torch.testing.assert_close(m["reward/overspeed"], -0.16 * cs * cross)
    torch.testing.assert_close(m["reward/impact"], -2.4 * ls * impact)
    (m["reward/lin_z"] + m["reward/overspeed"] + m["reward/impact"]).sum().backward()
    assert not vel.grad[0].any() and not force_peaks.grad[:2].any()
    assert vel.grad[1, 0] < 0 and vel.grad[1, 2] == 0
    assert vel.grad[2, 2] > 0 and vel.grad[3, 2] > 0 and vel.grad[11, 2] > 0 and vel.grad[18, 2] == 0
    assert force_peaks.grad[2, 0] < 0 and force_peaks.grad[2, 1] < 0
    assert force_peaks.grad[3, 0] < 0 and force_peaks.grad[11, 1] < 0 and not force_peaks.grad[18:].any()
    assert ctx["fp"].grad is None
    # When the foot in crossing (i=2, land==0) is grounded (stance==1), lin_z_gate must not trigger early.
    c_grounded = c.clone()
    c_grounded[2, 0] = 1.0
    _, _, _, m_grounded = mdp.plank_rewards.compute(mdp, state, ctx, c_grounded, c_grounded, c_grounded, cmd, torch.zeros(1, 2), 0.02)
    assert m_grounded["gate/impact"][2] > 0 and m_grounded["gate/lin_z"][2] == 0.0
    assert m_grounded["gate/lin_z"][3] == 1.0 and m_grounded["gate/lin_z"][4].item() == pytest.approx(14 / 15)


def test_m05_body_frame_tolerance_and_impact_threshold():
    pr = make_mdp().plank_rewards
    # Pitch the base 90 degrees. World z is now horizontal in the base frame.
    rot = torch.tensor([[[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]])
    costs = pr.motion_penalties((None, rot, torch.tensor([[0.5, 0, 0.65]])), torch.tensor([[0.6]]))
    assert costs["lin_z"].item() == pytest.approx(0.25)
    assert costs["overspeed"].item() == 0
    f = torch.tensor([[850.0, 0.0]], requires_grad=True)
    cost = pr.impact_penalty(f)
    assert not cost.any()
    cost.sum().backward()
    assert not f.grad.any()
    with pytest.raises(ValueError, match="peak forces"):
        pr.impact_penalty(None)


def test_plank_costs_match_stepwise_and_batched_rollouts_without_leaking_to_flat_env():
    mdp = make_mdp()
    state, ctx, c, cmd = trajectory(mdp, [1.60, 0.0, 1.95, 0.0, 2.0, 0.0])
    state[2][:] = torch.tensor([1.0, 0.0, 0.4])
    ctx["foot_force_peaks"][:] = 1000.0
    initial = torch.zeros(2, 2)
    batched, _, _, metrics = mdp.plank_rewards.compute(mdp, state, ctx, c, c, c, cmd, initial, 0.02)
    torch.testing.assert_close(batched, 0.02 * (metrics["reward/cross"] + metrics["reward/land"]))
    stepwise = []
    for i in range(0, len(c), 2):
        sl = slice(i, i + 2)
        reward, _, initial, _ = mdp.plank_rewards.compute(
            mdp, tuple(x[sl] for x in state), {k: v[sl] for k, v in ctx.items()},
            c[sl], c[sl], c[sl], cmd[sl], initial, 0.02,
        )
        stepwise.append(reward)
    torch.testing.assert_close(torch.cat(stepwise), batched)
    for key in ("lin_z", "overspeed", "impact"):
        assert (metrics[f"raw/{key}"] > 0).all()
        assert (metrics[f"reward/{key}"][::2] < 0).all()
        assert not metrics[f"reward/{key}"][1::2].any()


@pytest.mark.parametrize("disable", [False, True])
def test_local_gates_and_gradients(disable):
    mdp = make_mdp(disable)
    # Board front face is at x=1.58 (center x=1.60, h=0.06); foot half-length is 0.10.
    # x=1.36 -> d=0.12 (inside 0.22 m ramp); x=1.575 -> overlap; x=1.95/2.0 -> post-board landing.
    state, ctx, c, command = trajectory(mdp, [0.0, 1.36, 1.575, 1.95, 2.0])
    c[3:, 0] = 1.0
    prev = torch.cat((c[:1], c[:-1]))
    reward, gate, _, metrics = mdp.plank_rewards.compute(
        mdp, state, ctx, c, prev, -torch.ones_like(c), command, torch.zeros(1, 2), 0.02
    )
    assert gate[0] == 1 and reward[0] == 0
    assert gate[1] < 1 and gate[1] > gate[2]
    assert gate[2].item() == pytest.approx(0.3)
    assert gate[2] < gate[3] < gate[4] < 1
    assert metrics["gate/land"][1] == 0
    torch.testing.assert_close(reward, 0.02 * (metrics["reward/cross"] + metrics["reward/land"]))
    if disable:
        assert not reward.any()
        return
    # Sloped swing_clearance fires both before the board (d=0.12) and over the board (overlap),
    # and is zero on flat ground and on stance feet.
    assert metrics["reward/swing_clearance"][0] == 0
    assert metrics["reward/swing_clearance"][1] < 0
    assert metrics["reward/swing_clearance"][2] < metrics["reward/swing_clearance"][1]
    assert metrics["reward/swing_clearance"][3] == 0
    assert metrics["raw/gait_flight"][2] > 0
    assert not metrics["reward/gait_flight"].any()
    # Disabled legacy terms contribute zero under default clean config.
    assert metrics["reward/touchdown_velocity"].abs().max() == 0
    assert metrics["reward/stance_riser"].abs().max() == 0
    assert metrics["reward/foot_collision"].abs().max() == 0
    assert metrics["reward/obstacle_clearance"].abs().max() == 0
    assert metrics["reward/foot_flatness"].abs().max() == 0
    reward.sum().backward()
    assert ctx["fp"].grad[1, 0, 2] > 0
    assert ctx["fp"].grad[2, 0, 2] > 0
    assert torch.isfinite(ctx["fp"].grad).all()


def test_swing_clearance_zero_when_above_envelope_or_stance():
    mdp = make_mdp(False)
    state, ctx, c, command = trajectory(mdp, [1.36, 1.575, 1.575])
    # High swing foot clears h + margin (0.06 + 0.04 = 0.10 m) -> zero penalty.
    with torch.no_grad():
        ctx["fp"][0, 0, 2] = 0.12
        ctx["fp"][1, 0, 2] = 0.12
        ctx["fp"][2, 0, 2] = 0.02
    # Stance foot (contact=1) does not receive swing_clearance penalty.
    c[2, 0] = 1.0
    ctx["plank_top_prob"][2, 0] = 0.8
    reward, _, _, metrics = mdp.plank_rewards.compute(
        mdp, state, ctx, c, c, torch.zeros_like(c), command, torch.zeros(1, 2), 0.02
    )
    assert metrics["reward/swing_clearance"].abs().max() == 0
    assert metrics["reward/foothold"][2] < 0
    assert reward[2] < 0


def test_track_lin_xy_ignores_vertical_velocity():
    mdp = make_mdp(False)
    state, _, _, command = trajectory(mdp, [0.0, 0.0])
    vel = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.5]])
    state = (state[0], state[1], vel, state[3], state[4], state[5])
    r_xyz = mdp.track_lin(state, command)
    r_xy = mdp.track_lin_xy(state, command)
    assert r_xyz[0].item() == pytest.approx(1.0)
    assert r_xyz[1].item() < r_xyz[0].item()
    torch.testing.assert_close(r_xy, torch.ones(2))


def test_adapter_speed_envelope_and_amp_transfer():
    mdp = make_mdp(False)
    pr = mdp.plank_rewards
    d_pre, d_full = pr.swing_envelope_distances(torch.tensor([[0.6], [1.5]]))
    assert d_pre[1] > d_pre[0] > 0.15
    assert d_full[1] > d_full[0] > 0.06
    assert (d_full < d_pre).all()

    state, _, _, command = trajectory(mdp, [0.0, 0.0, 0.0])
    vel = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.4]])
    state = (state[0], state[1], vel, state[3], state[4], state[5])
    style = torch.full((3,), 0.5)
    track_gate = torch.ones(3)
    terrain_gate = torch.tensor([1.0, 0.3, 0.3])
    r_amp, r_transfer = pr.blend_amp(mdp, state, command, style, track_gate, terrain_gate, 0.6, 1.0, 0.02)
    # Flat ground (terrain_gate=1) has zero transfer and matches pure AMP exactly.
    assert r_transfer[0].item() == 0.0
    assert r_amp[0].item() == pytest.approx(0.6 * 0.02 * 0.5)
    # Near plank (terrain_gate=0.3), track_lin_xy ignores vertical step-over velocity; track_lin penalizes it.
    assert r_transfer[1].item() == pytest.approx(0.6 * 0.02 * 0.7)
    assert r_transfer[2].item() == pytest.approx(r_transfer[1].item())
    pr.transfer_mode = "track_lin"
    _, r_transfer_xyz = pr.blend_amp(mdp, state, command, style, track_gate, terrain_gate, 0.6, 1.0, 0.02)
    assert r_transfer_xyz[2].item() < r_transfer_xyz[1].item()
    pr.transfer_mode = "track_lin_xy"

    cmd_state = torch.tensor([[1.8, 0.0, 0.0], [1.8, 0.0, 0.0]])
    pr.clamp_command_state(cmd_state, torch.tensor([True, False]), 1.6)
    torch.testing.assert_close(cmd_state[:, 0], torch.tensor([1.6, 1.8]))


def test_foothold_uses_plank_top_prob_and_wm_supervision():
    from tgi_genesis.foot_columns import FootColumnField
    from tgi_genesis.g1 import CONTACT_BODIES, XI_NORM_DIM
    from tgi_genesis.heightmap import HeightMap
    from tgi_genesis.world_model import ImpulseWorldModel

    mdp = make_mdp(False)
    pr = mdp.plank_rewards
    assert pr.requires_plank_top and pr.weights["foothold"] == -3.0

    # Frame 0: flat (plank_top_prob=0); Frame 1: plank-top contact even when land==0 and cmd==0.
    state, ctx, _, command = trajectory(mdp, [0.0, 0.0])
    command = command.clone()
    command[1, :] = 0.0
    p_ground = torch.tensor([[1.0, 1.0], [0.9, 0.0]], requires_grad=True)
    p_top = torch.tensor([[0.0, 0.0], [0.75, 0.0]], requires_grad=True)
    ctx["plank_top_prob"] = p_top
    _, _, _, metrics = pr.compute(
        mdp, state, ctx, p_ground, p_ground.detach(), torch.zeros_like(p_ground), command, torch.zeros(1, 2), 0.02
    )
    assert metrics["raw/foothold"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert metrics["reward/foothold"][0].item() == pytest.approx(0.0, abs=1e-6)
    assert metrics["raw/foothold"][1].item() == pytest.approx(0.75)
    assert metrics["reward/foothold"][1].item() == pytest.approx(-3.0 * pr.land_scale * 0.75)
    g_top, g_ground = torch.autograd.grad(
        metrics["reward/foothold"].sum(), (p_top, p_ground), allow_unused=True
    )
    assert g_ground is None
    assert g_top is not None and g_top[1, 0].item() == pytest.approx(-3.0 * pr.land_scale)

    ctx_missing = {k: v for k, v in ctx.items() if k != "plank_top_prob"}
    with pytest.raises(ValueError, match="plank_top_prob"):
        pr.compute(
            mdp, state, ctx_missing, p_ground.detach(), p_ground.detach(), torch.zeros_like(p_ground), command, torch.zeros(1, 2), 0.02
        )

    # Verify ImpulseWorldModel produces p_plank_top == 0 on flat ground, > 0 on plank top, <= p_ground,
    # and smooth Z+XY escape gradients through 3D top_phi.
    h = torch.zeros(101, 51)
    h[65, :] = 0.08  # x in [1.58, 1.62], h=0.08 m
    hm = HeightMap(h, (-1.0, -1.0), 0.04)
    hm.build_edge_field()
    col = FootColumnField(hm, mdp.terrain.foot_grid)
    wm = ImpulseWorldModel(mdp.terrain.wm_dim, [32], mdp.kin.joint_mask(CONTACT_BODIES), column_dim=col.feature_dim)
    with torch.no_grad():
        wm.network[-1].bias.zero_()
        wm.network[-1].bias[70] = 3.0  # high ground support
        wm.network[-1].bias[-2:] = 2.0  # high plank-top logit
    st = (
        torch.tensor([[1.47, 0.0, 0.86]]),
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        mdp.default_q[None],
        torch.zeros(1, NUM_JOINTS),
    )
    fp, body_rot, _ = mdp.kin.forward_poses(st[0], st[1], st[4])
    foot_rot = body_rot[:, 1:3]
    # Foot 0 approaching 1 cm before & 1 cm above plank top (toe at 1.57, z=0.09); Foot 1 on flat ground.
    fp = fp.clone().detach()
    fp[0, 0] = torch.tensor([1.47, 0.0, 0.09])
    fp[0, 1] = torch.tensor([0.0, -0.1, 0.0])
    fp.requires_grad_()
    geo = col.geometry(fp, foot_rot)
    geo["ax"], geo["org"] = mdp.kin.joint_frames(st[0], st[1], st[4])
    tf = mdp.terrain.wm_features(st[0], st[1], fp, foot_rot)[0]
    tgt = mdp.default_q[None]
    xi_n = torch.zeros(1, XI_NORM_DIM)
    _, _, _, p_g, _, p_plank_top = wm.step_full(
        st, tf, tgt, tgt, xi_n, geo, return_ground=True, return_wall=True, return_plank_top=True
    )
    assert p_plank_top[0, 1].item() == pytest.approx(0.0, abs=1e-7)
    assert 0.0 < p_plank_top[0, 0].item() <= p_g[0, 0].item() + 1e-6
    (-p_plank_top[0, 0]).backward()
    # Minimizing p_plank_top pushes foot 0 away from plank (-X) and UP (+Z).
    assert fp.grad[0, 0, 0].item() < 0.0
    assert fp.grad[0, 0, 2].item() > 0.0


def test_gait_flight_penalizes_double_flight_up_to_2mps_and_is_zero_on_single_support():
    mdp = make_mdp(legacy=True)
    # x=0.0: flat double-flight; x=1.575: crossing double-flight at 0.4 and 1.8 m/s;
    # x=1.575: single support (c=[0, 1]); x=1.575: standing (cmd=0).
    state, ctx, c, _ = trajectory(mdp, [0.0, 1.575, 1.575, 1.575, 1.575])
    with torch.no_grad():
        ctx["fp"][:, 0, 2] = 0.14
        ctx["fp"][:, 1, 2] = 0.04
    c[3, 1] = 1.0
    c.requires_grad_()
    command = torch.tensor([[0.6, 0.0, 0.0], [0.4, 0.0, 0.0], [1.8, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    _, _, _, metrics = mdp.plank_rewards.compute(
        mdp, state, ctx, c, c.detach(), torch.zeros_like(c), command, torch.zeros(1, 2), 0.02
    )
    assert metrics["reward/gait_flight"][0].item() == 0.0
    assert metrics["reward/gait_flight"][1].item() < 0.0
    assert metrics["reward/gait_flight"][2].item() < 0.0
    assert metrics["reward/gait_flight"][3].item() == 0.0
    assert metrics["reward/gait_flight"][4].item() == 0.0
    # Dedicated hop monitors track double-flight inside cross (all speeds vs walking < 1.0 m/s).
    torch.testing.assert_close(
        metrics["monitor/cross_flight_rate"], torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0])
    )
    torch.testing.assert_close(
        metrics["monitor/cross_walk_flight_rate"], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    )
    metrics["reward/gait_flight"].sum().backward()
    # Contact logits receive positive gradient (keep a foot grounded); zero direct -z conflict with swing_clearance.
    assert c.grad[1, 0].item() > 0.0 and c.grad[1, 1].item() > 0.0
    assert ctx["fp"].grad is None or ctx["fp"].grad[1, :, 2].abs().max().item() == 0.0


def test_edge_triggers_ungated_on_approach_and_is_zero_in_air_or_flat():
    mdp = make_mdp(False)
    # Board at x=1.60 (hm_res=0.04 -> edge=1 at 1.56, 1.60, 1.64; ramp out to 1.52..1.68).
    # x=0.0: flat stance; x=1.45: pre-board stance (toe at 1.55 in edge band, land==0);
    # x=1.45 airborne: swing foot over edge band.
    state, ctx, c, command = trajectory(mdp, [0.0, 1.45, 1.45])
    c[0, 0] = 1.0
    c[1, 0] = 1.0
    c[2, 0] = 0.0
    _, _, _, metrics = mdp.plank_rewards.compute(
        mdp, state, ctx, c, c, torch.zeros_like(c), command, torch.zeros(1, 2), 0.02
    )
    assert metrics["reward/edge"][0].item() == 0.0
    assert metrics["gate/land"][1].item() == 0.0
    # Fires on pre-board approach even though land gate is 0, and stays 0 when airborne.
    assert metrics["raw/edge"][1].item() > 0.0
    assert metrics["reward/edge"][1].item() < 0.0
    assert metrics["reward/edge"][2].item() == 0.0
    metrics["reward/edge"][1].backward()
    # Gradient pushes the approach foot away from the board (-x).
    assert ctx["fp"].grad[1, 0, 0].item() < 0.0


def test_grouped_base_matches_milestone_coefficients():
    flat = load_config(ROOT / "config_amp.json")
    mixed = load_config(ROOT / "config_amp_plank.json")
    for key, value in flat.reward.items():
        assert mixed.reward[key] == value
    # Both runs start the style ramp 200 iterations after policy updates begin and share AMP discriminator steps.
    delay = mixed.policy["wm_only_iters"] + flat.amp_prior["delay_iters"] - flat.policy["wm_only_iters"]
    assert mixed.amp_prior == dict(flat.amp_prior, delay_iters=delay, steps=2)
    assert mixed.reward["base_scale"] == 1 - flat.amp_prior["lerp"]
    assert mixed.log_dir != flat.log_dir


def test_impulse_plank_cold_start_schedule():
    cfg = load_config(ROOT / "config_amp_plank.json")
    assert cfg.resume is None and Path(cfg.log_dir).name == "v0.5.4.52-vfwd-swing-gate"
    assert cfg.iterations == 40000
    assert (cfg.num_envs, cfg.utd, cfg.buffer_steps) == (8192, 0.8, 100)
    assert cfg.world_model["use_foot_column_contact"] and cfg.world_model["wm_gate"] == 0
    assert cfg.world_model["peak_force_weight"] == 0.5
    assert (cfg.world_model["batches"], cfg.world_model["window"], cfg.world_model["batch_size"]) == (4, 8, 2048)
    pi = cfg.policy
    assert pi["optimizer"] == "muon" and pi["critic_hidden"] == [512, 256]
    assert pi["lr"] == 3.5e-4 and pi["muon_lr_mult"] == 2.0 and cfg.world_model["lr"] == 2e-4
    assert pi["lr_decay_iters"] == 50000
    assert (pi["horizon"], pi["updates"], pi["wm_only_iters"]) == (48, 1, 300)
    assert (pi["gn_gate"], pi["pg_event"]) == (10.0, 0.3)
    assert cfg.terrain["thin_plank_only"] and cfg.terrain["hurdle_spacing"] == [0.55, 2.0]
    assert cfg.amp_prior["delay_iters"] == 500 and cfg.amp_prior["steps"] == 2
    assert cfg.reward["land"]["impact"]["enabled"] and cfg.reward["cross"]["motion"]["enabled"]
    assert cfg.reward["land"]["impact"]["threshold_n"] == 850.0
    assert cfg.reward["land"]["impact"]["recovery_seconds"] == 0.3
    assert cfg.reward["cross"]["motion"]["lin_z_recovery_seconds"] == 0.3
    assert cfg.reward["cross"]["motion"]["weights"]["lin_z"] == -0.5
    assert cfg.reward["cross"]["swing"]["distance"] == 0.12
    assert cfg.reward["cross"]["swing"]["distance_vel_gain"] == 0.08
    assert cfg.reward["cross"]["swing"]["full_distance"] == 0.04
    assert cfg.reward["cross"]["swing"]["full_distance_vel_gain"] == 0.04
    assert cfg.reward["cross"]["swing"]["weights"]["swing_clearance"] == -10.0
    assert cfg.reward["cross"]["swing"]["weights"]["wall_contact"] == -1.0
    assert cfg.reward["land"]["placement"]["weights"]["foothold"] == -3.0
    assert cfg.reward["land"]["placement"]["weights"]["edge"] == -1.5
    assert cfg.reward["gates"]["recovery_seconds"] == 0.3
    assert cfg.reward["gates"]["transfer_mode"] == "track_lin_xy"


def test_flat_control_only_changes_physics_and_log_dir():
    plank = load_config(ROOT / "config_amp_plank.json")
    flat = load_config(ROOT / "config_amp_flat_plank.json")
    assert Path(flat.log_dir).name == "v0.5.4.52-vfwd-swing-gate_pure_gait"
    assert vars(flat) == dict(
        vars(plank), log_dir=flat.log_dir, terrain=dict(plank.terrain, thin_plank_only=False)
    )


def test_plank_config_rejects_old_adam_checkpoint(tmp_path):
    saved = tmp_path / "old.pt"
    torch.save({"config": vars(load_config(ROOT / "config_amp_impulse.json"))}, saved)
    with pytest.raises(ValueError, match="Policy optimizer mismatch"):
        load_config(ROOT / "config_amp_plank.json", resume=str(saved))


def test_flat_plank_resume_into_thin_plank_adapts_normalizers_and_wm_only_window(tmp_path):
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.trainer import Trainer

    flat_cfg = load_config(ROOT / "config_amp_flat_plank.json", restore_training_config=False)
    for cfg_obj in (flat_cfg,):
        cfg_obj.device = "cpu"
        cfg_obj.log_dir = str(tmp_path / "flat_run")
        cfg_obj.num_envs = 4
        cfg_obj.buffer_steps = 20
        cfg_obj.warmup_steps = 12
        cfg_obj.iterations = 2000
        cfg_obj.compile_world_model = False
        cfg_obj.compile_policy = False
        cfg_obj.world_model["hidden"] = [32, 32]
        cfg_obj.policy["hidden"] = [32, 32]
        cfg_obj.policy["critic_hidden"] = [32, 32]
        cfg_obj.fpm["hidden"] = [16, 16]
        cfg_obj.amp_prior["frames"] = 4
        cfg_obj.amp_prior["hidden"] = [32, 16]
        cfg_obj.reward["w_turn_progress"] = 0.0

    class _FakeSim(FakeLocoSim):
        def __init__(self, num_envs: int, *, non_flat: bool = False):
            super().__init__(num_envs, "cpu")
            self.plank = torch.zeros(num_envs, dtype=torch.bool)
            self._non_flat = non_flat

        def heightmap(self, device, **kwargs):
            if self._non_flat:
                return Board().heightmap(device, 0.04)
            return super().heightmap(device, **kwargs)

        def step(self, action_mj: torch.Tensor):
            tr = super().step(action_mj)
            tr["plank"] = self.plank.clone()
            return tr

    flat_trainer = Trainer(flat_cfg, sim=_FakeSim(4))
    flat_trainer.iteration = 100
    # Simulate flat-ground zero variance on terrain channels
    inv_dim = flat_trainer.mdp.critic_dim - flat_trainer.mdp.terrain.wm_dim - 2 - 6 - 3 - 9 - flat_trainer.mdp.terrain.critic_dim
    nb = flat_trainer.mdp.terrain.base_grid.shape[0]
    end = inv_dim + flat_trainer.mdp.terrain.wm_dim
    for norm in (flat_trainer.world_model.input_normalizer, flat_trainer.critic.norm):
        norm.var[inv_dim + 1 : inv_dim + 1 + nb] = 0.0
        norm.var[inv_dim + 1 + nb + 2 : end] = 0.0
    ckpt = tmp_path / "flat_last.pt"
    flat_trainer.save(ckpt)

    plank_cfg = load_config(ROOT / "config_amp_plank.json", resume=str(ckpt))
    plank_cfg.device = "cpu"
    plank_cfg.log_dir = str(tmp_path / "plank_run")
    plank_cfg.num_envs = 4
    plank_cfg.iterations = 2000
    plank_cfg.compile_world_model = False
    plank_cfg.compile_policy = False
    plank_cfg.amp_prior["frames"] = 4
    plank_cfg.amp_prior["hidden"] = [32, 16]
    plank_cfg.terrain["adapt_iters"] = 500
    plank_cfg.reward["w_turn_progress"] = 0.0
    plank_trainer = Trainer(plank_cfg, sim=_FakeSim(4, non_flat=True))
    plank_trainer.load(ckpt)

    assert plank_trainer.adapt_until == 600
    for norm in (plank_trainer.world_model.input_normalizer, plank_trainer.critic.norm):
        assert float(norm.var[inv_dim + 1 : inv_dim + 1 + nb].min()) >= 0.04**2 - 1e-7
        assert float(norm.var[inv_dim + 1 + nb + 2 : end].min()) >= 0.04**2 - 1e-7

    # Resuming an existing thin-plank checkpoint must not re-trigger the WM-only adaptation window
    plank_trainer.iteration = 700
    plank_ckpt = tmp_path / "plank_last.pt"
    plank_trainer.save(plank_ckpt)
    plank_trainer2 = Trainer(plank_cfg, sim=_FakeSim(4, non_flat=True))
    plank_trainer2.load(plank_ckpt)
    assert plank_trainer2.adapt_until == 600


def test_ground_contact_excludes_wall_kicks_across_sim_wm_rewards_and_fpm():
    from tests.test_world_model_and_pipeline import FakeLocoSim
    from tgi_genesis.buffer import ReplayBuffer
    from tgi_genesis.foot_columns import FootColumnField
    from tgi_genesis.foot_pred import foothold_labels
    from tgi_genesis.g1 import CONTACT_BODIES, XI_DIM
    from tgi_genesis.heightmap import HeightMap
    from tgi_genesis.mdp import flatten_state, normalize_xi
    from tgi_genesis.sim_genesis import GenesisLocoSim
    from tgi_genesis.trainer import Trainer
    from tgi_genesis.world_model import ImpulseWorldModel

    # 1. Contact-normal filter handles both high upward wall friction (false-positive trap)
    #    and simultaneous floor + hard horizontal wall jam (false-negative trap).
    foot_links = torch.tensor([10, 20], dtype=torch.long)
    contacts = {
        "geom_a": torch.tensor([[5, 5, 5, 5], [5, 5, 5, 5]]),
        "link_a": torch.tensor([[10, 20, 10, 99], [10, 10, 20, 20]]),
        "link_b": torch.zeros(2, 4, dtype=torch.long),
        "normal": torch.tensor(
            [
                # Env 0: foot 0 hits 81-deg wall with huge upward friction (+240 N); foot 1 on flat floor; padded slot; non-foot
                [[-0.988, 0.0, 0.156], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                # Env 1: foot 0 stands on plank top (+150 N) AND jams plank face (-400 N); foot 1 pure vertical wall hit
                [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        ),
        "position": torch.tensor(
            [
                [[1.58, 0.0, 0.05], [0.0, 0.0, 0.00], [1.60, 0.0, 0.10], [1.60, 0.0, 0.10]],
                [[1.60, 0.0, 0.08], [1.58, 0.0, 0.05], [1.58, 0.0, 0.05], [0.0, 0.0, 0.00]],
            ]
        ),
        "force_a": torch.tensor(
            [
                [[-200.0, 0.0, 240.0], [180.0, 0.0, 200.0], [0.0, 0.0, 500.0], [0.0, 0.0, 500.0]],
                [[0.0, 0.0, 150.0], [-400.0, 0.0, 50.0], [-120.0, 0.0, 140.0], [0.0, 0.0, 0.0]],
            ]
        ),
        "force_b": torch.zeros(2, 4, 3),
        "valid_mask": torch.tensor([[True, True, False, True], [True, True, True, False]]),
    }
    ground_fz, top_fz = GenesisLocoSim.ground_and_top_fz_from_contacts(contacts, 1, 10, foot_links)
    torch.testing.assert_close(ground_fz, torch.tensor([[0.0, 200.0], [150.0, 0.0]]))
    torch.testing.assert_close((ground_fz > 1.0).float(), torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    torch.testing.assert_close(top_fz, torch.tensor([[0.0, 0.0], [150.0, 0.0]]))
    torch.testing.assert_close((top_fz > 1.0).float(), torch.tensor([[0.0, 0.0], [1.0, 0.0]]))

    # 2. ImpulseWorldModel splits total contact (logits) from pure ground support (return_ground=True).
    mdp = make_mdp(False)
    field = FootColumnField(mdp.terrain.hm, mdp.terrain.foot_grid)
    wm = ImpulseWorldModel(
        mdp.terrain.wm_dim, [32], mdp.kin.joint_mask(CONTACT_BODIES), column_dim=field.feature_dim
    )
    with torch.no_grad():
        # Force high wall_prob logit (+4) and neutral ground logit (0).
        wm.network[-1].bias.zero_()
        wm.network[-1].bias[wm.base_out :: 4] = 4.0

    h = torch.zeros(101, 51)
    h[65, :] = 0.10  # x=1.60, front face at x=1.58
    hm = HeightMap(h, (-1.0, -1.0), 0.04)
    hm.build_edge_field()
    col = FootColumnField(hm, mdp.terrain.foot_grid)
    state = (
        torch.tensor([[1.47, 0.0, 0.86]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        mdp.default_q.unsqueeze(0),
        torch.zeros(1, NUM_JOINTS),
    )
    fp, body_rot, _ = mdp.kin.forward_poses(state[0], state[1], state[4])
    foot_rot = body_rot[:, 1:3]
    # Shift foot 0 to x=1.475 (toe at 1.575, 5 mm from wall x=1.58), z=0.085 (airborne above floor, below 10 cm top).
    fp = fp.clone()
    fp[0, 0] = torch.tensor([1.475, 0.0, 0.085])
    fp[0, 1] = torch.tensor([0.0, -0.1, 0.0])  # foot 1 standing on flat floor
    geo = col.geometry(fp, foot_rot)
    geo["ax"], geo["org"] = mdp.kin.joint_frames(state[0], state[1], state[4])
    tf = mdp.terrain.wm_features(state[0], state[1], fp, foot_rot)[0]
    xi_n = normalize_xi(torch.zeros(1, XI_DIM))
    _, logits_any, _, p_any = wm.step_full(state, tf, state[4], state[4], xi_n, geo)
    _, logits_g, _, p_ground = wm.step_full(state, tf, state[4], state[4], xi_n, geo, return_ground=True)
    torch.testing.assert_close(logits_any, logits_g)
    # Foot 0 kicked the wall while airborne: total contact is high, pure ground support stays near zero.
    assert p_any[0, 0].item() > 0.85
    assert logits_g.sigmoid()[0, 0].item() > 0.85
    assert p_ground[0, 0].item() < 0.05
    # Foot 1 stands on flat floor: both agree.
    torch.testing.assert_close(p_ground[0, 1], p_any[0, 1], atol=1e-5, rtol=1e-5)

    # 3. Independent g1 supervision in compute_wm_loss disambiguates (c1=1, g1=0) even at low z < GATE_EPS.
    cfg = load_config(ROOT / "config_amp_plank.json", restore_training_config=False)
    cfg.device = "cpu"
    cfg.num_envs = 2
    cfg.buffer_steps = 16
    cfg.warmup_steps = 8
    cfg.compile_world_model = False
    cfg.compile_policy = False
    cfg.world_model.update(hidden=[32], window=1, batch_size=2)
    cfg.policy.update(hidden=[32], critic_hidden=[32], horizon=4, batch_size=2)
    cfg.fpm.update(hidden=[16], batch_size=2)
    cfg.amp_prior.update(frames=4, hidden=[16], batch_size=2)
    cfg.reward["w_turn_progress"] = 0.0

    class _WallSim(FakeLocoSim):
        def __init__(self):
            super().__init__(2, "cpu")
            self.plank = torch.ones(2, dtype=torch.bool)
            self._t = 0

        def heightmap(self, device, **kwargs):
            return Board().heightmap(device, 0.04)

        def step(self, action_mj):
            tr = super().step(action_mj)
            tr["plank"] = self.plank.clone()
            # Step 1: foot 0 wall-only hit (c1=1, g1=0); foot 1 floor stance (c1=1, g1=1).
            self._t += 1
            if self._t % 2 == 1:
                tr["c1"] = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
                tr["g1"] = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
                tr["plank_top"] = torch.zeros(2, 2)
            else:
                tr["c1"] = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
                tr["g1"] = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
                tr["plank_top"] = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
                s1_mod = tr["s1"].clone()
                s1_mod[1, 0] = 1.60
                tr["s1"] = s1_mod
            return tr

    tr_obj = Trainer(cfg, sim=_WallSim())
    tr_obj.collect(4, use_fpm=False)
    # 3a. c0 and g0 histories remain strictly separated in ReplayBuffer (Critic gets c0+c_h, rewards get g0+g_h).
    bdata = tr_obj.buffer.data
    assert bdata["c0"][1, 0, 0].item() == 1.0 and bdata["g0"][1, 0, 0].item() == 0.0
    assert bdata["c0"][1, 1, 0].item() == 1.0 and bdata["g0"][1, 1, 0].item() == 0.0
    # 3b. On a low-z plank-base wall hit (c1=1, g1=0), g1 supervision pushes ground logit down (positive grad)
    #     while c1-only supervision gives near-zero gradient when wall_prob is already high.
    s_low = flatten_state(
        (
            torch.tensor([[1.47, 0.0, 0.78]]),
            torch.eye(3).unsqueeze(0),
            torch.zeros(1, 3),
            torch.zeros(1, 3),
            mdp.default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
    )
    with torch.no_grad():
        tr_obj.world_model.network[-1].bias.zero_()
        tr_obj.world_model.network[-1].bias[70] = 2.0  # foot 0 ground load logit high (p_ground ~ 0.88)
        tr_obj.world_model.network[-1].bias[tr_obj.world_model.base_out] = 4.0  # foot 0 wall_prob high
    s_w = s_low[:, None]
    a_w = torch.zeros(1, 1, NUM_JOINTS)
    xi_w = torch.zeros(1, 1, XI_DIM)
    c1_w = torch.tensor([[[1.0, 1.0]]])
    g1_w = torch.tensor([[[0.0, 1.0]]])
    f1_w = torch.zeros(1, 1, 2, 3)
    f1_peak_w = torch.zeros(1, 1, 2)
    m_w = torch.ones(1, 1)
    tr_obj.world_model.zero_grad()
    loss_no_g, *_ = tr_obj.updates.compute_wm_loss(s_w, a_w, a_w, xi_w, s_w, c1_w, m_w, f1_w, None, None, f1_peak_w)
    loss_no_g.backward()
    grad_no_g = tr_obj.world_model.network[-1].bias.grad[70].item()
    tr_obj.world_model.zero_grad()
    loss_with_g, _, _, _, ground_stats, _ = tr_obj.updates.compute_wm_loss(
        s_w, a_w, a_w, xi_w, s_w, c1_w, m_w, f1_w, g1_w, torch.tensor([[[0.0, 0.0]]]), f1_peak_w
    )
    loss_with_g.backward()
    grad_with_g = tr_obj.world_model.network[-1].bias.grad[70].item()
    assert loss_with_g.item() > loss_no_g.item() + 0.1
    assert grad_with_g > grad_no_g + 0.01  # gradient descent reduces foot 0 ground logit toward 0

    # 3c. Verify all WM ground-contact + plank_top monitors and 2 sim monitors report expected values.
    tr_obj.updates.ground_stats.zero_()
    tr_obj.updates.ground_stats.add_(ground_stats)
    rep = tr_obj.updates.report_ground_contact()
    assert rep["wm_ground_bce"] > 0.5
    assert 0.0 <= rep["wm_ground_acc"] <= 1.0
    assert 0.0 <= rep["wm_contact_acc"] <= 1.0
    assert rep["wm_wall_only_ground_prob"] > 0.5  # foot 0 is wall-only (c1=1, g1=0) with high ground bias (+2.0)
    assert rep["wm_wall_only_count"] == 1
    assert rep["wm_ground_gate_conflict"] == 0.0  # foot 1 is on floor (phi <= 0.04)
    assert rep["wm_ground_gate_conflict_first"] == 0.0
    assert rep["wm_plank_top_pos_count"] == 0
    assert 0.0 <= rep["wm_plank_top_acc"] <= 1.0

    # Verify plank_top supervision updates top head bias without perturbing p_ground bias, and reports recall/conflict.
    s_top = flatten_state(
        (
            torch.tensor([[1.60, 0.0, 0.84]]),
            torch.eye(3).unsqueeze(0),
            torch.zeros(1, 3),
            torch.zeros(1, 3),
            mdp.default_q.unsqueeze(0),
            torch.zeros(1, NUM_JOINTS),
        )
    )[:, None]
    with torch.no_grad():
        tr_obj.world_model.network[-1].bias.zero_()
        tr_obj.world_model.network[-1].bias[70] = 3.0
        tr_obj.world_model.network[-1].bias[-2:] = -2.0
    tr_obj.world_model.zero_grad()
    loss_top, _, _, _, top_stats, _ = tr_obj.updates.compute_wm_loss(
        s_top,
        a_w,
        a_w,
        xi_w,
        s_top,
        torch.ones(1, 1, 2),
        m_w,
        f1_w,
        torch.ones(1, 1, 2),
        torch.tensor([[[1.0, 0.0]]]),
        f1_peak_w,
    )
    loss_top.backward()
    # Positive plank_top=1 pushes top logit up (negative gradient on bias[-2]).
    assert tr_obj.world_model.network[-1].bias.grad[-2].item() < -0.05
    tr_obj.updates.ground_stats.add_(top_stats)
    rep_top = tr_obj.updates.report_ground_contact()
    assert rep_top["wm_plank_top_pos_count"] == 1
    assert rep_top["wm_plank_top_bce"] > 0.1
    assert rep_top["wm_plank_top_gate_conflict"] == pytest.approx(0.0)
    assert rep_top["wm_plank_top_gate_conflict_first"] == pytest.approx(0.0)
    assert rep_top["wm_plank_top_cap_conflict"] == pytest.approx(0.0)
    assert rep_top["wm_plank_top_cap_conflict_first"] == pytest.approx(0.0)

    # Low p_ground on plank top (top_gate open, but top_gate * p_ground <= 0.5) must trip cap_conflict without gate_conflict.
    with torch.no_grad():
        tr_obj.world_model.network[-1].bias[70] = -2.0
    _, _, _, _, cap_stats, _ = tr_obj.updates.compute_wm_loss(
        s_top,
        a_w,
        a_w,
        xi_w,
        s_top,
        torch.ones(1, 1, 2),
        m_w,
        f1_w,
        torch.ones(1, 1, 2),
        torch.tensor([[[1.0, 0.0]]]),
        f1_peak_w,
    )
    tr_obj.updates.ground_stats.add_(cap_stats)
    rep_cap = tr_obj.updates.report_ground_contact()
    assert rep_cap["wm_plank_top_gate_conflict"] == pytest.approx(0.0)
    assert rep_cap["wm_plank_top_cap_conflict"] == pytest.approx(1.0)
    assert rep_cap["wm_plank_top_cap_conflict_first"] == pytest.approx(1.0)

    # Raised state (z=1.10 -> phi > GATE_EPS=0.04) labeled g1=1 must trigger both full and first-step conflict == 1.0.
    s_air = s_w.clone()
    s_air[..., 2] = 1.10
    _, _, _, _, gs_conflict, _ = tr_obj.updates.compute_wm_loss(
        s_air, a_w, a_w, xi_w, s_air, c1_w, m_w, f1_w, g1_w, None, f1_peak_w
    )
    tr_obj.updates.ground_stats.add_(gs_conflict)
    rep_conflict = tr_obj.updates.report_ground_contact()
    assert rep_conflict["wm_ground_gate_conflict"] == pytest.approx(1.0)
    assert rep_conflict["wm_ground_gate_conflict_first"] == pytest.approx(1.0)

    # Sim monitors: wall-only hits, zero logical conflicts, plank-top support, and horizontal sole overlap stance.
    assert float(tr_obj.sim_wall_only_sum) > 0.0
    assert float(tr_obj.sim_ground_gt_contact_sum) == 0.0
    assert float(tr_obj.sim_plank_top_contact_sum) == 2.0
    assert float(tr_obj.sim_plank_overlap_stance_sum) == 4.0
    assert tr_obj.sim_contact_count == 4 * 2 * 2

    # 4. Downstream swing_clearance / edge / foothold keep full lifting gradient when using p_ground.
    st, ctx, _, cmd = trajectory(mdp, [1.475])
    with torch.no_grad():
        ctx["fp"][0, 0, 2] = 0.05
    r_merged, _, _, m_merged = mdp.plank_rewards.compute(
        mdp, st, ctx, p_any.detach(), torch.zeros_like(p_any), torch.zeros_like(p_any), cmd, torch.zeros(1, 2), 0.02
    )
    r_ground, _, _, m_ground = mdp.plank_rewards.compute(
        mdp, st, ctx, p_ground.detach(), torch.zeros_like(p_ground), torch.zeros_like(p_ground), cmd, torch.zeros(1, 2), 0.02
    )
    assert m_ground["raw/swing_clearance"][0].item() > 5.0 * m_merged["raw/swing_clearance"][0].item()
    assert m_ground["raw/edge"][0].item() < 0.1 * m_merged["raw/edge"][0].item()

    # 5. FPM foothold_labels ignores a mid-air wall kick (c1=1, g1=0) and labels the real touchdown instead.
    buf = ReplayBuffer(8, 1, "cpu", foot_forces=True)
    base_state = flatten_state(state)
    for t in range(6):
        s_t = base_state.clone()
        s_t[0, 0] = float(t) * 0.2
        foot1_g = 0.0 if t == 3 else 1.0  # foot 1 lifts at t=3 and lands at t=4 so both feet have valid labels
        c1 = torch.tensor([[1.0 if t in (0, 2, 5) else 0.0, foot1_g]])
        g1 = torch.tensor([[1.0 if t in (0, 5) else 0.0, foot1_g]])  # t=2 is wall kick only for foot 0
        buf.add(
            {
                "s": s_t,
                "s1": s_t,
                "a": torch.zeros(1, NUM_JOINTS),
                "a_prev": torch.zeros(1, NUM_JOINTS),
                "c1": c1,
                "g1": g1,
                "f1": torch.zeros(1, 2, 3),
                "f1_peak": torch.zeros(1, 2),
                "cmd": torch.tensor([[0.6, 0.0, 0.0]]),
                "cmd_state": torch.zeros(1, 8),
                "xi": torch.zeros(1, XI_DIM),
                "ep_step": torch.tensor([t], dtype=torch.int32),
                "done": torch.tensor([False]),
                "amp_ok": torch.tensor([1.0]),
            }
        )
    labels, valid, _ = foothold_labels(buf, mdp.kin)
    assert valid[1, 0].item()
    # At t=1 (x=0.2), next real touchdown for foot 0 is at t=5 (x=1.0 -> rel x ~ +0.8), NOT wall kick at t=2 (rel x ~ +0.2).
    assert labels[1, 0, 0, 0].item() > 0.6


def test_wall_contact_penalty_unmasked_detach_ground_and_wm_identity():
    from tgi_genesis.foot_columns import FootColumnField
    from tgi_genesis.g1 import CONTACT_BODIES, XI_NORM_DIM
    from tgi_genesis.heightmap import HeightMap
    from tgi_genesis.world_model import ImpulseWorldModel

    mdp = make_mdp(False)
    pr = mdp.plank_rewards
    assert pr.requires_wall_prob and pr.weights["wall_contact"] == -1.0

    # Frame 0: moving (0.6 m/s) with wall_prob=0.8, p_ground=0.2 (even outside forward corridor, cross=0)
    # Frame 1: standing / in-place turn (vx=vy=0) with wall_prob=0.8 -> STILL penalized (covers turning & braking kicks).
    # Frame 2: firmly grounded stance (p_ground=1.0) -> 0.0.
    state, ctx, _, command = trajectory(mdp, [0.0, 0.0, 0.0])
    command = command.clone()
    command[1, :] = torch.tensor([0.0, 0.0, 1.0])
    command[2, :] = 0.0
    p_ground = torch.tensor([[0.2, 0.0], [0.2, 0.0], [1.0, 1.0]], requires_grad=True)
    wall_prob = torch.tensor([[0.8, 0.0], [0.8, 0.0], [0.8, 0.0]], requires_grad=True)
    ctx["wall_prob"] = wall_prob
    _, _, _, metrics = pr.compute(
        mdp, state, ctx, p_ground, p_ground.detach(), torch.zeros_like(p_ground), command, torch.zeros(1, 2), 0.02
    )
    assert metrics["raw/wall_contact"][0].item() == pytest.approx(0.64)
    assert metrics["raw/wall_contact"][1].item() == pytest.approx(0.64)
    assert metrics["raw/wall_contact"][2].item() == pytest.approx(0.0)
    assert metrics["reward/wall_contact"][0].item() == pytest.approx(-1.0 * pr.cross_scale * 0.64)
    assert metrics["reward/wall_contact"][1].item() == pytest.approx(-1.0 * pr.cross_scale * 0.64)
    assert metrics["reward/wall_contact"][2].item() == pytest.approx(0.0)

    # Gradient must flow strictly through wall_prob (negative -> lower wall_prob) and NEVER through p_ground.
    g_wall, g_ground = torch.autograd.grad(
        metrics["reward/wall_contact"].sum(), (wall_prob, p_ground), allow_unused=True
    )
    assert g_ground is None
    assert g_wall is not None and g_wall[0, 0].item() == pytest.approx(-1.0 * pr.cross_scale * 0.8)
    assert g_wall[1, 0].item() == pytest.approx(-1.0 * pr.cross_scale * 0.8)
    assert g_wall[2, 0].item() == pytest.approx(0.0)

    # Verify ImpulseWorldModel.step_full(..., return_ground=True, return_wall=True) identity:
    # p_load == p_ground + (1 - p_ground) * wall_prob.
    h = torch.zeros(101, 51)
    h[65, :] = 0.10
    hm = HeightMap(h, (-1.0, -1.0), 0.04)
    hm.build_edge_field()
    col = FootColumnField(hm, mdp.terrain.foot_grid)
    mdp.columns = col
    wm = ImpulseWorldModel(mdp.terrain.wm_dim, [32], mdp.kin.joint_mask(CONTACT_BODIES), column_dim=col.feature_dim)
    st = (
        torch.tensor([[1.47, 0.0, 0.80]]),
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        mdp.default_q[None],
        torch.zeros(1, NUM_JOINTS),
    )
    fp, body_rot, _ = mdp.kin.forward_poses(st[0], st[1], st[4])
    geo = mdp.impulse_geometry(st, fp, body_rot[:, 1:3])
    tf = mdp.terrain.wm_features(st[0], st[1], fp, body_rot[:, 1:3])[0]
    tgt = mdp.default_q[None]
    xi_n = torch.zeros(1, XI_NORM_DIM)
    _, logits, _, p_g, w_p = wm.step_full(st, tf, tgt, tgt, xi_n, geo, return_ground=True, return_wall=True)
    p_load = torch.sigmoid(logits)
    torch.testing.assert_close(p_load, p_g + (1.0 - p_g) * w_p, atol=1e-4, rtol=1e-4)


def test_swing_clearance_vfwd_gate_and_wall_blend():
    mdp = make_mdp(False)
    # Board front face at x=1.58 (h=0.06, margin=0.04 -> full h_req=0.10), foot half-len=0.10.
    # At cmd=0.6: d_pre=0.168, d_full=0.064, v_ref=0.72.
    # Frame 0: x=1.40 (d=0.08 > 0.04), v_fwd=-0.5 -> gated to 0 (no liftoff cliff).
    # Frame 1: x=1.40 (d=0.08), v_fwd=+0.36 (0.5 * v_ref) -> partial front ramp.
    # Frame 2: x=1.40 (d=0.08), v_fwd=+1.0 (> v_ref) -> full front ramp.
    # Frame 3: x=1.465 (lead=1.565 -> d=0.02 < 0.04), v_fwd=-0.5 -> wall_blend=0.5 protects near wall.
    # Frame 4: x=1.485 (lead=1.585 -> d=0.00), v_fwd=-0.5 -> wall_blend=1.0 full near-wall protection.
    # Frame 5: x=1.575 (overlap), v_fwd=-0.5 -> h_req_over untouched (0.10 m).
    state, ctx, c, command = trajectory(mdp, [1.40, 1.40, 1.40, 1.465, 1.485, 1.575])
    with torch.no_grad():
        ctx["fp"][:, 0, 2] = 0.01
    fv = torch.zeros_like(ctx["fp"])
    fv[:, 0, 0] = torch.tensor([-0.5, 0.36, 1.0, -0.5, -0.5, -0.5])
    fv.requires_grad_()
    ctx["fv"] = fv
    _, _, _, m = mdp.plank_rewards.compute(
        mdp, state, ctx, c, c, torch.zeros_like(c), command, torch.zeros(1, 2), 0.02
    )
    raw_sc = m["raw/swing_clearance"]
    assert raw_sc[0].item() == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < raw_sc[1].item() < raw_sc[2].item()
    assert raw_sc[3].item() == pytest.approx(0.5 * 0.10 - 0.01, abs=1e-4)
    assert raw_sc[4].item() == pytest.approx(0.10 - 0.01, abs=1e-4)
    assert raw_sc[5].item() == pytest.approx(0.10 - 0.01, abs=1e-4)
    # Forward velocity must be detached so BPTT cannot game the gate by pulling the foot backward.
    m["reward/swing_clearance"].sum().backward()
    assert fv.grad is None
    assert ctx["fp"].grad[0, 0, 2].item() == 0.0
    assert ctx["fp"].grad[2, 0, 2].item() > 0.0
    assert ctx["fp"].grad[4, 0, 2].item() > 0.0
    assert ctx["fp"].grad[5, 0, 2].item() > 0.0



