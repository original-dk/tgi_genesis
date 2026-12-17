"""Cross/land reward timing and flat-checkpoint compatibility."""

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
from tgi_genesis.plank_rewards import recovery_trace, touchdown_velocity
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


def make_mdp(disable=False):
    cfg = load_config(ROOT / "config_amp_plank.json")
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
    state = base, rot, base, base, q, torch.zeros_like(q)
    foot = torch.zeros(n, 2, 3)
    foot[:, 0, 0] = torch.tensor(positions)
    foot[..., 2] = 0.02
    foot.requires_grad_()
    ctx = {"fp": foot, "rot": rot[:, None].expand(n, 3, 3, 3), "fv": torch.ones_like(foot)}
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


def test_touchdown_penalizes_fast_descent_only_at_contact_onset():
    c = torch.tensor([1.0, 1.0, 1.0, 0.0], requires_grad=True)
    prev = torch.tensor([0.0, 1.0, 0.0, 1.0])
    vz = torch.tensor([-1.0, -1.0, -0.3, -1.0], requires_grad=True)
    cost = touchdown_velocity(c, prev, vz, 0.4)
    torch.testing.assert_close(cost, torch.tensor([0.36, 0.0, 0.0, 0.0]))
    cost.sum().backward()
    assert c.grad is None and vz.grad[0] < 0 and not vz.grad[1:].any()


@pytest.mark.parametrize("disable", [False, True])
def test_local_gates_and_gradients(disable):
    mdp = make_mdp(disable)
    state, ctx, c, command = trajectory(mdp, [0.0, 1.25, 1.575, 1.95, 2.0])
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
    assert metrics["reward/foot_collision"][1] < 0
    assert metrics["reward/obstacle_clearance"][2] < 0
    assert metrics["reward/touchdown_velocity"][3] < 0
    assert metrics["reward/touchdown_velocity"][4] == 0
    reward.sum().backward()
    assert ctx["fp"].grad[2, 0, 2] > 0
    assert torch.isfinite(ctx["fp"].grad).all()


def test_grouped_base_matches_milestone_coefficients():
    flat = load_config(ROOT / "config_amp.json")
    mixed = load_config(ROOT / "config_amp_plank.json")
    for key, value in flat.reward.items():
        assert mixed.reward[key] == value
    assert mixed.amp_prior == flat.amp_prior
    assert mixed.reward["base_scale"] == 1 - flat.amp_prior["lerp"]
    assert mixed.log_dir != flat.log_dir
