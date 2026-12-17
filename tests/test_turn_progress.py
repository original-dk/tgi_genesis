"""Turn reward, history alignment and fixed-command diagnostics."""

import pytest
import torch

from tgi_genesis.buffer import ReplayBuffer
from tgi_genesis.eval_turn import COMMANDS, air_times_ms
from tgi_genesis.mdp import (
    TURN_FRAME_DIM,
    RewardConfig,
    heading_velocity_xy,
    turn_frame,
    turn_progress_reward,
    turn_progress_terms,
)
from tgi_genesis.rotations import so3_exp


def _rotations(angle):
    z = torch.zeros_like(angle)
    return so3_exp(torch.stack([z, z, angle], -1))


def test_turn_progress_is_local_differentiable_and_wrap_safe():
    cfg = RewardConfig(w_turn_progress=0.15)
    cmds = torch.tensor(COMMANDS, dtype=torch.float32)
    target = cmds[:, 2]
    amp = torch.full_like(target, 0.1, requires_grad=True)
    t = torch.linspace(-1, 1, 30)[:, None]
    common = t * 3.2
    relative = amp * t
    rot = _rotations(torch.stack((relative * 0, common + relative, common - relative), -1))
    wz = (target * 0.7).expand(30, -1).clone().requires_grad_()
    frames = turn_frame(rot, wz, cmds.expand(30, -1, -1), torch.zeros(30, len(cmds), 2))
    scores, valid = turn_progress_reward(frames, cfg)
    assert scores.shape == (1, len(cmds))
    turning = (cmds[:, :2].norm(dim=-1) == 0) & (target != 0)
    assert torch.equal(valid[0], turning)
    assert (scores[0, turning] > 0).all() and (scores[0, ~turning] == 0).all()
    torch.testing.assert_close(scores[0, :10:2], scores[0, 1:10:2])
    scores.sum().backward()
    assert torch.isfinite(amp.grad).all() and torch.isfinite(wz.grad).all()
    assert (amp.grad[turning] > 0).all() and (wz.grad[:, turning].abs() > 0).all()
    assert (amp.grad[~turning] == 0).all() and (wz.grad[:, ~turning] == 0).all()

    # Fixed foot separation under a common rotation, standing and wrong-way yaw earn nothing.
    fixed = _rotations(torch.stack((common, common + 0.5, common), -1))
    for poses, rates in [(fixed, wz[:, :1]), (rot[:, :1], 0 * wz[:, :1]), (rot[:, :1], -wz[:, :1])]:
        test = turn_frame(poses, rates, cmds[:1].expand(30, 1, -1), torch.zeros(30, 1, 2))
        assert turn_progress_reward(test, cfg)[0].abs().max() < 1e-6


def test_turn_windows_restart_after_switch_or_padding():
    cfg = RewardConfig(turn_progress_window=3, turn_drift_weight=0.25)
    t = torch.arange(8).float()
    target = torch.tensor([0, 0.3, 0.3, 0.3, -0.3, -0.3, -0.3, -0.2])
    frames = torch.stack([t.cos(), t.sin(), target, target, 0.01 * t, 0 * t], -1)[:, None, :]
    score, valid = turn_progress_reward(frames, cfg)
    assert valid.flatten().tolist() == [False, True, False, False, True, False]
    assert torch.equal(score > 0, valid)
    assert torch.equal(turn_progress_terms(frames, cfg).drift_valid, valid)
    # A sampled rollout prefixes two real outcomes, followed by its own imagined outcomes.
    prefix = frames[2:4]
    tail = frames[4:7]
    changed = torch.cat((prefix, tail))
    torch.testing.assert_close(turn_progress_reward(changed, cfg)[0], score[2:5])
    # A fresh command invalidates the historical prefix even when its rate happens to match.
    fresh = torch.cat((torch.zeros_like(prefix), frames[4:7]))
    assert turn_progress_terms(fresh, cfg).drift_valid.flatten().tolist() == [False, False, True]


def test_turn_history_is_causal_across_wrap_and_episode_reset():
    replay = ReplayBuffer(5, 1, "cpu", turn_window=4)
    for t in range(8):
        item = {key: torch.zeros_like(tensor[0]) for key, tensor in replay.data.items()}
        item["s"][:, 0] = t
        item["ep_step"].fill_(t if t < 5 else t - 5)
        item["turn_frame"].fill_(t)
        replay.add(item)
    # The retained transitions are 3, 4, 5, 6, 7. Transition 5 starts a new episode.
    start, hist = replay.sample_starts(64, history_length=2)
    assert hist["s"].shape[:2] == (64, 2)
    expected = torch.tensor([[0, 0, 0], [0, 0, 3], [0, 0, 0], [0, 0, 5], [0, 5, 6]])
    indices = start["s"][:, 0].long() - 3
    assert hist["turn_frame"].shape == (3, 64, TURN_FRAME_DIM)
    assert torch.equal(hist["turn_frame"], expected[indices].T[..., None].expand(-1, -1, TURN_FRAME_DIM))


def test_slow_turn_gate_and_velocity_gradients():
    cfg = RewardConfig(turn_drift_weight=0.25)
    # Include nonzero yaw while walking, jogging and sidestepping.
    cmds = torch.tensor(COMMANDS + [(0, 0, 0.375), (0.8, 0, 0.3), (1.8, 0, 0.3), (0, 0.5, 0.3)])
    wz = cmds[:, 2].expand(30, -1)
    t = torch.linspace(-0.2, 0.2, 30)[:, None].expand_as(wz)
    rot = _rotations(torch.stack((0 * t, t, -t), -1))
    v = torch.tensor([-0.03, 0.04]).expand(30, len(cmds), 2).clone().requires_grad_()
    frames = turn_frame(rot, wz, cmds.expand(30, -1, -1), v)
    terms = turn_progress_terms(frames, cfg)
    control, valid = turn_progress_reward(frames, RewardConfig())
    assert torch.equal(terms.raw, control)
    assert torch.equal(terms.valid, valid)
    slow = (cmds[:, :2].norm(dim=-1) == 0) & (cmds[:, 2].abs() < 0.45) & (cmds[:, 2] != 0)
    assert torch.equal(terms.drift_valid[0], slow)
    assert torch.equal(terms.score[:, ~slow], control[:, ~slow])
    # Norm 0.05, deadzone 0.01 and scale 0.04 give 0.5 before the speed gate.
    gate = torch.where(slow, ((0.45 - cmds[:, 2].abs()) / 0.15).clamp(0, 1), 0.0)
    torch.testing.assert_close(terms.penalty[0], 0.5 * gate)
    torch.testing.assert_close(terms.score, control * (1 - 0.125 * gate))
    terms.score.sum().backward()
    assert torch.isfinite(v.grad).all() and (v.grad[:, ~slow] == 0).all()
    assert (v.grad[:, slow, 0] > 0).all() and (v.grad[:, slow, 1] < 0).all()


def test_drift_averages_vectors_in_each_frames_heading_before_norm():
    cfg = RewardConfig(turn_drift_weight=0.25)
    t = torch.arange(30, dtype=torch.float32)
    base = _rotations(t * (2 * torch.pi / 30))
    local = torch.zeros(30, 4, 3)
    local[:, 0, 0] = -0.05  # A full rotation cancels this in world coordinates.
    local[:, 1, 1] = torch.where(t % 2 == 0, 0.15, -0.15)
    local[:, 2, 0] = 0.009
    local[..., 2] = 0.3
    world = (base[:, None] @ local.unsqueeze(-1)).squeeze(-1).requires_grad_()
    xy = heading_velocity_xy(base[:, None], world)
    wz = torch.full((30, 4), 0.3)
    angle = t[:, None].expand_as(wz)
    frames = torch.stack((angle.cos(), angle.sin(), wz, wz, *xy.unbind(-1)), dim=-1)
    terms = turn_progress_terms(frames, cfg)
    torch.testing.assert_close(terms.speed[0], torch.tensor([0.05, 0.0, 0.009, 0.0]))
    torch.testing.assert_close(terms.penalty[0], torch.tensor([0.5, 0.0, 0.0, 0.0]))
    terms.score.sum().backward()
    assert torch.isfinite(world.grad).all() and (world.grad[:, 1:] == 0).all()
    assert (world.grad[:, 0, :2].norm(dim=-1) > 0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"turn_drift_weight": -0.1},
        {"turn_drift_weight": 1.1},
        {"turn_drift_scale": 0.0},
        {"turn_drift_deadzone": float("nan")},
        {"turn_drift_full_wz": 0.45},
        {"turn_drift_end_wz": float("inf")},
    ],
)
def test_reject_invalid_drift_settings(kwargs):
    with pytest.raises(ValueError, match="turn_drift"):
        RewardConfig(**kwargs)


def test_air_intervals_include_partial_swings():
    force = torch.tensor([[0, 10], [0, 10], [10, 0], [10, 10], [0, 10]])
    assert air_times_ms(force, 0.02).tolist() == [40, 20, 20]
    assert air_times_ms(force + 10, 0.02).numel() == 0
