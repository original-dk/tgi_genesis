"""Turn reward, history alignment and fixed-command diagnostics."""

import torch

from tgi_genesis.buffer import ReplayBuffer
from tgi_genesis.eval_turn import COMMANDS, air_times_ms
from tgi_genesis.mdp import RewardConfig, turn_frame, turn_progress_reward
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
    frames = turn_frame(rot, wz, cmds.expand(30, -1, -1))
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
        test = turn_frame(poses, rates, cmds[:1].expand(30, 1, -1))
        assert turn_progress_reward(test, cfg)[0].abs().max() < 1e-6


def test_turn_windows_restart_after_switch_or_padding():
    cfg = RewardConfig(turn_progress_window=3)
    t = torch.arange(8).float()
    target = torch.tensor([0, 1, 1, 1, -1, -1, -1, -0.5])
    frames = torch.stack([t.cos(), t.sin(), target, target], -1)[:, None, :]
    score, valid = turn_progress_reward(frames, cfg)
    assert valid.flatten().tolist() == [False, True, False, False, True, False]
    assert torch.equal(score > 0, valid)
    # A sampled rollout prefixes two real outcomes, followed by its own imagined outcomes.
    prefix = frames[2:4]
    tail = frames[4:7]
    changed = torch.cat((prefix, tail))
    torch.testing.assert_close(turn_progress_reward(changed, cfg)[0], score[2:5])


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
    assert torch.equal(hist["turn_frame"][:, :, 0].T, expected[indices].float())


def test_air_intervals_include_partial_swings():
    force = torch.tensor([[0, 10], [0, 10], [10, 0], [10, 10], [0, 10]])
    assert air_times_ms(force, 0.02).tolist() == [40, 20, 20]
    assert air_times_ms(force + 10, 0.02).numel() == 0
