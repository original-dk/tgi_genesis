"""Tests for 2.5D terrain generator, differentiable HeightMap, TerrainFeatures, and SGS curriculum."""

from __future__ import annotations

import torch

from tgi_genesis.buffer import ReplayBuffer
from tgi_genesis.heightmap import TerrainFeatures
from tgi_genesis.sgs import SuccessGuidedSampler, TerrainSGS
from tgi_genesis.terrain_gen import generate_terrain_grid


def test_terrain_grid_and_differentiable_heightmap():
    grid = generate_terrain_grid(
        size=(4.0, 4.0),
        border_width=1.0,
        num_rows=3,
        num_cols=11,
        hm_res=0.05,
        stones_share=0.4,
        pit_step=0.05,
        seed=7,
    )
    assert grid.heights.ndim == 2
    assert grid.lava_mask.shape == grid.heights.shape
    assert grid.terrain_origins.shape == (3, len(grid.col_type), 3)
    assert grid.lava_mask.max() > 0.5  # stepping stones create lava pit cells

    hm = grid.to_heightmap("cpu", field_window=0.4, field_hole=0.25)
    assert hm.support is not None and hm.edge is not None

    xy = torch.tensor([[0.13, -0.27], [1.22, 0.84]], requires_grad=True)
    h = hm.query(xy)
    s = hm.query_support(xy)
    e = hm.query_edge(xy)
    (h.sum() + s.sum() + e.sum()).backward()
    assert xy.grad is not None and torch.isfinite(xy.grad).all()

    tf = TerrainFeatures(hm, "cpu")
    p = torch.tensor([[0.0, 0.0, 0.78]])
    r = torch.eye(3).unsqueeze(0)
    fp = torch.tensor([[[0.0, 0.1, 0.02], [0.0, -0.1, 0.02]]])
    fr = torch.eye(3).view(1, 1, 3, 3).expand(1, 2, 3, 3)
    feats, clear, rough, unsup = tf.wm_features(p, r, fp, fr)
    assert feats.shape == (1, tf.wm_dim)
    assert clear.shape == (1, 2)
    assert rough.shape == (1, 2)
    assert unsup.shape == (1, 2, 2)
    assert tf.critic_scan(p, r).shape == (1, tf.critic_dim)


def test_sgs_sampler_preserves_group_prior_and_neighbor_bound():
    num_levels, num_groups = 3, 2
    num_configs = num_levels * num_groups
    group = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    prior = torch.tensor([0.7, 0.3], dtype=torch.float32)
    prev = torch.tensor([-1, -1, 0, 1, 2, 3], dtype=torch.long)

    sgs = SuccessGuidedSampler(
        num_configs,
        "cpu",
        window=8,
        target=0.8,
        group=group,
        group_prior=prior,
        prev=prev,
        neighbor=0.25,
    )
    # Record high success on level 0 configs
    sgs.record(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), torch.ones(8))
    eff = sgs.effective_success()
    assert eff[0] > 0.99
    assert eff[2] >= 0.25 * eff[0] - 1e-6  # level 1 bounded below by 0.25 * level 0
    assert eff[4] >= 0.25 * eff[2] - 1e-6  # level 2 bounded below by 0.25 * level 1

    probs = sgs.probs()
    torch.testing.assert_close(probs.sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(probs[group == 0].sum(), prior[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(probs[group == 1].sum(), prior[1], atol=1e-5, rtol=1e-5)

    draws = sgs.sample(128)
    assert draws.shape == (128,) and (draws >= 0).all() and (draws < num_configs).all()


def test_hurdle_labels_preserve_terrain_geometry():
    kwargs = {"num_rows": 2, "num_cols": 4, "border_width": 0.4, "hurdle_only": True, "seed": 3}
    original = generate_terrain_grid(**kwargs)
    tracked = generate_terrain_grid(**kwargs, track_hurdles=True)
    torch.testing.assert_close(torch.from_numpy(tracked.heights), torch.from_numpy(original.heights))
    kinds = torch.from_numpy(tracked.hurdle_kind)
    assert kinds.unique().tolist() == [0, 1, 2]
    assert (torch.from_numpy(tracked.heights)[kinds > 0] > 0).all()


def test_mixed_replay_keeps_pre_reset_gate_state_and_clean_history():
    buffer = ReplayBuffer(4, 2, "cpu", terrain=True)
    for step in range(6):
        fields = {name: torch.zeros_like(tensor[0]) for name, tensor in buffer.data.items()}
        fields["plank"][1] = True
        fields["amp_ok"][0] = 1
        fields["recovery"][1, 0] = step / 10
        fields["ep_step"][:] = step
        fields["c0"][1, 0] = 1
        buffer.add(fields)
    start, hist = buffer.sample_starts(64, history_length=3)
    assert (start["plank"] == start["c0"][:, 0].bool()).all()
    assert (start["plank"] == (start["recovery"][:, 0] > 0)).all()
    assert (hist["amp_ok"] == ~start["plank"][:, None]).all()


def test_sgs_plank_curriculum_and_command_alignment():
    grid = generate_terrain_grid(size=(4, 4), num_rows=10, num_cols=6, thin_plank_only=True)
    cfg = {"sgs_spawns": 4, "sgs_dirs": 4, "sgs_window": 16, "sgs_target": 0.8, "sgs_neighbor": 0.25}
    sgs = TerrainSGS(grid, cfg, 128, "cpu")
    probs = sgs.probs().view(10, 6, 16)
    torch.testing.assert_close(probs.sum((1, 2)), torch.full((10,), 0.1))
    torch.testing.assert_close(probs[:, :4].sum(), torch.tensor(2 / 3))
    row, col, xy = sgs.draw(torch.arange(128))
    patch = ((xy + 0.5) * 2).long()
    cells = (row * 6 + col) * 16
    assert torch.equal(sgs.cfg_id, cells + (patch[:, 0] * 2 + patch[:, 1]) * 4 + sgs.cfg_id % 4)
    commands = torch.zeros(128, 8)
    commands[:, :2] = torch.tensor([-1.0, 0.5])
    commands[0, 5] = commands[1, 6] = 1.0
    plank = torch.arange(128) < 64
    commands[64, 4] = 1.0
    sgs.align_commands(commands, sgs.cfg_id, plank)
    assert not commands[:2, 4].any() and commands[2:65, 4].all()
    assert not commands[65:, 4].any()
    travel = commands[:, 3] + torch.atan2(commands[:, 1], commands[:, 0])
    bins = ((travel + torch.pi) / (torch.pi / 2)).floor().long() % 4
    assert torch.equal(bins, sgs.cfg_id % 4)

    ids = torch.arange(4)
    sgs.cfg_id[:4] = ids
    sgs.cmd_dist[:4] = torch.tensor([1.0, 1.0, 0.0, 0.0])
    sgs.finish(ids, torch.tensor([[2.1, 0], [1.4, 0], [0, 0], [0, 0]]),
               torch.tensor([1.0, 1.0, 0, 0]), torch.tensor([10, 10, 99, 80]), 100, 0.02)
    torch.testing.assert_close(sgs.success_rate()[:4], torch.tensor([1.0, 0, 1, 0]))
    # Clean tile exit counts as walking success even when front-half spawn shortens distance below max_dist.
    sgs.cfg_id[4:6] = torch.tensor([4, 5])
    sgs.cmd_dist[4:6] = torch.tensor([1.0, 0.0])
    sgs.finish(torch.tensor([4, 5]), torch.tensor([[1.4, 0], [1.4, 0]]),
               torch.tensor([1.0, 0.0]), torch.tensor([10, 10]), 100, 0.02,
               exited=torch.tensor([True, True]))
    torch.testing.assert_close(sgs.success_rate()[4:6], torch.tensor([1.0, 0.0]))
    # The target is 80% success. A perfect score can receive as little weight as zero.
    sgs.record(torch.zeros(4, dtype=torch.long), torch.tensor([1, 1, 1, 0]))
    assert sgs.probs()[0] > sgs.probs()[1]
    torch.testing.assert_close(sgs.probs().view(10, 6, 16)[:, :4].sum(), torch.tensor(2 / 3))


def test_sgs_duplicate_outcomes_keep_last_window():
    sgs = SuccessGuidedSampler(2, "cpu", window=3)
    sgs.record(torch.tensor([0, 0, 0, 1, 0, 0, 0]), torch.tensor([1, 1, 1, 1, 0, 0, 1]))
    torch.testing.assert_close(sgs.success_rate(), torch.tensor([1 / 3, 1.0]))


def test_thin_plank_flat_share_splits_columns_and_sgs_prior():
    grid = generate_terrain_grid(size=(4, 4), num_rows=4, num_cols=6, thin_plank_only=True, flat_share=0.5)
    assert grid.col_type.tolist() == [0, 0, 0, 1, 1, 1]
    torch.testing.assert_close(torch.from_numpy(grid.proportions), torch.tensor([0.5, 0.5]))
    cfg = {"sgs_spawns": 4, "sgs_dirs": 4, "sgs_window": 16, "sgs_target": 0.8, "sgs_neighbor": 0.25}
    sgs = TerrainSGS(grid, cfg, 64, "cpu")
    probs = sgs.probs().view(4, 6, 16)
    torch.testing.assert_close(probs[:, :3].sum(), torch.tensor(0.5))
    torch.testing.assert_close(probs[:, 3:].sum(), torch.tensor(0.5))


def test_thin_plank_random_hurdle_spacing():
    import numpy as np

    grid = generate_terrain_grid(
        size=(8, 8), border_width=4.0, num_rows=6, num_cols=2, thin_plank_only=True, flat_share=0.5,
        hurdle_spacing=(0.55, 2.0), seed=42, track_hurdles=True,
    )
    res = grid.res
    tile_nx = round(8.0 / res)
    border_n = round(4.0 / res)
    ring_counts = []
    for row in range(6):
        x0 = border_n + row * tile_nx
        y0 = border_n
        mid_y = y0 + tile_nx // 2
        profile = grid.hurdle_kind[x0 + tile_nx // 2 : x0 + tile_nx, mid_y] > 0
        starts = np.flatnonzero(profile & ~np.r_[False, profile[:-1]])
        ring_counts.append(len(starts))
        assert 1 <= len(starts) <= 5
    assert min(ring_counts) < max(ring_counts)
