"""Tests for 2.5D terrain generator, differentiable HeightMap, TerrainFeatures, and SGS curriculum."""

from __future__ import annotations

import torch

from tgi_genesis.buffer import ReplayBuffer
from tgi_genesis.heightmap import TerrainFeatures
from tgi_genesis.sgs import SuccessGuidedSampler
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


def test_hurdle_replay_balances_width_within_groups_only():
    buffer = ReplayBuffer(2, 8, "cpu", hurdle_replay="balanced", seed=5)
    fields = {name: tensor[0].clone() for name, tensor in buffer.data.items()}
    fields["hurdle_bucket"] = torch.tensor([1, 1, 1, 1, 2, 0, 3, 3], dtype=torch.uint8)
    buffer.add(fields)
    ages = torch.zeros(14, dtype=torch.long)
    envs = torch.tensor([0] * 8 + [4] * 2 + [5] + [6] * 3)
    buffer._balance_hurdle_starts(ages, envs)
    labels = buffer.data["hurdle_bucket"][buffer._row(ages), envs]
    assert torch.bincount(labels.long(), minlength=5).tolist() == [1, 5, 5, 3, 0]
    counts = buffer.take_hurdle_metrics()
    assert counts["hurdle_thin_frames"] == 6 and counts["hurdle_thick_frames"] == 1
    assert counts["hurdle_rebalanced_starts"] == 3


def test_thin_plank_density_keeps_55cm_spacing_and_clear_spawn_pad():
    tg = generate_terrain_grid(
        size=(8.0, 8.0),
        border_width=2.0,
        num_rows=4,
        num_cols=6,
        hm_res=0.04,
        thin_plank_only=True,
        hurdle_max_h=0.16,
        seed=0,
    )
    assert list(tg.col_type) == [0, 0, 0, 0, 0, 1]
    # Inspect radial slice from tile center on a thin_hurdles tile: 6 rings, clear +-0.65m spawn pad, >=43cm spacing
    cx, cy, _ = tg.terrain_origins[2, 0]
    icx = round((cx - tg.origin_xy[0]) / tg.res)
    icy = round((cy - tg.origin_xy[1]) / tg.res)
    # Spawn box +-0.65m must be completely flat (0.0)
    pad_n = int(0.65 / tg.res)
    assert tg.heights[icx - pad_n : icx + pad_n + 1, icy - pad_n : icy + pad_n + 1].max() == 0.0
    # Count raised rings along +x from center and check spacing
    ray = tg.heights[icx : icx + 100, icy] > 0.01
    centers = [i * tg.res for i in range(len(ray)) if ray[i] and (i == 0 or not ray[i - 1])]
    assert len(centers) == 6
    assert all(0.42 <= (centers[i + 1] - centers[i]) <= 0.68 for i in range(len(centers) - 1))


def test_hurdle_oversample_labels_buffer_and_schedule():
    from types import SimpleNamespace

    import mujoco

    from tgi_genesis.g1 import ACTION_SCALE, G1_JOINT_NAMES, G1_MJCF_PATH, NUM_JOINTS, default_joint_pos_list
    from tgi_genesis.heightmap import HeightMap, TerrainFeatures
    from tgi_genesis.kinematics import G1Kinematics
    from tgi_genesis.mdp import MDP, RewardConfig
    from tgi_genesis.trainer import Trainer

    # 1) MDP oversample labels: 0 = flat/standing, 1 = mid approach, 2 = near low root-risk / riser margin
    h = torch.zeros(101, 21)
    kind = torch.zeros(101, 21, dtype=torch.uint8)
    h[60, :] = 0.10  # x = 0.40 m (origin -2.0, res 0.04)
    kind[60, :] = 1
    hm = HeightMap(h, (-2.0, -0.4), 0.04)
    hm.build_support_field()
    hm.build_edge_field()
    kin = G1Kinematics(mujoco.MjModel.from_xml_path(G1_MJCF_PATH), list(G1_JOINT_NAMES), "cpu")
    lo, hi = kin.soft_joint_limits(0.9)
    q = torch.tensor(default_joint_pos_list(G1_JOINT_NAMES))
    mdp = MDP(
        kin, TerrainFeatures(hm, "cpu"), q, G1_JOINT_NAMES, lo, hi,
        torch.full((NUM_JOINTS,), ACTION_SCALE), RewardConfig(w_stance_riser=-1.5),
    )

    def label_at(fp_x: float, fp_z: float, vx_cmd: float) -> int:
        st = (
            torch.tensor([[fp_x, 0.0, 0.78]]),
            torch.eye(3)[None],
            torch.tensor([[vx_cmd, 0.0, 0.0]]),
            torch.zeros(1, 3),
            q[None],
            torch.zeros(1, NUM_JOINTS),
        )
        ctx = mdp.context(st, include_geo=False)
        ctx["fp"] = torch.tensor([[[fp_x, 0.1, fp_z], [fp_x, -0.1, fp_z]]])
        ctx["sole_min_z"] = torch.tensor([[fp_z, fp_z]])
        ctx["riser_gap"] = mdp.riser(ctx["fp"][..., :2], mdp.terrain._yaw2(ctx["rot"][:, 1:3]))
        return int(mdp.hurdle_oversample_label(st, ctx, torch.tensor([[vx_cmd, 0.0, 0.0]]), kind).item())

    assert label_at(-1.0, 0.0, 0.6) == 0        # far away on flat ground
    assert label_at(0.20, 0.01, 0.0) == 0       # standing command -> 0
    assert label_at(-0.05, 0.02, 0.6) == 1      # toe at 0.05 -> plank at d=0.35m -> approach (1)
    assert label_at(0.20, 0.02, 0.6) == 2       # toe at 0.30 -> plank at d=0.10m, low -> root-risk (2)
    assert label_at(0.20, 0.18, 0.6) == 1       # toe at 0.30, lifted high (18cm) & outside 8cm riser -> approach (1)

    # 2) ReplayBuffer oversampling ratio & root_only focus + fallback
    buf = ReplayBuffer(2, 10, "cpu", hurdle_replay="oversample", seed=7)
    fields = {name: tensor[0].clone() for name, tensor in buf.data.items()}
    fields["hurdle_bucket"] = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 2, 2], dtype=torch.uint8)
    buf.add(fields)
    ages = torch.zeros(100, dtype=torch.long)
    envs = torch.zeros(100, dtype=torch.long)  # all ordinary (0) initially
    buf._oversample_hurdle_starts(ages, envs, ratio=0.35, root_only=False)
    labels_all = buf.data["hurdle_bucket"][buf._row(ages), envs]
    assert int((labels_all > 0).sum()) == 35
    ages2 = torch.zeros(100, dtype=torch.long)
    envs2 = torch.zeros(100, dtype=torch.long)
    buf._oversample_hurdle_starts(ages2, envs2, ratio=0.10, root_only=True)
    labels_root = buf.data["hurdle_bucket"][buf._row(ages2), envs2]
    assert int((labels_root == 2).sum()) == 10
    metrics = buf.take_hurdle_metrics()
    assert metrics["hurdle_approach_frames"] == 2 and metrics["hurdle_root_frames"] == 2
    assert metrics["hurdle_oversampled_starts"] == 45

    # 3) Dynamic schedule: 0 -> 0.35 (approach+root) -> 0.10 (root-only)
    dummy = SimpleNamespace(
        buffer=buf,
        config=SimpleNamespace(terrain={
            "hurdle_os_warmup": 2000,
            "hurdle_os_decay_start": 15000,
            "hurdle_os_decay_end": 35000,
            "hurdle_os_start": 0.35,
            "hurdle_os_end": 0.10,
        }),
    )
    assert Trainer.hurdle_oversample_schedule(dummy, 0) == (0.0, False)
    assert Trainer.hurdle_oversample_schedule(dummy, 1999) == (0.0, False)
    assert Trainer.hurdle_oversample_schedule(dummy, 2000) == (0.35, False)
    assert Trainer.hurdle_oversample_schedule(dummy, 14999) == (0.35, False)
    r_mid, root_mid = Trainer.hurdle_oversample_schedule(dummy, 25000)
    assert abs(r_mid - 0.225) < 1e-6 and root_mid is True
    assert Trainer.hurdle_oversample_schedule(dummy, 35000) == (0.10, True)
    assert Trainer.hurdle_oversample_schedule(dummy, 60000) == (0.10, True)
