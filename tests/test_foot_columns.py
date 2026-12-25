"""Foot geometry and lightweight model checks independent of a trained policy or external datasets."""

import json
import math
from pathlib import Path

import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.foot_columns import FootColumnField
from tgi_genesis.g1 import NUM_JOINTS
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.world_model import ImpulseWorldModel, WorldModel


def test_flat_checkpoint_preserves_architecture_and_accepts_planks(tmp_path):
    path = Path(__file__).resolve().parents[1] / "config_amp.json"
    old = vars(load_config(path))
    assert "use_foot_column_contact" not in old["world_model"]
    old["world_model"]["hidden"] = [64, 64]
    old["policy"]["horizon"] = 16  # The experiment must override a conflicting saved horizon.
    saved = tmp_path / "legacy.pt"
    torch.save({"config": old}, saved)
    # Recreate the legacy .22 column model experiment from the current plank template.
    legacy = json.loads(path.with_name("config_amp_plank.json").read_text(encoding="utf-8"))
    legacy["world_model"] = dict(load_config(path).world_model, use_foot_column_contact=True)
    legacy["policy"] = dict(load_config(path).policy, horizon=48, updates=2, pg_event=0.0)
    legacy.pop("utd")
    legacy["env_steps"] = 1
    legacy["terrain"]["adapt_iters"] = 300
    legacy["reward"]["land"].pop("impact")
    legacy["reward"]["cross"].pop("motion")
    legacy["log_dir"] = "runs/v0.5.4.22-amp-plank-gait-guard"
    template = tmp_path / "legacy.json"
    template.write_text(json.dumps(legacy), encoding="utf-8")
    resumed = load_config(template, resume=str(saved))
    assert resumed.terrain["thin_plank_only"] and resumed.policy["horizon"] == 48
    assert resumed.terrain["adapt_iters"] == 300 and resumed.world_model["window"] == 8
    assert Path(resumed.log_dir).name == "v0.5.4.22-amp-plank-gait-guard"
    assert resumed.world_model["use_foot_column_contact"] is True
    assert resumed.reward["base_scale"] == 0.4 and resumed.amp_prior["lerp"] == 0.6
    assert resumed.world_model["hidden"] == [64, 64]
    assert resumed.resume == str(saved)


def make_field(axis=0):
    h = torch.zeros(51, 51)
    h.select(axis, 25).fill_(0.1)  # 4 cm plank centered at zero
    hm = HeightMap(h, (-1, -1), 0.04)
    terrain = TerrainFeatures(hm, "cpu")
    return FootColumnField(hm, terrain.foot_grid), terrain.wm_dim


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_column_faces_and_signed_gradients(axis, sign):
    field, _ = make_field(axis)
    normal = torch.zeros(3)
    normal[axis] = sign
    center = normal * ((0.1, 0.04)[axis] + 0.03)
    center[2] = 0.002
    center.requires_grad_()
    geo = field.geometry(center, torch.eye(3))
    # Floor is closer than the plank at every sample. Both should still be represented.
    assert geo["phi"].item() == pytest.approx(0.002)
    assert geo["wall_phi"].item() == pytest.approx(0.01, abs=1e-6)
    torch.testing.assert_close(geo["wall_n"], normal)
    torch.testing.assert_close(geo["wall_x"], normal * 0.03 + torch.tensor([0.0, 0.0, 0.002]))
    assert (geo["column_n"][:-1, 2] == 1).all()
    geo["wall_phi"].backward()
    torch.testing.assert_close(center.grad, normal)

    inside = field.geometry(center.detach() - normal * 0.012, torch.eye(3))
    assert inside["wall_phi"].item() == pytest.approx(-0.002, abs=1e-6)
    assert inside["phi"].item() == pytest.approx(0.002)


def test_plane_columns_match_flat_region_and_extend_beyond_grid():
    reference, _ = make_field()
    plane = FootColumnField(HeightMap(torch.zeros(51, 51), (-1, -1), 0.04), reference.grid)
    # Keep samples off cell seams, where the discrete search can pick either cell.
    center = torch.tensor([[-0.703, 0.0, z] for z in (-0.01, 0.05, 0.16)], requires_grad=True)
    rotation = torch.eye(3).expand(3, 3, 3)
    expected = reference.geometry(center, rotation)
    ref_grad, = torch.autograd.grad(expected["column_d"].sum(), center)
    for offset in (0.0, 40.0):
        actual = plane.geometry(center + torch.tensor([offset, 0.0, 0.0]), rotation)
        for key in ("phi", "column_d", "column_n", "wall_phi", "wall_n", "top_phi", "top_present"):
            torch.testing.assert_close(actual[key], expected[key])
        grad, = torch.autograd.grad(actual["column_d"].sum(), center)
        assert not grad[:, :2].any()
        torch.testing.assert_close(grad, ref_grad)


def test_column_pitch_top_and_flat_ground():
    field, _ = make_field()
    center = torch.tensor([[-0.13, 0, 0.11], [-0.08, 0, 0.1], [-0.7, 0, 0.0]])
    level = field.geometry(center, torch.eye(3).expand(3, 3, 3))
    assert not level["wall_n"].any()
    assert level["phi"][1].item() == pytest.approx(0, abs=1e-6)
    # Above and outside the top edge the nearest normal points diagonally.
    torch.testing.assert_close(level["column_n"][0, 13], torch.tensor([-1.0, 0.0, 1.0]) / math.sqrt(2))
    pitch = torch.tensor(0.3, requires_grad=True)
    c, s = pitch.cos(), pitch.sin()
    z = torch.zeros_like(c)
    rot = torch.stack((c, z, s, z, z + 1, z, -s, z, c)).view(3, 3)
    tilted = field.geometry(center[0], rot)
    assert tilted["wall_n"][0] == -1
    assert tilted["wall_x"][2] < 0.1
    tilted["wall_phi"].backward()
    assert pitch.grad.item() == pytest.approx(0.1 * math.sin(0.3))


def test_planks_keep_flat_world_model_dimensions():
    field, dim = make_field()
    flat = TerrainFeatures(HeightMap(torch.zeros(51, 51), (-1, -1), 0.04), "cpu")
    base_wm = WorldModel(flat.wm_dim, [16])
    col_wm = WorldModel(dim, [16], column_dim=field.wm_feature_dim)
    assert col_wm.load_compatible_state_dict(base_wm.state_dict()) is True
    assert col_wm.load_compatible_state_dict(col_wm.state_dict()) is False
    assert col_wm.network[-1].out_features == 12 + 2 * NUM_JOINTS + 2

    # Zero-padded column inputs must match the 40k flat model's predictions identically on step 0.
    state = (
        torch.zeros(2, 3),
        torch.eye(3).expand(2, 3, 3),
        torch.zeros(2, 3),
        torch.zeros(2, 3),
        torch.zeros(2, NUM_JOINTS),
        torch.zeros(2, NUM_JOINTS),
    )
    tf = torch.zeros(2, dim)
    target = torch.zeros(2, NUM_JOINTS)
    xi = torch.zeros(2, 9)
    col_feat = torch.randn(2, field.wm_feature_dim)
    s_base, l_base = base_wm.step(state, tf, target, target, xi)
    s_col, l_col = col_wm.step(state, tf, target, target, xi, column_features=col_feat)
    for a, b in zip(s_base, s_col, strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(l_base, l_col)

    # Column features are in [-1, 1] and differentiable w.r.t. foot pose.
    center = torch.tensor([[[-0.13, 0.0, 0.02], [-0.5, 0.0, 0.02]]], requires_grad=True)
    rot = torch.eye(3).expand(1, 2, 3, 3)
    heading = torch.eye(3).expand(1, 3, 3)
    feats = field.wm_features(center, rot, heading)
    assert feats.shape == (1, field.wm_feature_dim)
    assert feats.abs().max() <= 1.0 + 1e-6
    feats.sum().backward()
    assert center.grad is not None and center.grad[0, 0].abs().sum() > 0


def test_impulse_checkpoint_expands_wall_wrench_and_preserves_old_rows():
    field, dim = make_field()
    mask = torch.ones(2, NUM_JOINTS)
    source = ImpulseWorldModel(dim, [16], mask)
    with torch.no_grad():
        source.network[-1].weight.normal_(std=0.01)
        source.network[-1].bias.normal_(std=0.01)
    wm = ImpulseWorldModel(dim, [16], mask, column_dim=field.feature_dim)
    assert wm.load_compatible_state_dict(source.state_dict())
    assert wm.input_dim == 333 and wm.network[-1].out_features == 2544
    assert not wm.network[0].weight[:, source.input_dim:].any()
    torch.testing.assert_close(wm.network[0].weight[:, :source.input_dim], source.network[0].weight)
    torch.testing.assert_close(wm.network[-1].weight[:-10], source.network[-1].weight)
    torch.testing.assert_close(wm.network[-1].bias[:-10], source.network[-1].bias)
    assert not wm.network[-1].weight[-10:].any()
    torch.testing.assert_close(wm.network[-1].bias[-10:-2], torch.tensor([-4.0, 0, 0, 0] * 2))
    torch.testing.assert_close(wm.network[-1].bias[-2:], torch.tensor([-2.0, -2.0]))
    assert not wm.load_compatible_state_dict(wm.state_dict())

    # Expanding a column+wall checkpoint missing plank-top logits (2542 outputs -> 2544) preserves all 2542 rows.
    v45_sd = dict(wm.state_dict())
    last_w = f"network.{len(wm.network) - 1}.weight"
    last_b = f"network.{len(wm.network) - 1}.bias"
    v45_sd[last_w] = v45_sd[last_w][:-2].clone()
    v45_sd[last_b] = v45_sd[last_b][:-2].clone()
    wm_from_v45 = ImpulseWorldModel(dim, [16], mask, column_dim=field.feature_dim)
    assert wm_from_v45.load_compatible_state_dict(v45_sd) is True
    torch.testing.assert_close(wm_from_v45.network[-1].weight[:-2], v45_sd[last_w])
    torch.testing.assert_close(wm_from_v45.network[-1].bias[:-2], v45_sd[last_b])
    assert not wm_from_v45.network[-1].weight[-2:].any()
    torch.testing.assert_close(wm_from_v45.network[-1].bias[-2:], torch.tensor([-2.0, -2.0]))

    center = torch.tensor([[[-0.13, 0., 0.002], [-0.5, 0., 0.002]]], requires_grad=True)
    geo = field.geometry(center, torch.eye(3).expand(1, 2, 3, 3))
    _, force = wm._wall_force(wm.network[-1].bias[None, -10:-2], geo)
    assert force[0, 0, 0] < 0 and not force[0, 1].any()
    force.sum().backward()
    assert center.grad[0, 0, 0] != 0 and torch.isfinite(center.grad).all()


def test_3d_plank_top_distance_and_escape_gradients():
    field, _ = make_field(axis=0)  # 4 cm plank at x in [-0.02, +0.02], h = 0.10 m
    rot = torch.eye(3)

    # 1. Foot directly on plank top (x=0, z=0.10): phi_top == 0, pure +Z escape normal, zero roll/pitch bias.
    c_on = torch.tensor([0.0, 0.0, 0.10], requires_grad=True)
    geo_on = field.geometry(c_on, rot)
    assert geo_on["top_present"].item() is True
    assert geo_on["top_phi"].item() == pytest.approx(0.0, abs=1e-6)
    geo_on["top_phi"].backward()
    torch.testing.assert_close(c_on.grad, torch.tensor([0.0, 0.0, 1.0]), atol=1e-5, rtol=1e-5)

    # 2. Foot 1 cm outside plank edge and 2 cm above top (toe at -0.03, plank edge at -0.02, z=0.12):
    #    3D distance = sqrt(0.01^2 + 0.02^2), gradient pushes both away (-X) and UP (+Z).
    c_above = torch.tensor([-0.13, 0.0, 0.12], requires_grad=True)
    geo_above = field.geometry(c_above, rot)
    assert geo_above["top_present"].item() is True
    expected_d = math.hypot(0.01, 0.02)
    assert geo_above["top_phi"].item() == pytest.approx(expected_d, abs=1e-5)
    geo_above["top_phi"].backward()
    torch.testing.assert_close(
        c_above.grad, torch.tensor([-0.01 / expected_d, 0.0, 0.02 / expected_d]), atol=1e-5, rtol=1e-5
    )

    # 3. Foot 1 cm outside plank edge and 4 cm BELOW top (z=0.06, h=0.10):
    #    3D distance = sqrt(0.01^2 + 0.04^2), gradient pushes away (-X) with nz == 0 (never downward!).
    c_below = torch.tensor([-0.13, 0.0, 0.06], requires_grad=True)
    geo_below = field.geometry(c_below, rot)
    expected_b = math.hypot(0.01, 0.04)
    assert geo_below["top_present"].item() is True
    assert geo_below["top_phi"].item() == pytest.approx(expected_b, abs=1e-5)
    geo_below["top_phi"].backward()
    assert c_below.grad[0].item() < -0.2
    assert c_below.grad[2].item() == pytest.approx(0.0, abs=1e-6)

    # 4. Foot deeply penetrating plank base at floor level (x=0, z=0.00 vs h=0.10):
    #    vertical cells directly overhead are excluded (dz < -STEP), distance stays >= 0.10 m (gate closed).
    c_deep = torch.tensor([0.0, 0.0, 0.00])
    geo_deep = field.geometry(c_deep, rot)
    assert geo_deep["top_phi"].item() >= 0.099

    # 5. Far flat region (x=-0.70, z=0.00): top_present is False, top_phi == RANGE.
    c_flat = torch.tensor([-0.70, 0.0, 0.00])
    geo_flat = field.geometry(c_flat, rot)
    assert geo_flat["top_present"].item() is False
    assert geo_flat["top_phi"].item() == pytest.approx(field.RANGE)
