"""Geometry and impulse checks independent of a trained policy or external datasets."""

import math
from pathlib import Path

import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.foot_columns import FootColumnField
from tgi_genesis.g1 import NUM_JOINTS, XI_NORM_DIM
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.world_model import ImpulseWorldModel


def test_legacy_config_keeps_explicit_column_opt_in(tmp_path):
    path = Path(__file__).resolve().parents[1] / "config_amp.json"
    old = vars(load_config(path))
    old["world_model"].pop("use_foot_column_contact")
    old["world_model"]["hidden"] = [64, 64]
    saved = tmp_path / "legacy.pt"
    torch.save({"config": old}, saved)
    resumed = load_config(path, resume=str(saved))
    assert resumed.world_model["use_foot_column_contact"] is True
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


def test_column_wm_two_loads_and_checkpoint_expansion():
    field, dim = make_field()
    mask = torch.ones(2, NUM_JOINTS)
    legacy = ImpulseWorldModel(dim, [16], mask)
    model = ImpulseWorldModel(dim, [16], mask, column_dim=field.feature_dim)
    with torch.no_grad():
        legacy.network[-1].weight.normal_()
    assert model.load_checkpoint(legacy.state_dict())
    torch.testing.assert_close(model.network[0].weight[:, : legacy.input_dim], legacy.network[0].weight)
    assert not model.network[0].weight[:, legacy.input_dim :].any()
    torch.testing.assert_close(model.network[-1].weight[: model.base_out], legacy.network[-1].weight)
    assert not model.load_checkpoint(model.state_dict())

    # Fix outputs to isolate the two branches. Downward friction on the wall is allowed.
    with torch.no_grad():
        model.network[-1].weight.zero_()
        b = model.network[-1].bias
        b.zero_()
        b[model.base_out :] = torch.tensor([4.0, 2.0, 0.0, -1.0] * 2)
    pos = torch.tensor([[[-0.13, 0, 0.002], [-0.7, 0, 0.002]]], requires_grad=True)
    geo = field.geometry(pos, torch.eye(3).expand(1, 2, 3, 3))
    geo["ax"] = geo["org"] = torch.zeros(1, NUM_JOINTS, 3)
    q = torch.zeros(1, NUM_JOINTS)
    v = torch.zeros(1, 3)
    state = (v, torch.eye(3)[None], v, v, q, q)
    _, logits, forces, prob = model.step_full(
        state, torch.zeros(1, dim), q, q, torch.zeros(1, XI_NORM_DIM), geo
    )
    assert forces[0, 0, 0] < -100 and forces[0, 0, 2] < 0
    assert forces[0, 1, 0] == 0 and forces[0, 1, 2] > 0
    assert 0 < prob[0, 1] < prob[0, 0] < 1
    torch.testing.assert_close(logits.sigmoid(), prob)
    forces.sum().backward()
    assert torch.isfinite(pos.grad).all() and pos.grad[0, 0, 0] < 0
    assert b.grad[model.base_out :][:4].abs().sum() > 0
