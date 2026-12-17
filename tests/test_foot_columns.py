"""Foot geometry and lightweight model checks independent of a trained policy or external datasets."""

import math
from pathlib import Path

import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.foot_columns import FootColumnField
from tgi_genesis.g1 import NUM_JOINTS
from tgi_genesis.heightmap import HeightMap, TerrainFeatures
from tgi_genesis.world_model import WorldModel


def test_flat_checkpoint_preserves_architecture_and_accepts_planks(tmp_path):
    path = Path(__file__).resolve().parents[1] / "config_amp.json"
    old = vars(load_config(path))
    assert "use_foot_column_contact" not in old["world_model"]
    old["world_model"]["hidden"] = [64, 64]
    old["policy"]["horizon"] = 16  # The experiment must override a conflicting saved horizon.
    saved = tmp_path / "legacy.pt"
    torch.save({"config": old}, saved)
    resumed = load_config(path.with_name("config_amp_plank.json"), resume=str(saved))
    assert resumed.terrain["thin_plank_only"] and resumed.policy["horizon"] == 48
    assert resumed.terrain["adapt_iters"] == 300 and resumed.world_model["window"] == 8
    assert Path(resumed.log_dir).name == "v0.5.4.17-amp-plank-polish"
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
    _, dim = make_field()
    flat = TerrainFeatures(HeightMap(torch.zeros(51, 51), (-1, -1), 0.04), "cpu")
    model = WorldModel(dim, [16])
    model.load_state_dict(WorldModel(flat.wm_dim, [16]).state_dict())
    assert model.network[-1].out_features == 12 + 2 * NUM_JOINTS + 2
