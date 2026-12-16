"""Policy mirror loss, AMP mode accounting and legacy resume settings."""

from pathlib import Path

import pytest
import torch

from tgi_genesis.config import load_config
from tgi_genesis.g1 import EXTRA_OBS_DIM, PROPRIO_DIM, mirror_joints, mirror_proprio, mirror_scan
from tgi_genesis.policy import Policy
from tgi_genesis.updates import policy_symmetry_loss

CONFIG = Path(__file__).resolve().parents[1] / "config_amp.json"


def test_symmetry_matches_two_forwards_and_detaches_rollout():
    torch.manual_seed(7)
    policy = Policy(hidden_dims=(32,), extra_dim=EXTRA_OBS_DIM)
    obs = torch.randn(10, PROPRIO_DIM, requires_grad=True)
    extra = torch.randn(10, EXTRA_OBS_DIM, requires_grad=True)
    with torch.no_grad():
        obs[:, 9:12] = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 0, -1],
                [0.8, 0, 0],
                [-0.8, 0, 0],
                [1.8, 0, 0],
                [-1.8, 0, 0],
                [0, 0.5, 0],
                [1.25, 0, 0],
                [0.5, 0.5, 0],
            ]
        )
    original = policy(obs[:, None], extra)
    mirrored = policy(mirror_proprio(obs)[:, None], mirror_scan(extra))
    errors = (mirrored - mirror_joints(original)).square().mean(-1)
    expected_grads = torch.autograd.grad(errors.mean(), tuple(policy.parameters()))
    loss, stats = policy_symmetry_loss(policy, obs, extra, 1.0, 1.5)
    torch.testing.assert_close(loss, errors.mean())
    loss.backward()
    assert obs.grad is None and extra.grad is None and not stats.requires_grad
    for param, grad in zip(policy.parameters(), expected_grads, strict=True):
        torch.testing.assert_close(param.grad, grad)

    # Transition at 1.25 is half jog. Diagonal walking contributes half to walk, half to side.
    expected_sums = torch.stack(
        (
            errors.sum(),
            errors[1:3].sum(),
            errors[3:5].sum() + 0.5 * errors[8:].sum(),
            errors[5:7].sum() + 0.5 * errors[8],
            errors[0],
        )
    )
    torch.testing.assert_close(stats[0], expected_sums)
    torch.testing.assert_close(stats[1], torch.tensor([10.0, 2.0, 3.0, 2.5, 1.0]))


def test_symmetry_resume_overrides_only_coefficient(tmp_path):
    saved = vars(load_config(CONFIG))
    saved["policy"].pop("sym_coef")
    saved["policy"]["hidden"] = [64, 32]
    path = tmp_path / "legacy.pt"
    torch.save({"config": saved}, path)
    cfg = load_config(CONFIG, resume=str(path))
    assert cfg.policy == {**saved["policy"], "sym_coef": 2.0}
    assert load_config(CONFIG, resume=str(path), sym_coef=0).policy["sym_coef"] == 0
    for invalid in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sym_coef"):
            load_config(CONFIG, sym_coef=invalid)
