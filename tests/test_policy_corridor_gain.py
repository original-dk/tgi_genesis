import torch

from tgi_genesis.g1 import CORRIDOR_SCAN_DIM, EXTRA_OBS_DIM, FOOTHOLD_SCAN_DIM
from tgi_genesis.policy import Policy


def test_gain_boosts_only_short_positive_corridor_runs():
    policy = Policy(obs_dim=1, hidden_dims=(), extra_dim=EXTRA_OBS_DIM)
    with torch.no_grad():
        policy.extra_norm.var.fill_(1.0 - policy.extra_norm.epsilon**2)
        policy.network[0].weight.fill_(1.0)
        policy.network[0].bias.zero_()

    proprio = torch.zeros(4, 1, 1)
    extra = torch.zeros(4, EXTRA_OBS_DIM)
    corridor = extra[:, FOOTHOLD_SCAN_DIM:]
    corridor[0, 0] = 0.1
    corridor[1, 0:2] = 0.1
    corridor[2, 0:4] = 0.1
    corridor[3, 0] = -0.10
    corridor[3, 7] = 0.10  # At the far boundary the reference also has only one bin.
    corridor[3, 8] = 0.02  # Within the normal corridor observation noise range.
    original = extra.clone()

    off = policy(proprio, extra)
    policy.balance_corridor_gain = True
    on = policy(proprio, extra)
    torch.testing.assert_close(on[0], off[0] * 2)
    torch.testing.assert_close(on[1], off[2])
    torch.testing.assert_close(on[2:], off[2:], rtol=0, atol=0)
    torch.testing.assert_close(extra, original, rtol=0, atol=0)
    assert policy._corridor_gain_delta(corridor).shape[-1] == CORRIDOR_SCAN_DIM
