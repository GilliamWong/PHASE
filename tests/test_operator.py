"""Checks the recurrent operator clones and the corrector loader."""

import numpy as np
import torch

from rlpd.agent import AgentConfig, RLPDAgent
from rlpd.operator import OperatorConfig, RNNOperator, load_corrector

SMALL = OperatorConfig(hidden_dim=16, num_layers=1, num_modes=3, horizon=4)


def test_checkpoints_of_either_kind_load_and_act_alike(tmp_path):
    # Catches the loader treating an RNN operator as an RLPDAgent (or the
    # reverse), or a save/load round trip changing the policy.
    torch.manual_seed(0)
    operator = RNNOperator(5, 2, SMALL)
    torch.save(operator.checkpoint(), tmp_path / "rnn.pt")
    agent = RLPDAgent(5, 2, AgentConfig(hidden_dims=(8,), num_qs=2), torch.device("cpu"))
    torch.save(agent.checkpoint(), tmp_path / "mlp.pt")

    loaded = load_corrector(str(tmp_path / "rnn.pt"), torch.device("cpu"))
    observations = np.random.default_rng(0).normal(size=(6, 5)).astype(np.float32)
    operator.reset()
    expected = [operator.act(o, deterministic=True) for o in observations]
    loaded.reset()
    np.testing.assert_allclose([loaded.act(o, deterministic=True) for o in observations], expected)
    assert isinstance(load_corrector(str(tmp_path / "mlp.pt"), torch.device("cpu")), RLPDAgent)


def test_memory_restarts_every_horizon_steps_and_at_reset():
    # Catches the LSTM state carrying past its training window (which the
    # clone never saw) or surviving a reset into the next takeover.
    torch.manual_seed(0)
    operator = RNNOperator(3, 2, SMALL)
    observations = np.random.default_rng(1).normal(size=(9, 3)).astype(np.float32)
    operator.reset()
    first = [operator.act(o, deterministic=True) for o in observations]
    # Step 4 starts a new window: acting from there alone must match.
    operator.reset()
    window = [operator.act(o, deterministic=True) for o in observations[4:8]]
    np.testing.assert_allclose(window, first[4:8], rtol=1e-6)
    assert all(np.abs(a).max() <= 1 for a in first)


def test_mixture_head_can_fit_two_modes():
    # Catches a head that averages modes: two equally common actions for the
    # same observation should both stay likely after fitting.
    torch.manual_seed(0)
    operator = RNNOperator(2, 1, OperatorConfig(hidden_dim=32, num_layers=1, num_modes=2, horizon=1))
    optimizer = torch.optim.Adam(operator.parameters(), lr=1e-2)
    observations = torch.zeros(256, 1, 2)
    actions = torch.where(torch.rand(256, 1, 1) < 0.5, -0.8, 0.8)
    for _ in range(500):
        dist, _ = operator.distribution(observations)
        loss = -dist.log_prob(actions).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    dist, _ = operator.distribution(torch.zeros(1, 1, 2))
    density = dist.log_prob(torch.tensor([[[-0.8]], [[0.0]], [[0.8]]]).view(3, 1, 1)).exp().flatten()
    assert density[0] > 5 * density[1] and density[2] > 5 * density[1]
