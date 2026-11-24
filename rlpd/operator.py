"""Recurrent operator clones, to act as simulated human correctors.

Human teleoperation is not Markovian in the current state (operators react
to where they were heading, pause, hesitate), and different operators, or
one operator at different times, solve a step in different ways. An MLP with
a single Gaussian on the current state clones Robomimic's multi-human demos
poorly, especially on Can. This follows Robomimic's BC-RNN (Mandlekar et al.,
2021): an LSTM over windows of consecutive steps with a Gaussian-mixture head.

load_corrector loads either kind of corrector checkpoint: these, or an
RLPDAgent's.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import distributions as D
from torch import nn

from rlpd.agent import RLPDAgent

CHECKPOINT_KIND = "rnn_operator"


@dataclass
class OperatorConfig:
    hidden_dim: int = 400
    num_layers: int = 2
    num_modes: int = 5  # Gaussian-mixture components
    # Training windows are this many consecutive steps; when acting, the LSTM
    # state restarts every horizon steps (and at reset()), as in Robomimic.
    horizon: int = 10
    min_std: float = 1e-4


class RNNOperator(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, config: OperatorConfig):
        super().__init__()
        self.obs_dim, self.action_dim, self.config = obs_dim, action_dim, config
        self.lstm = nn.LSTM(obs_dim, config.hidden_dim, config.num_layers, batch_first=True)
        self.head = nn.Linear(config.hidden_dim, config.num_modes * (1 + 2 * action_dim))
        self.reset()

    def distribution(self, observations: torch.Tensor, state=None):
        """The action distribution at each step of (batch, time, obs_dim)
        observations, and the LSTM state after them."""
        features, state = self.lstm(observations, state)
        k, a = self.config.num_modes, self.action_dim
        logits, means, raw_stds = self.head(features).split([k, k * a, k * a], dim=-1)
        shape = means.shape[:-1] + (k, a)
        # Means squashed into the action range, as in Robomimic's GMM head.
        components = D.Independent(
            D.Normal(torch.tanh(means.view(shape)), F.softplus(raw_stds.view(shape)) + self.config.min_std), 1
        )
        return D.MixtureSameFamily(D.Categorical(logits=logits), components), state

    def reset(self):
        """Forget the LSTM state, e.g. at the start of an episode or takeover."""
        self._state = None
        self._steps = 0

    @torch.no_grad()
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """One step's action, carrying the LSTM state between calls; with
        deterministic, the mean of the most likely component."""
        if self._steps % self.config.horizon == 0:
            self._state = None
        device = next(self.parameters()).device
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device)[None, None]
        dist, self._state = self.distribution(obs, self._state)
        if deterministic:
            mode = dist.mixture_distribution.probs.argmax(-1)
            means = dist.component_distribution.base_dist.loc
            action = means.gather(-2, mode[..., None, None].expand(*mode.shape, 1, self.action_dim)).squeeze(-2)
        else:
            action = dist.sample()
        self._steps += 1
        return action.clamp(-1.0, 1.0)[0, 0].cpu().numpy()

    def checkpoint(self) -> dict:
        return {
            "kind": CHECKPOINT_KIND,
            "config": dataclasses.asdict(self.config),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "model": self.state_dict(),
        }


def load_corrector(path: str, device: torch.device):
    """A corrector from either kind of checkpoint; both act(observation,
    deterministic) and expose obs_dim and action_dim."""
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("kind") == CHECKPOINT_KIND:
        operator = RNNOperator(checkpoint["obs_dim"], checkpoint["action_dim"], OperatorConfig(**checkpoint["config"]))
        operator.load_state_dict(checkpoint["model"])
        return operator.to(device).eval()
    return RLPDAgent.from_checkpoint(path, device)
