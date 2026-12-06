"""A synthetic human that takes over from the learner during training.

It stands in for a person supervising training, after Q-OIL's simulated human
(Teegavarapu et al., CoRL 2026, Sec. 4.2 and App. F.4): a gate decides when to
take over, and a trained agent with partial success (the corrector) chooses
the actions until it hands control back.
"""

import collections
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch

from rlpd.agent import RLPDAgent


@dataclass
class HumanConfig:
    # Checkpoint(s) (a run's checkpoints/step_<step>.pt) of the agent that
    # takes over. With several, each takeover is by one picked uniformly at
    # random, e.g. a population of operator-cloned humans
    # (scripts/train_operator_bc.py). Empty means no interventions: plain RLPD.
    corrector: Tuple[str, ...] = ()
    # When to take over, checked at every step the learner controls:
    # "random" with probability intervention_rate; "progress" (Q-OIL's PAM)
    # also with stall_intervention_prob when progress has stalled.
    gate: str = "random"
    intervention_rate: float = 0.005  # PAM's beta when gate=progress
    # Checkpoint whose critic scores progress as V(s) = mean_i Q_i(s, mean
    # action), for gate=progress. Its rewards set the scale of
    # progress_threshold; the PAM values below assume rewards of 0 or 10.
    progress_reference: str = ""
    progress_window: int = 12  # k: progress is V(s_t) - V(s_{t-k})
    progress_threshold: float = -0.158  # delta: stalled when progress is below it
    stall_intervention_prob: float = 0.599  # alpha
    # Each takeover lasts until the episode ends with this probability, and
    # otherwise for a uniform number of steps in [min, max]_takeover_steps.
    full_takeover_prob: float = 0.5
    min_takeover_steps: int = 10
    max_takeover_steps: int = 40
    # The corrector gives its mean action, as in evaluation, so its measured
    # success rate describes the actions it gives; --no-corrector_deterministic
    # samples from its policy instead (the paper does not say which it used).
    corrector_deterministic: bool = True
    # Indices (into --corrector) of correctors that sample from their policy
    # even with corrector_deterministic, so one human can mix a mean-acting
    # RL corrector with sampling operator clones (a mixed-quality human).
    stochastic_correctors: Tuple[int, ...] = ()
    # Keyboard-style teleoperation, applied to every corrector action alike
    # (the write-up's synthetic human; 0 and 1 are off). keyboard_threshold:
    # each arm axis becomes -1, 0 or +1 (0 where the corrector's |action| is
    # below it), as full-speed key presses, and the gripper (last dimension)
    # becomes -1 or +1. hold_steps: each command is kept for that many steps,
    # as a held key, before the human decides again.
    keyboard_threshold: float = 0.0
    hold_steps: int = 1


def keyboard_action(action: np.ndarray, threshold: float) -> np.ndarray:
    """action as key presses: arm axes at -1, 0 or +1 (0 below threshold in
    magnitude), the gripper (last entry) at -1 or +1."""
    arm, gripper = action[:-1], action[-1:]
    keys = np.sign(arm) * (np.abs(arm) >= threshold)
    return np.concatenate([keys, np.where(gripper >= 0, 1.0, -1.0)]).astype(action.dtype)


def critic_value(agent: RLPDAgent) -> Callable[[np.ndarray], float]:
    """V(s) as the ensemble-mean Q of the agent's mean action."""

    @torch.no_grad()
    def value(observation: np.ndarray) -> float:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=agent.device)[None]
        return agent.critic(obs, agent.actor.mode(obs)).mean().item()

    return value


def critic_q(agent: RLPDAgent) -> Callable[[np.ndarray, np.ndarray], float]:
    """Q(s, a) as the agent's ensemble-mean Q, for an action in [-1, 1]."""

    @torch.no_grad()
    def q(observation: np.ndarray, action: np.ndarray) -> float:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=agent.device)[None]
        act = torch.as_tensor(action, dtype=torch.float32, device=agent.device)[None]
        return agent.critic(obs, act).mean().item()

    return q


class SyntheticHuman:
    """Call reset() at the start of every episode and act() at every step."""

    def __init__(
        self,
        config: HumanConfig,
        correctors: Sequence[RLPDAgent],
        rng: np.random.Generator,
        value: Optional[Callable[[np.ndarray], float]] = None,
    ):
        if config.gate not in ("random", "progress"):
            raise ValueError(f"unknown gate {config.gate!r}; use 'random' or 'progress'")
        if config.gate == "progress" and value is None:
            raise ValueError("gate=progress needs a value function (--progress_reference)")
        if not 1 <= config.min_takeover_steps <= config.max_takeover_steps:
            raise ValueError("need 1 <= min_takeover_steps <= max_takeover_steps")
        if not correctors:
            raise ValueError("SyntheticHuman needs at least one corrector")
        if any(not 0 <= i < len(correctors) for i in config.stochastic_correctors):
            raise ValueError(f"stochastic_correctors {config.stochastic_correctors} index past the "
                             f"{len(correctors)} correctors")
        if not 0.0 <= config.keyboard_threshold < 1.0 or config.hold_steps < 1:
            raise ValueError("need 0 <= keyboard_threshold < 1 and hold_steps >= 1")
        self._config = config
        self._correctors = list(correctors)
        # Index of the corrector of the current (or last) takeover.
        self.active_corrector = 0
        self._rng = rng
        self._value = value
        # V of the last k + 1 observations this episode, for gate=progress.
        self._values = collections.deque(maxlen=config.progress_window + 1)
        self._takeover_steps_left = 0.0
        self._held_action = None
        self._held_steps_left = 0

    def reset(self):
        self._takeover_steps_left = 0.0
        self._held_steps_left = 0
        self._values.clear()

    def act(self, observation: np.ndarray) -> Optional[np.ndarray]:
        """The corrector's action if the human controls this step, else None."""
        config = self._config
        if config.gate == "progress":
            self._values.append(self._value(observation))
        if self._takeover_steps_left == 0 and self._rng.random() < self._takeover_prob():
            # Drawn only with several correctors, so one-corrector runs keep
            # the random stream (and results) they had before this option.
            if len(self._correctors) > 1:
                self.active_corrector = int(self._rng.integers(len(self._correctors)))
            self._held_steps_left = 0  # a new takeover decides afresh
            corrector = self._correctors[self.active_corrector]
            if hasattr(corrector, "reset"):
                corrector.reset()  # recurrent correctors start each takeover fresh
            if self._rng.random() < config.full_takeover_prob:
                self._takeover_steps_left = math.inf  # until reset()
            else:
                self._takeover_steps_left = self._rng.integers(
                    config.min_takeover_steps, config.max_takeover_steps + 1
                )
        if self._takeover_steps_left == 0:
            return None
        self._takeover_steps_left -= 1
        if self._held_steps_left > 0:
            self._held_steps_left -= 1
            return self._held_action
        corrector = self._correctors[self.active_corrector]
        deterministic = config.corrector_deterministic and self.active_corrector not in config.stochastic_correctors
        action = corrector.act(observation, deterministic=deterministic)
        if config.keyboard_threshold > 0:
            action = keyboard_action(action, config.keyboard_threshold)
        self._held_action = action
        self._held_steps_left = config.hold_steps - 1
        return action

    def _takeover_prob(self) -> float:
        config = self._config
        values = self._values
        stalled = (
            config.gate == "progress"
            and len(values) == values.maxlen
            and values[-1] - values[0] < config.progress_threshold
        )
        return config.stall_intervention_prob if stalled else config.intervention_rate
