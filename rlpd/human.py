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
    # also with stall_intervention_prob when progress has stalled; "region"
    # when the learner has left the area the human demonstrated in (below).
    # "live" is not a synthetic human at all: a person at the keyboard decides
    # (rlpd/live.py), and no corrector is given.
    gate: str = "random"
    # gate="live": while the person controls, turn the gripper back to point
    # straight down (they have no keys to turn it). Off, their actions never
    # rotate it, and an episode in which the robot tilted it is one to give up on.
    live_level: bool = False
    # gate="live": control returns to the robot once the person has held no
    # movement key (nor pressed the gripper key) for this many steps, 20 per
    # second; 0: only when they press E or Enter.
    live_idle_handback: int = 4
    # gate="live": show the robot's distance from D_good (in spacings between
    # different demos' states) as a gauge, with these two marks: within the
    # first the robot is back among the good states (let go), beyond the
    # second it has left them (step in). Advice only; empty: no gauge. Needs
    # --phase. In two keyboard sessions the person took over at a median 3.4
    # spacings and handed back at 1.0-1.4.
    live_gauge: Tuple[float, ...] = ()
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
    # gate="region": a person steps in when the robot leaves the route they
    # would take, and hands back once it is on it again. One of the humans
    # supervises each episode (drawn when it starts). They take over once the
    # learner has spent region_patience consecutive steps farther than
    # region_multiple from their demos' states, and hand back once the state
    # is within region_return_multiple again, after lingering for a uniform
    # number of further steps in [0, linger_steps]. Distances are in the
    # region's own unit, the typical spacing between different demos' states
    # (PHASE's cross-demo spacing). max_takeover_steps still ends a takeover;
    # full_takeover_prob and min_takeover_steps are not used.
    region_multiple: float = 4.0
    region_return_multiple: float = 2.5
    region_patience: int = 3
    linger_steps: int = 0
    # A supervisor who has already handed back this many times in an episode
    # does not hand back at the next takeover: with a robot that drifts off
    # again every time, a person finishes the task themselves (without it, an
    # untrained robot's episodes were all hand-backs and no successes). If
    # that takeover has not ended the episode within max_takeover_steps they
    # give up, and the learner has the rest of the episode to itself, so a
    # hopeless episode does not fill the data with human steps. 0: always
    # hand back.
    finish_after_handbacks: int = 0
    # gate="value": a supervisor who judges how the task is going rather than
    # where the robot is. The reference critic (progress_reference) scores
    # each state; "best" is the highest score so far this episode. They take
    # over once the score has been more than value_drop below best for
    # value_patience consecutive steps (the robot has undone its progress),
    # or has set no new best for value_stall steps (it is stuck; 0: off).
    # They hand back once the score is more than value_regain above the best
    # at the takeover (the trouble is behind them and the task has moved on),
    # or never if value_regain is negative: then they finish the task. max_takeover_steps still ends a
    # takeover; the robot then starts afresh from the score it is left with,
    # or, with value_give_up, the supervisor fails the episode there (as a
    # person does with a state they cannot rescue): it ends at that step.
    # value_idle_steps: before handing back they keep control for that many
    # more steps without moving the arm (the gripper keeps its command), as a
    # person does who waits a moment before letting go; the steps are
    # recorded as their actions.
    # The corrector is drawn at each takeover. Nothing here uses the
    # demonstrations, so this human shares nothing with PHASE's D_good.
    value_drop: float = 1.0
    value_patience: int = 3
    value_stall: int = 0
    value_regain: float = 0.0
    value_give_up: bool = False
    value_idle_steps: int = 0
    # With a robot that asks for help (act(asked=...)), when a takeover
    # starts: "gate": while it asks and the human's own judgement says so (a
    # needless request is declined, a robot that does not ask is left alone;
    # help can only shrink); "obey": whenever it asks, the human's own
    # judgement not consulted; "either": when it asks or the human would
    # have stepped in anyway; "agree" (gate=value): when the human would
    # have stepped in anyway, or it asks and the human half agrees (their own
    # score has set no new best for ask_agree_steps steps), so a request
    # brings help sooner where it is needed and is ignored where it is not,
    # as a person watching does.
    ask_response: str = "gate"
    ask_agree_steps: int = 5
    # gate=value: they also hand back as soon as the robot signals that it
    # can carry on (train.py's --release_gain), whatever value_regain says.
    release_on_ready: bool = False
    # gate="value": a human about to step in fails the episode instead when
    # the reference critic scores the state below this: they judge that even
    # they cannot finish from there. 0: never. (From 2026-12-07 18:23 to
    # 2026-12-08 02:40, commits 0ea501d to b81f527, 0 did not mean never: the
    # test below was a bare `value < value_refuse`, so every gate=value human
    # refused states the reference critic scored below zero. Runs made with
    # that code are reproduced by --value_refuse=1e-6.)
    value_refuse: float = 0.0
    # Per corrector, the dataset mask whose demos are that human's region
    # (e.g. "better_operator_2" in the multi-human datasets), so the humans
    # disagree about where the route is; empty: all the demos, for everyone.
    region_filters: Tuple[str, ...] = ()
    # The corrector gives its mean action, as in evaluation, so its measured
    # success rate describes the actions it gives; --no-corrector_deterministic
    # samples from its policy instead (the paper does not say which it used).
    corrector_deterministic: bool = True
    # Indices (into --corrector) of correctors that sample from their policy
    # even with corrector_deterministic, so one human can mix a mean-acting
    # RL corrector with sampling operator clones (a mixed-quality human).
    stochastic_correctors: Tuple[int, ...] = ()
    # Keyboard-style teleoperation of the corrector's actions (the write-up's
    # synthetic human; 0 and 1 are off). keyboard_threshold:
    # each arm axis becomes -1, 0 or +1 (0 where the corrector's |action| is
    # below it), as full-speed key presses, and the gripper (last dimension)
    # becomes -1 or +1. hold_steps: each command is kept for that many steps,
    # as a held key, before the human decides again.
    keyboard_threshold: float = 0.0
    hold_steps: int = 1
    # Indices (into --corrector) of the correctors the two options above apply
    # to, so some humans can be clumsier at the controls than others while
    # knowing the task equally well; empty: all of them.
    keyboard_correctors: Tuple[int, ...] = ()
    # A human at the keyboard (see keyboard_correctors) pauses: with this
    # probability a step of theirs does not move the arm (the gripper command
    # is kept), as a person does while thinking or finding a key. Those steps
    # are recorded as their actions like the rest.
    pause_prob: float = 0.0


def keyboard_action(action: np.ndarray, threshold: float) -> np.ndarray:
    """action as key presses: arm axes at -1, 0 or +1 (0 below threshold in
    magnitude), the gripper (last entry) at -1 or +1."""
    arm, gripper = action[:-1], action[-1:]
    keys = np.sign(arm) * (np.abs(arm) >= threshold)
    return np.concatenate([keys, np.where(gripper >= 0, 1.0, -1.0)]).astype(action.dtype)


class StallTest:
    """Is whoever acts stuck, judging by a score of the states they pass
    through? best is the highest score since reset(). Stuck: the score has
    been more than `drop` below best for `patience` consecutive steps (ground
    was lost; drop 0: off), or has set no new best for `stall` steps (0: off).
    The supervisor applies it to a reference critic's score, a robot that
    asks for help to its own critic's."""

    def __init__(self, stall: int, drop: float, patience: int):
        self._stall, self._drop, self._patience = stall, drop, patience
        self.reset()

    def reset(self, score: float = -math.inf):
        """Starts afresh, judged against this score."""
        self.best, self.since_best, self._below_steps = score, 0, 0

    def step(self, score: float) -> bool:
        if score > self.best:
            self.best, self.since_best = score, 0
        else:
            self.since_best += 1
        self._below_steps = self._below_steps + 1 if self._drop > 0 and score < self.best - self._drop else 0
        return self._below_steps >= self._patience > 0 or self.since_best >= self._stall > 0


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
        regions: Optional[Sequence[Callable[[np.ndarray], float]]] = None,
        abandon: Optional[Callable[[], None]] = None,
    ):
        """regions, for gate="region": per corrector, the distance from an
        observation to that human's demos, in the region's spacing unit.
        abandon, for value_give_up: ends the episode at the coming step."""
        if config.gate not in ("random", "progress", "region", "value"):
            raise ValueError(f"unknown gate {config.gate!r}; use 'random', 'progress', 'region' or 'value'")
        if config.gate in ("progress", "value") and value is None:
            raise ValueError(f"gate={config.gate} needs a value function (--progress_reference)")
        if config.gate == "value" and (config.value_drop <= 0 or config.value_patience < 1 or config.value_stall < 0):
            raise ValueError("need value_drop > 0, value_patience >= 1 and value_stall >= 0")
        if config.value_idle_steps < 0 or (config.value_idle_steps > 0 and config.gate != "value"):
            raise ValueError("value_idle_steps must be >= 0 and needs gate=value")
        if config.value_give_up and (config.gate != "value" or abandon is None):
            raise ValueError("value_give_up needs gate=value and a way to end the episode")
        if config.value_refuse < 0 or (config.value_refuse > 0 and (config.gate != "value" or abandon is None)):
            raise ValueError("value_refuse must be >= 0 and needs gate=value and a way to end the episode")
        if config.ask_response not in ("gate", "obey", "either", "agree"):
            raise ValueError(f"unknown ask_response {config.ask_response!r}; use 'gate', 'obey', 'either' or 'agree'")
        if config.release_on_ready and config.gate != "value":
            raise ValueError("release_on_ready needs gate=value")
        if config.ask_response == "agree" and (config.gate != "value" or config.ask_agree_steps < 0):
            raise ValueError("ask_response='agree' needs gate=value and ask_agree_steps >= 0")
        if not 0.0 <= config.pause_prob < 1.0:
            raise ValueError("pause_prob must be in [0, 1)")
        if config.gate == "region":
            if regions is None or len(regions) != len(correctors):
                raise ValueError("gate=region needs one region per corrector")
            if not 0 <= config.region_return_multiple <= config.region_multiple:
                # Handing back farther out than the takeover distance would
                # hand back at once, outside the region.
                raise ValueError("need 0 <= region_return_multiple <= region_multiple")
            if config.region_patience < 1 or config.linger_steps < 0:
                raise ValueError("need region_patience >= 1 and linger_steps >= 0")
        # (gate=region and gate=value do not use min_takeover_steps.)
        if config.gate not in ("region", "value") and not 1 <= config.min_takeover_steps <= config.max_takeover_steps:
            raise ValueError("need 1 <= min_takeover_steps <= max_takeover_steps")
        if config.max_takeover_steps < 1:
            raise ValueError("need max_takeover_steps >= 1")
        if not correctors:
            raise ValueError("SyntheticHuman needs at least one corrector")
        for name in ("stochastic_correctors", "keyboard_correctors"):
            if any(not 0 <= i < len(correctors) for i in getattr(config, name)):
                raise ValueError(f"{name} {getattr(config, name)} index past the {len(correctors)} correctors")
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
        self._regions = regions
        self._abandon = abandon
        # For gate=region: consecutive steps outside the region while the
        # learner controls; and, during a takeover, the steps the human still
        # lingers after getting back inside (None until then).
        self._outside_steps = 0
        self._linger_steps_left = None
        # This episode's hand-backs, and whether the supervisor has started
        # the takeover in which they finish the task (finish_after_handbacks).
        self._handbacks = 0
        self._finishing = False
        # For gate=value: how the task is going by the reference critic's
        # score, the best score at the current takeover, and whether a
        # takeover is under way.
        self._progress = StallTest(config.value_stall, config.value_drop, config.value_patience)
        self._best_at_takeover = -math.inf
        self._in_takeover = False
        self._asked = None  # see act()
        self._ready = False
        # The hand-back is decided and the supervisor is letting go (value_idle_steps).
        self._idling = False

    def reset(self):
        self._takeover_steps_left = 0.0
        self._held_steps_left = 0
        self._values.clear()
        self._outside_steps = 0
        self._handbacks = 0
        self._finishing = False
        self._progress.reset()
        self._in_takeover = False
        self._idling = False
        if self._config.gate == "region" and len(self._correctors) > 1:
            # This episode's supervisor: their region decides when to step in.
            self.active_corrector = int(self._rng.integers(len(self._correctors)))

    def act(self, observation: np.ndarray, asked: Optional[bool] = None,
            ready: Optional[bool] = None) -> Optional[np.ndarray]:
        """The corrector's action if the human controls this step, else None.
        asked: whether the robot is asking for help at this state. None: the
        human decides alone when to step in. Otherwise the request and their
        own judgement combine as config.ask_response says. ready: the robot
        signals that it can carry on from this state (see release_on_ready)."""
        config = self._config
        self._asked = asked
        self._ready = bool(ready)
        if config.gate == "region":
            self._region_step(observation)
        elif config.gate == "value":
            self._value_step(observation)
        else:
            if config.gate == "progress":
                self._values.append(self._value(observation))
            if self._takeover_steps_left == 0 and self._starts(self._rng.random() < self._takeover_prob()):
                # Drawn only with several correctors, so one-corrector runs keep
                # the random stream (and results) they had before this option.
                if len(self._correctors) > 1:
                    self.active_corrector = int(self._rng.integers(len(self._correctors)))
                self._begin_takeover()
                if self._rng.random() < config.full_takeover_prob:
                    self._takeover_steps_left = math.inf  # until reset()
                else:
                    self._takeover_steps_left = self._rng.integers(
                        config.min_takeover_steps, config.max_takeover_steps + 1
                    )
        if self._takeover_steps_left == 0:
            return None
        self._takeover_steps_left -= 1
        if self._idling:
            action = self._held_action.copy()  # their last command, the arm at rest
            action[:-1] = 0.0
            return action
        if self._held_steps_left > 0:
            self._held_steps_left -= 1
            return self._held_action
        corrector = self._correctors[self.active_corrector]
        deterministic = config.corrector_deterministic and self.active_corrector not in config.stochastic_correctors
        action = corrector.act(observation, deterministic=deterministic)
        at_keyboard = not config.keyboard_correctors or self.active_corrector in config.keyboard_correctors
        if at_keyboard and config.keyboard_threshold > 0:
            action = keyboard_action(action, config.keyboard_threshold)
        if at_keyboard and config.pause_prob > 0 and self._rng.random() < config.pause_prob:
            action = action.copy()
            action[:-1] = 0.0
        self._held_action = action
        self._held_steps_left = config.hold_steps - 1 if at_keyboard else 0
        return action

    def _starts(self, wants: bool) -> bool:
        """Whether a takeover starts now. wants: the human's own judgement."""
        if self._asked is None:
            return wants
        response = self._config.ask_response
        if response == "agree":
            return wants or (self._asked and self._progress.since_best >= self._config.ask_agree_steps)
        return self._asked if response == "obey" else (wants and self._asked) if response == "gate" else (wants or self._asked)

    def _begin_takeover(self):
        self._held_steps_left = 0  # a new takeover decides afresh
        corrector = self._correctors[self.active_corrector]
        if hasattr(corrector, "reset"):
            corrector.reset()  # recurrent correctors start each takeover fresh

    def _region_step(self, observation: np.ndarray):
        """gate=region: starts a takeover after region_patience steps outside
        the supervisor's region, and ends one once the state is back inside
        and the lingering steps are spent."""
        config = self._config
        distance = self._regions[self.active_corrector](observation)
        if self._takeover_steps_left == 0:
            if self._finishing:
                return  # the finishing takeover ran out of steps: given up
            self._outside_steps = self._outside_steps + 1 if distance > config.region_multiple else 0
            if self._starts(self._outside_steps >= config.region_patience):
                self._begin_takeover()
                self._finishing = 0 < config.finish_after_handbacks <= self._handbacks
                self._takeover_steps_left = config.max_takeover_steps
                self._linger_steps_left = None
                # A takeover that runs out of steps while still outside is
                # followed by region_patience learner steps, not another at once.
                self._outside_steps = 0
            return
        if self._finishing:
            return  # no hand-back
        if self._linger_steps_left is None and distance <= config.region_return_multiple:
            self._linger_steps_left = int(self._rng.integers(0, config.linger_steps + 1))
        if self._linger_steps_left is not None:
            if self._linger_steps_left == 0:
                self._takeover_steps_left = 0  # hand back: the learner acts in this state
                self._outside_steps = 0
                self._handbacks += 1
            else:
                self._linger_steps_left -= 1

    def _value_step(self, observation: np.ndarray):
        """gate=value: starts a takeover when the reference critic's score has
        fallen well below the episode's best or has stalled, and ends one once
        the score is back above the best it had at the takeover."""
        config = self._config
        value = self._value(observation)
        if self._takeover_steps_left == 0:
            self._idling = False
            if self._in_takeover:
                # The takeover ran out of steps without getting back: the
                # robot goes on from here, judged against this score.
                self._in_takeover = False
                self._progress.reset(value)
                if config.value_give_up:
                    self._abandon()
                    return
            if self._starts(self._progress.step(value)):
                if config.value_refuse > 0 and value < config.value_refuse:
                    self._abandon()  # hopeless: not worth a rescue
                    return
                if len(self._correctors) > 1:
                    self.active_corrector = int(self._rng.integers(len(self._correctors)))
                self._begin_takeover()
                self._in_takeover = True
                self._best_at_takeover = self._progress.best
                self._takeover_steps_left = config.max_takeover_steps
            return
        if self._idling:
            return
        regained = config.value_regain >= 0 and value > self._best_at_takeover + config.value_regain
        if regained or (config.release_on_ready and self._ready):
            # Hand back: the learner acts in this state, or after the idle steps.
            self._takeover_steps_left = config.value_idle_steps
            self._idling = config.value_idle_steps > 0
            self._in_takeover = False
            self._progress.reset(value)

    def _takeover_prob(self) -> float:
        config = self._config
        values = self._values
        stalled = (
            config.gate == "progress"
            and len(values) == values.maxlen
            and values[-1] - values[0] < config.progress_threshold
        )
        return config.stall_intervention_prob if stalled else config.intervention_rate
