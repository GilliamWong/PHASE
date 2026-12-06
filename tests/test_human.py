"""Checks the synthetic human's gate and takeover lengths."""

import numpy as np
import pytest

from rlpd.human import HumanConfig, SyntheticHuman, keyboard_action

HUMAN_ACTION = np.array([0.5])


class FixedCorrector:
    def act(self, observation, deterministic):
        self.deterministic = deterministic
        return HUMAN_ACTION


def _human(correctors=None, **overrides):
    config = HumanConfig(corrector=("unused",), **overrides)
    # The value of an observation is its first entry.
    return SyntheticHuman(
        config, correctors or [FixedCorrector()], np.random.default_rng(0), lambda o: o[0]
    )


def test_critic_q_is_the_ensemble_mean_for_the_given_action():
    # Catches the oracle's judge scoring the agent's own action instead of
    # the one it is given (it must tell two actions in one state apart).
    import torch

    from rlpd.agent import AgentConfig, RLPDAgent
    from rlpd.human import critic_q

    agent = RLPDAgent(5, 2, AgentConfig(hidden_dims=(32, 32), num_qs=4, num_min_qs=2), torch.device("cpu"))
    observation, actions = np.linspace(-1, 1, 5), [np.array([0.9, -0.9]), np.array([-0.9, 0.9])]
    q = critic_q(agent)
    for action in actions:
        expected = agent.critic(torch.tensor(observation, dtype=torch.float32)[None],
                                torch.tensor(action, dtype=torch.float32)[None]).mean().item()
        assert q(observation, action) == pytest.approx(expected, rel=1e-6)
    assert q(observation, actions[0]) != q(observation, actions[1])


def test_progress_gate_fires_when_value_falls_over_the_window():
    # Catches an off-by-one window (comparing with V(s_{t-k+1}) or
    # V(s_{t-k-1})) or a flipped sign on progress.
    # Never take over unless stalled, then always, for one step.
    human = _human(
        gate="progress",
        intervention_rate=0.0,
        stall_intervention_prob=1.0,
        progress_window=3,
        progress_threshold=-0.5,
        full_takeover_prob=0.0,
        min_takeover_steps=1,
        max_takeover_steps=1,
    )
    # Values rise, then fall by 0.2 per step: V_t - V_{t-3} is first below
    # -0.5 (at -0.6) at the step whose value is 1.4.
    values = [0.0, 1.0, 2.0, 1.8, 1.6, 1.4, 1.2]
    controlled = [human.act(np.array([v])) is not None for v in values]

    assert controlled == [False, False, False, False, False, True, True]


def test_takeovers_last_the_sampled_length_or_until_reset():
    # Catches takeovers that end early, overrun, or survive the episode end.
    short = _human(intervention_rate=1.0, full_takeover_prob=0.0, min_takeover_steps=3, max_takeover_steps=3)
    short.act(np.zeros(1))  # starts a 3-step takeover
    short._config.intervention_rate = 0.0  # no new takeovers from here on
    assert [short.act(np.zeros(1)) is not None for _ in range(4)] == [True, True, False, False]

    full = _human(intervention_rate=1.0, full_takeover_prob=1.0)
    full.act(np.zeros(1))
    full._config.intervention_rate = 0.0
    assert all(full.act(np.zeros(1)) is not None for _ in range(500))
    full.reset()
    assert full.act(np.zeros(1)) is None


def test_corrector_acts_with_its_mean_unless_told_to_sample():
    # Catches --no-corrector_deterministic being ignored, or the default changing.
    for deterministic in (True, False):
        corrector = FixedCorrector()
        human = _human([corrector], intervention_rate=1.0, corrector_deterministic=deterministic)
        human.act(np.zeros(1))
        assert corrector.deterministic is deterministic


def test_listed_correctors_sample_while_the_others_give_their_mean():
    # Catches --stochastic_correctors being ignored (a mixed-quality human's
    # good RL corrector would then sample like the clones, or the clones act
    # with their mean), or applying to the wrong corrector.
    correctors = [FixedCorrector(), FixedCorrector()]
    human = _human(correctors, intervention_rate=1.0, full_takeover_prob=0.0,
                   min_takeover_steps=1, max_takeover_steps=1, stochastic_correctors=(1,))
    seen = {}
    for _ in range(50):
        human.act(np.zeros(1))
        seen[human.active_corrector] = correctors[human.active_corrector].deterministic
    assert seen == {0: True, 1: False}


class NamedCorrector:
    def __init__(self, name):
        self.name = name

    def act(self, observation, deterministic):
        return self.name


def test_each_takeover_is_by_one_corrector_picked_at_random():
    # Catches correctors switching within a takeover, one corrector never
    # being picked, or active_corrector disagreeing with who acted.
    names = ["a", "b", "c"]
    human = _human(
        [NamedCorrector(n) for n in names],
        intervention_rate=1.0,
        full_takeover_prob=0.0,
        min_takeover_steps=5,
        max_takeover_steps=5,
    )
    takeovers = []
    for _ in range(300):
        actions = [human.act(np.zeros(1)) for _ in range(5)]
        assert len(set(actions)) == 1 and actions[0] == names[human.active_corrector]
        takeovers.append(actions[0])
    counts = {n: takeovers.count(n) for n in names}
    assert all(60 < c < 140 for c in counts.values()), counts


def test_keyboard_action_presses_full_keys_with_a_dead_zone():
    # Catches a dead zone in the wrong direction, a non-binary gripper, or
    # the gripper being treated as an arm axis.
    action = np.array([0.9, -0.2, -0.6, 0.0, 0.3, -1.0, 0.1], dtype=np.float32)
    np.testing.assert_array_equal(keyboard_action(action, 0.3), [1, 0, -1, 0, 1, -1, 1])
    assert keyboard_action(action, 0.3).dtype == np.float32


class CountingCorrector:
    def __init__(self):
        self.calls = 0

    def act(self, observation, deterministic):
        self.calls += 1
        return np.array([0.1 * self.calls, -0.5])


def test_held_commands_repeat_and_reset_with_each_takeover():
    # Catches the human re-deciding every step despite hold_steps, a held
    # command leaking into the next takeover, or quantization being skipped.
    corrector = CountingCorrector()
    human = _human([corrector], intervention_rate=1.0, full_takeover_prob=0.0,
                   min_takeover_steps=5, max_takeover_steps=5, hold_steps=3)
    actions = [human.act(np.zeros(1)) for _ in range(5)]
    assert corrector.calls == 2  # decisions at steps 0 and 3
    assert all((a == actions[0]).all() for a in actions[:3]) and (actions[3] != actions[0]).any()
    human.act(np.zeros(1))  # a new takeover starts: decides afresh
    assert corrector.calls == 3

    keyboard = _human([CountingCorrector()], intervention_rate=1.0, keyboard_threshold=0.5)
    np.testing.assert_array_equal(keyboard.act(np.zeros(1)), [0.0, -1.0])


def test_one_corrector_keeps_the_random_stream():
    # Catches the multi-corrector draw shifting single-corrector runs, whose
    # takeover times would then differ from runs made before the option.
    def takeover_steps(human):
        return [human.act(np.zeros(1)) is not None for _ in range(2000)]

    config = dict(intervention_rate=0.05, full_takeover_prob=0.0, min_takeover_steps=2, max_takeover_steps=9)
    expected_rng = np.random.default_rng(0)
    expected, left = [], 0
    for _ in range(2000):
        if left == 0 and expected_rng.random() < 0.05:
            expected_rng.random()  # the full-takeover draw
            left = int(expected_rng.integers(2, 10))
        expected.append(left > 0)
        left = max(left - 1, 0)
    assert takeover_steps(_human(**config)) == expected
