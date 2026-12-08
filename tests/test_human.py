"""Checks the synthetic human's gate and takeover lengths."""

import dataclasses

import numpy as np
import pytest

from rlpd.human import HumanConfig, StallTest, SyntheticHuman, keyboard_action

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


def test_keyboard_options_apply_only_to_the_listed_correctors():
    # Catches the keyboard handicap reaching every human (no skilled one left
    # to compare with) or none of the listed ones.
    correctors = [CountingCorrector(), CountingCorrector()]
    human = _human(correctors, intervention_rate=1.0, full_takeover_prob=0.0, min_takeover_steps=4,
                   max_takeover_steps=4, keyboard_threshold=0.5, hold_steps=2, keyboard_correctors=(1,))
    seen = set()
    for _ in range(20):
        calls = [c.calls for c in correctors]
        actions = [human.act(np.zeros(1)) for _ in range(4)]
        i = human.active_corrector
        seen.add(i)
        if i == 0:  # skilled: decides every step, actions as the corrector gave them
            assert correctors[0].calls - calls[0] == 4 and all(a[-1] == -0.5 for a in actions)
        else:  # at the keyboard: full key presses, each held for two steps
            assert correctors[1].calls - calls[1] == 2 and all(a[-1] == -1.0 for a in actions)
            assert (actions[0] == actions[1]).all() and (actions[2] == actions[3]).all()
    assert seen == {0, 1}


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


def _region_human(correctors=None, regions=None, **overrides):
    # A region's distance is the observation's entry with the human's index.
    correctors = correctors or [FixedCorrector()]
    regions = regions or [lambda o, i=i: o[i] for i in range(len(correctors))]
    config = HumanConfig(corrector=("unused",) * len(correctors), gate="region", **overrides)
    return SyntheticHuman(config, correctors, np.random.default_rng(0), regions=regions)


def test_region_gate_steps_in_outside_the_region_and_hands_back_inside():
    # Catches a takeover on a single stray step (patience), one that starts or
    # ends at the wrong distance, or the human keeping the step on which the
    # robot is back inside.
    human = _region_human(region_multiple=3.0, region_return_multiple=1.0, region_patience=2, max_takeover_steps=50)
    human.reset()
    distances = [1.0, 4.0, 2.0, 4.0, 4.0, 5.0, 2.0, 0.5, 0.5, 4.0]
    controlled = [human.act(np.array([d])) is not None for d in distances]
    assert controlled == [False, False, False, False, True, True, True, False, False, False]
    with pytest.raises(ValueError, match="one region per corrector"):
        SyntheticHuman(HumanConfig(corrector=("unused",), gate="region"), [FixedCorrector()], np.random.default_rng(0))


def test_region_gate_lingers_up_to_linger_steps_after_getting_back_inside():
    # Catches lingering that never happens, overruns its bound, or is not
    # drawn afresh for each takeover.
    human = _region_human(region_multiple=3.0, region_return_multiple=1.0, region_patience=1, linger_steps=3)
    lingered = set()
    for _ in range(200):
        human.reset()
        assert human.act(np.array([5.0])) is not None  # outside: taken over at once
        steps = 0
        while human.act(np.array([0.0])) is not None:
            steps += 1
        lingered.add(steps)
    assert lingered == {0, 1, 2, 3}


def test_region_gate_ends_a_takeover_that_never_gets_back_at_the_step_limit():
    # Catches the step limit being ignored for region takeovers, or the next
    # takeover starting without the patience steps in between.
    human = _region_human(region_multiple=3.0, region_patience=2, max_takeover_steps=4)
    human.reset()
    controlled = [human.act(np.array([5.0])) is not None for _ in range(9)]
    assert controlled == [False, True, True, True, True, False, True, True, True]


def test_region_gate_has_one_supervisor_per_episode_with_their_own_region():
    # Catches the supervisor changing within an episode, another human's
    # region deciding the takeover, or one human never supervising.
    names = ["a", "b"]
    human = _region_human([NamedCorrector(n) for n in names], region_multiple=3.0, region_patience=1)
    supervised = []
    for _ in range(100):
        human.reset()
        supervisor = human.active_corrector
        # Far outside human a's region, inside human b's.
        actions = [human.act(np.array([5.0, 0.0])) for _ in range(4)]
        assert human.active_corrector == supervisor
        assert actions == ([names[0]] * 4 if supervisor == 0 else [None] * 4)
        supervised.append(supervisor)
    assert 25 < supervised.count(0) < 75


def test_region_gate_supervisor_finishes_the_episode_after_enough_hand_backs():
    # Catches the supervisor handing back forever to a robot that keeps
    # drifting off (no episode would then end in success early in training),
    # or the count of hand-backs carrying over to the next episode.
    human = _region_human(region_multiple=3.0, region_return_multiple=1.0, region_patience=1, finish_after_handbacks=1)
    human.reset()
    controlled = [human.act(np.array([d])) is not None for d in [5.0, 0.0, 5.0, 0.0, 0.0, 0.0]]
    assert controlled == [True, False, True, True, True, True]
    human.reset()
    assert [human.act(np.array([d])) is not None for d in [0.0, 5.0, 0.0]] == [False, True, False]
    # A finishing takeover that runs out of steps is the last of the episode.
    brief = _region_human(region_multiple=3.0, region_return_multiple=1.0, region_patience=1, finish_after_handbacks=1,
                          max_takeover_steps=3)
    brief.reset()
    controlled = [brief.act(np.array([d])) is not None for d in [5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]]
    assert controlled == [True, False, True, True, True, False, False, False]


def _value_human(correctors=None, **overrides):
    """A gate=value human; the value of an observation is its first entry."""
    config = HumanConfig(corrector=("unused",) * len(correctors or [0]), gate="value", max_takeover_steps=50,
                         **overrides)
    return SyntheticHuman(config, correctors or [FixedCorrector()], np.random.default_rng(0), lambda o: o[0])


def _controls(human, values):
    return [human.act(np.array([v])) is not None for v in values]


def test_value_gate_steps_in_after_lost_progress_and_hands_back_once_it_is_regained():
    # Catches a takeover at the start of an episode (low scores are normal
    # there), at a brief dip, a hand-back before the lost ground is made up,
    # or the supervisor stepping in again right after handing back.
    human = _value_human(value_drop=1.0, value_patience=2, value_regain=0.5)
    human.reset()
    #        rising      dip  back  fall for two steps  recovering   back above 3 + 0.5, then on
    values = [1, 2, 3,   1.5, 3,    1.9, 1.5, 1.0,      2.0, 3.2,    3.6, 3.4, 3.0]
    assert _controls(human, values) == [False] * 6 + [True] * 4 + [False] * 3


def test_value_gate_steps_in_when_progress_stalls():
    # Catches a robot that hovers without losing ground being left alone
    # for the whole episode, or the stall rule firing while it still improves.
    human = _value_human(value_drop=5.0, value_stall=3)
    human.reset()
    assert _controls(human, [1, 2, 3, 3, 3, 3, 3]) == [False] * 5 + [True] * 2
    human.reset()
    assert not any(_controls(human, [1, 2, 3, 4, 5, 6, 7]))


def test_value_gate_finisher_keeps_control_and_a_spent_takeover_starts_afresh():
    # Catches a finisher (negative value_regain) handing back, or a takeover
    # that ran out of steps being followed at once by another although the
    # score has not fallen further.
    human = _value_human(value_drop=1.0, value_patience=1, value_regain=-1.0)
    human.reset()
    controls = _controls(human, [3.0, 1.0] + [9.0] * 49 + [1.0] * 5)
    assert controls == [False] + [True] * 50 + [False] * 5
    with pytest.raises(ValueError):
        _value_human(value_drop=0.0)


def test_supervisor_of_a_robot_that_asks_steps_in_only_while_asked_and_only_if_needed():
    # Catches a takeover of a robot that did not ask, a request granted
    # although the supervisor sees nothing wrong (it must be declined), their
    # judgement not kept up to date while unasked, or a takeover that is
    # under way being dropped when the robot stops asking.
    stalled = [1, 2, 3, 3, 3, 3, 3, 3]

    def controls(asked):
        human = _value_human(value_drop=5.0, value_stall=3, value_regain=-1.0)
        human.reset()
        return [human.act(np.array([v]), asked=a) is not None for v, a in zip(stalled, asked)]

    assert controls([None] * 8) == [False] * 5 + [True] * 3
    assert controls([False] * 8) == [False] * 8
    assert controls([True] * 8) == [False] * 5 + [True] * 3  # asking early is declined until it is stuck
    assert controls([False] * 6 + [True, False]) == [False] * 6 + [True, True]


def test_stall_test_fires_on_no_new_best_or_on_lost_ground_and_starts_afresh_on_reset():
    # Catches a test that fires while the score still climbs, that never
    # fires on a plateau, that counts a brief dip as lost ground, whose
    # switched-off halves still fire, or that remembers the old best after
    # reset (a robot just handed back control would ask again at once).
    stall_only = StallTest(stall=3, drop=0.0, patience=3)
    assert [stall_only.step(v) for v in [1, 2, 3, 3, 3, 3, 0, 4]] == [False] * 5 + [True, True, False]
    drop_only = StallTest(stall=0, drop=1.0, patience=2)
    assert [drop_only.step(v) for v in [5, 3, 5, 3, 3, 3, 4.5]] == [False, False, False, False, True, True, False]
    stall_only.reset(2.0)
    assert [stall_only.step(v) for v in [2, 2, 2]] == [False, False, True]


def test_supervisor_can_answer_every_request_or_add_requests_to_their_own_judgement():
    # Catches "obey" still waiting for the supervisor's own trigger or acting
    # without a request, "either" dropping one of the two reasons to step in,
    # or either mode changing a supervisor whose robot does not ask at all.
    stalled = [1, 2, 3, 3, 3, 3, 3, 3]  # their own judgement fires at the sixth step

    def controls(response, asked):
        # Stepping in resets what they judge by, so hand-backs are switched off.
        human = _value_human(value_drop=5.0, value_stall=3, value_regain=-1.0, ask_response=response)
        human.reset()
        return [human.act(np.array([v]), asked=a) is not None for v, a in zip(stalled, asked)]

    early = [False, True] + [False] * 6
    assert controls("obey", early) == [False] + [True] * 7  # finishes: no hand-back
    assert controls("obey", [False] * 8) == [False] * 8
    assert controls("either", early) == [False] + [True] * 7
    assert controls("either", [False] * 8) == [False] * 5 + [True] * 3
    assert controls("obey", [None] * 8) == controls("either", [None] * 8) == [False] * 5 + [True] * 3
    with pytest.raises(ValueError, match="ask_response"):
        _value_human(ask_response="sometimes")


def test_supervisor_fails_the_episode_instead_of_rescuing_a_state_they_judge_hopeless():
    # Catches a rescue started from a hopeless state, an episode failed
    # although the supervisor saw no reason to step in, or one failed from a
    # state that was worth rescuing.
    ended = []
    config = HumanConfig(corrector=("unused",), gate="value", max_takeover_steps=50, value_drop=1.0,
                         value_patience=1, value_regain=-1.0, value_refuse=1.5)
    make = lambda: SyntheticHuman(config, [FixedCorrector()], np.random.default_rng(0), lambda o: o[0],
                                  abandon=lambda: ended.append(True))
    human = make()
    human.reset()
    assert _controls(human, [1.0, 1.2, 1.4]) == [False] * 3 and not ended  # low, but nothing has gone wrong
    human = make()
    human.reset()
    assert _controls(human, [5.0, 3.0, 3.0]) == [False, True, True] and not ended  # lost ground, worth a rescue
    human = make()
    human.reset()
    assert _controls(human, [5.0, 1.0]) == [False, False] and ended == [True]  # lost ground, hopeless
    with pytest.raises(ValueError, match="value_refuse"):
        SyntheticHuman(config, [FixedCorrector()], np.random.default_rng(0), lambda o: o[0])
    # With the option off (0) no state is refused, whatever its score: a
    # reference critic scores hopeless states slightly below zero, and a bare
    # "score < 0" test once made every simulated supervisor refuse them.
    off = SyntheticHuman(dataclasses.replace(config, value_refuse=0.0), [FixedCorrector()], np.random.default_rng(0),
                         lambda o: o[0], abandon=lambda: ended.append("off"))
    off.reset()
    assert _controls(off, [5.0, -0.7, -0.7]) == [False, True, True] and "off" not in ended


def test_value_gate_supervisor_who_gives_up_ends_the_episode_when_the_takeover_runs_out():
    # Catches giving up during a takeover that still has steps, after one
    # that got back and was handed over, or never.
    ended = []
    config = HumanConfig(corrector=("unused",), gate="value", max_takeover_steps=3, value_drop=1.0,
                         value_patience=1, value_regain=0.5, value_give_up=True)
    human = SyntheticHuman(config, [FixedCorrector()], np.random.default_rng(0), lambda o: o[0],
                           abandon=lambda: ended.append(True))
    human.reset()
    assert _controls(human, [3.0, 1.0, 2.0, 4.0, 4.0]) == [False, True, True, False, False] and not ended
    human.reset()
    assert _controls(human, [3.0, 1.0, 1.0, 1.0]) == [False, True, True, True] and not ended
    assert human.act(np.array([1.0])) is None and ended == [True]
    with pytest.raises(ValueError):
        SyntheticHuman(config, [FixedCorrector()], np.random.default_rng(0), lambda o: o[0])


def test_value_gate_supervisor_idles_before_handing_back():
    # Catches the idle steps being skipped, never ending, moving the arm,
    # dropping the gripper command, or being taken for a takeover that ran
    # out of steps (which would fail the episode).
    moving = np.array([0.5, -0.5, 1.0])

    class Mover:
        def act(self, observation, deterministic):
            return moving

    ended = []
    config = HumanConfig(corrector=("unused",), gate="value", max_takeover_steps=3, value_drop=1.0,
                         value_patience=1, value_regain=0.5, value_give_up=True, value_idle_steps=2)
    human = SyntheticHuman(config, [Mover()], np.random.default_rng(0), lambda o: o[0],
                           abandon=lambda: ended.append(True))
    human.reset()
    #                       falls rescuing  better: idle, idle   handed back
    actions = [human.act(np.array([v])) for v in [3.0, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0]]
    assert [a is not None for a in actions] == [False, True, True, True, True, False, False]
    assert all((a == moving).all() for a in actions[1:3])
    assert all((a == [0.0, 0.0, 1.0]).all() for a in actions[3:5]) and not ended
    with pytest.raises(ValueError):
        _human(value_idle_steps=2)


def test_pauses_stop_the_arm_only_for_the_humans_at_the_keyboard():
    # Catches pauses reaching the skilled humans too, the gripper command
    # being dropped during a pause, or no pauses at all.
    moving = np.array([0.5, -0.5, 1.0])

    class Mover:
        def act(self, observation, deterministic):
            return moving

    human = _value_human([Mover(), Mover()], value_drop=1.0, value_patience=1, value_regain=-1.0,
                         pause_prob=0.5, keyboard_correctors=(1,))
    paused = {0: [], 1: []}
    for _ in range(40):
        human.reset()
        human.act(np.array([3.0]))
        action = human.act(np.array([1.0]))
        assert action[-1] == 1.0
        paused[human.active_corrector].append(bool((action[:-1] == 0).all()))
    assert not any(paused[0]) and 0.2 < np.mean(paused[1]) < 0.8


def test_supervisor_who_must_agree_answers_a_request_sooner_and_ignores_a_needless_one():
    # Catches a request answered while the task is still moving forward (a
    # needless one must be ignored), a request that does not bring help
    # sooner than the supervisor's own slower judgement, or their own
    # judgement no longer acting without a request.
    def controls(values, asked):
        human = _value_human(value_drop=5.0, value_stall=6, value_regain=-1.0, ask_response="agree", ask_agree_steps=2)
        human.reset()
        return [human.act(np.array([v]), asked=a) is not None for v, a in zip(values, asked)]

    climbing, stalled = [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 3, 3, 3, 3, 3, 3, 3]
    assert controls(climbing, [True] * 8) == [False] * 8
    assert controls(stalled, [True] * 10) == [False] * 4 + [True] * 6  # two steps without a new best
    assert controls(stalled, [False] * 10) == [False] * 8 + [True] * 2  # their own judgement, at six steps
    with pytest.raises(ValueError, match="agree"):
        SyntheticHuman(HumanConfig(corrector=("unused",), gate="random", ask_response="agree"), [FixedCorrector()],
                       np.random.default_rng(0))


def test_supervisor_hands_back_at_the_robots_signal_only_when_told_to_follow_it():
    # Catches the signal ignored by a supervisor meant to follow it, obeyed by
    # one who is not, ending a takeover that has not started, or the
    # supervisor stepping straight back in after handing over at the signal.
    def controls(ready, **overrides):
        human = _value_human(value_drop=5.0, value_stall=3, value_regain=-1.0, **overrides)  # finishes the task
        human.reset()
        values = [1, 2, 2, 2, 2, 2.5, 2.6, 2.7, 2.8]
        return [human.act(np.array([v]), asked=None, ready=r) is not None for v, r in zip(values, ready)]

    signal_at_six = [False] * 6 + [True] + [False] * 2
    assert controls(signal_at_six, release_on_ready=True) == [False] * 4 + [True, True] + [False] * 3
    assert controls(signal_at_six) == [False] * 4 + [True] * 5  # not following it: they finish
    assert controls([True] * 9, release_on_ready=True)[:5] == [False] * 4 + [True]  # nothing to hand back before a takeover
    with pytest.raises(ValueError, match="release_on_ready"):
        SyntheticHuman(HumanConfig(corrector=("unused",), gate="random", release_on_ready=True), [FixedCorrector()],
                       np.random.default_rng(0))
