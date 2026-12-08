"""Tests for the learned predictor of near-term trouble (rlpd/trouble.py)."""
import numpy as np
import torch

from rlpd.trouble import TroublePredictor

DEVICE = torch.device("cpu")


def _predictor(**overrides):
    settings = dict(horizon=3, window=400, min_support=50, batch_size=64, seed=0)
    settings.update(overrides)
    return TroublePredictor(2, 5000, DEVICE, **settings)


def _state(x: float) -> torch.Tensor:
    return torch.tensor([x, 1.0])


def test_steps_are_labelled_by_what_follows_them_within_the_horizon():
    # Catches a takeover blaming steps from longer ago than the horizon, a
    # step counted as fine before the horizon has passed, an episode's end
    # mislabelling the steps still waiting, or steps labelled twice.
    predictor = _predictor()
    for _ in range(5):
        predictor.step(_state(0.0))
    # Five steps taken: the first two have gone three steps without trouble.
    assert predictor.stats()["fine_steps"] == 2 and predictor.stats()["trouble_steps"] == 0
    predictor.takeover()
    assert predictor.stats()["fine_steps"] == 2 and predictor.stats()["trouble_steps"] == 3
    predictor.step(_state(0.0))
    predictor.end_episode(failed=True)
    assert predictor.stats()["trouble_steps"] == 4
    predictor.step(_state(0.0))
    predictor.end_episode(failed=False)
    assert predictor.stats()["fine_steps"] == 3 and predictor.stats()["trouble_steps"] == 4


def test_predictor_earns_its_say_only_from_a_record_of_being_right():
    # Catches powers granted before there is a record, a predictor that does
    # not learn a plain pattern, warnings and clearances swapped, or scores
    # judged against outcomes that were already known when they were given.
    rng = np.random.default_rng(0)
    predictor = _predictor()
    assert not predictor.warns(1e9) and not predictor.clears(-1e9)
    assert predictor.update() is None  # nothing to learn from yet
    for episode in range(900):
        x = float(rng.uniform(-1, 1))
        predictor.step(_state(x), stuck=episode % 2 == 0)  # the fixed rule fires at random
        predictor.end_episode(failed=x > 0)  # trouble exactly where the first feature is positive
        predictor.update()
    stats = predictor.stats()
    assert stats["ranking"] > 0.95 and stats["warns"] == 1 and stats["clears"] == 1
    trouble_score, fine_score = predictor.step(_state(0.8)), predictor.step(_state(-0.8))
    assert predictor.warns(trouble_score) and not predictor.clears(trouble_score)
    assert predictor.clears(fine_score) and not predictor.warns(fine_score)


def test_predictor_with_nothing_to_go_on_gets_no_say():
    # Catches thresholds set from too few steps or without the required
    # record (trouble here is unrelated to the state, 30% of the time).
    rng = np.random.default_rng(1)
    predictor = _predictor()
    for episode in range(900):
        predictor.step(_state(float(rng.uniform(-1, 1))), stuck=episode % 2 == 0)
        predictor.end_episode(failed=bool(rng.random() < 0.3))
        predictor.update()
    stats = predictor.stats()
    assert 0.35 < stats["ranking"] < 0.65
    assert stats["warns"] == 0 and stats["clears"] == 0
    assert not predictor.warns(1e9) and not predictor.clears(-1e9)


def test_predictor_gets_no_credit_for_warning_when_nearly_every_step_is_trouble():
    # Catches a warning bar that flagging everything can meet: early in
    # training most steps are followed by a takeover whatever the state, and
    # a predictor that then warns everywhere would make the robot ask all
    # the time.
    rng = np.random.default_rng(2)
    predictor = _predictor(window=800, min_support=100)
    for _ in range(900):
        predictor.step(_state(float(rng.uniform(-1, 1))))
        predictor.end_episode(failed=bool(rng.random() < 0.8))
        predictor.update()
    assert predictor.stats()["warns"] == 0 and not predictor.warns(1e9)


def test_steps_of_episodes_in_which_the_predictor_had_a_say_do_not_count_towards_its_record():
    # Catches a record that confirms itself: where the predictor has a say,
    # its warning brings the takeover that labels the step as trouble, so
    # those steps may train it but must not earn it anything.
    rng = np.random.default_rng(3)
    predictor = _predictor()
    for episode in range(900):
        x = float(rng.uniform(-1, 1))
        predictor.step(_state(x), stuck=episode % 2 == 0, judged=False)
        predictor.end_episode(failed=x > 0)
        predictor.update()
    stats = predictor.stats()
    assert stats["trouble_steps"] + stats["fine_steps"] == 900  # it trained on them
    assert stats["warns"] == 0 and stats["clears"] == 0 and np.isnan(stats["ranking"])
    for episode in range(400):  # the same pattern in judged episodes: now it earns both
        x = float(rng.uniform(-1, 1))
        predictor.step(_state(x), stuck=episode % 2 == 0)
        predictor.end_episode(failed=x > 0)
    assert predictor.stats()["warns"] == 1 and predictor.stats()["clears"] == 1
