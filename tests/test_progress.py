"""Tests for the state-based stand-in for Reward-DAgger's progress model and its gate."""

import numpy as np
import torch
from scipy.stats import spearmanr

from rlpd.progress import SpearmanGate, demo_progress, fit_progress_model, rank_trend


def _demos(lengths, rng):
    """Can-layout observations (23 numbers) for demos of these lengths, in which the can rises steadily."""
    observations, next_observations, masks = [], [], []
    for n in lengths:
        obs = rng.normal(size=(n + 1, 23)).astype(np.float32) * 0.01
        obs[:, 9] = np.linspace(0.8, 1.0, n + 1)  # the can's height
        observations.append(obs[:-1]); next_observations.append(obs[1:])
        m = np.ones(n, np.float32); m[-1] = 0.0
        masks.append(m)
    cat = lambda x: torch.as_tensor(np.concatenate(x))
    return cat(observations), cat(next_observations), cat(masks)


def test_demo_progress_runs_from_0_to_1_within_each_demo():
    # Catches progress not restarting at a demo boundary or not reaching 1 at a demo's last step.
    obs, nxt, masks = _demos([3, 5], np.random.default_rng(0))
    np.testing.assert_allclose(demo_progress(obs, nxt, masks).numpy(), [0, 0.5, 1, 0, 0.25, 0.5, 0.75, 1])


def test_progress_model_is_reproducible_and_follows_the_demos():
    # Catches the caller's random state changing the model (calibration and training must get the same one),
    # or a model that has not learned the demos' progress.
    obs, nxt, masks = _demos([40] * 20, np.random.default_rng(0))
    torch.manual_seed(1)
    first = fit_progress_model("can", obs, nxt, masks, steps=300, seed=3)
    torch.manual_seed(2)
    second = fit_progress_model("can", obs, nxt, masks, steps=300, seed=3)
    with torch.no_grad():
        a, b = first(obs), second(obs)
    torch.testing.assert_close(a, b)
    assert spearmanr(a.numpy(), demo_progress(obs, nxt, masks).numpy()).statistic > 0.9
    assert not any(p.requires_grad for p in first.parameters())


def test_rank_trend_matches_spearman_and_is_zero_for_a_constant_window():
    # Catches a rank correlation that differs from Spearman's (ties included) or a NaN for a flat window.
    rng = np.random.default_rng(0)
    windows = np.round(rng.normal(size=(4, 25)), 1)
    expected = [spearmanr(np.arange(25), w).statistic for w in windows]
    np.testing.assert_allclose(rank_trend(windows), expected, rtol=1e-6)
    assert rank_trend(np.ones((1, 10)))[0] == 0.0


def test_gate_fires_on_a_drop_in_the_short_window_or_no_rise_over_the_long_one():
    # Catches either part of the rule firing before its window is full, the short part firing without a large
    # enough drop, or the long part missing a stall.
    rising_then_falling = [0.1, 0.2, 0.3, 0.4, 0.5, 0.45, 0.4, 0.35, 0.3]
    gate = SpearmanGate(5, -0.9, 0.05, 50, 0.0)
    assert [gate.step(p) for p in rising_then_falling] == [False] * 8 + [True]
    small_drop = SpearmanGate(5, -0.9, 0.5, 50, 0.0)
    assert not any(small_drop.step(p) for p in rising_then_falling)
    flat = SpearmanGate(5, -0.9, 0.05, 8, 0.0)
    noise = np.random.default_rng(1).normal(scale=1e-3, size=8) + 0.5
    noise[:4] += 0.002  # slightly falling: no rise over the long window
    fired = [flat.step(p) for p in np.sort(noise)[::-1]]
    assert fired[:7] == [False] * 7 and fired[7]
    flat.reset()
    assert not flat.step(0.5)
