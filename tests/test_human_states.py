"""Tests of the two ways to use human states without trusting human actions:
the actor's Q objective on human states, and inverse-dynamics BC."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from rlpd.agent import AgentConfig, RLPDAgent
from rlpd.data import Batch, TransitionBuffer
from rlpd.train import InverseDynamicsData

SMALL = AgentConfig(hidden_dims=(32, 32), num_qs=4, num_min_qs=2)
SMALL_HSTATE = dataclasses.replace(SMALL, actor_human_state_fraction=0.5)
SMALL_IDM = dataclasses.replace(
    SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="idm", idm_horizon=2, idm_hidden_dims=(32,)
)
SMALL_PROGRESS = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="progress")
SMALL_META_PROGRESS = dataclasses.replace(
    SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="meta", bc_progress=True, meta_hidden_dims=(16,)
)


def _closeness(observations):
    """A stand-in for PHASE's closeness: in (0, 1], highest at the origin."""
    return torch.exp(-observations.square().sum(-1))


def _good_closeness(observations):
    """A stand-in for closeness to D_good: highest at (2, 2, 2, 2, 2)."""
    return torch.exp(-(observations - 2.0).square().sum(-1))


def _progress_agent(config, demo_rows=1):
    return RLPDAgent(5, 2, config, torch.device("cpu"), closeness=_closeness,
                     good_closeness=_good_closeness, demo_rows=demo_rows)


def _buffer(num_rows=16, intervention=True, seed=0):
    buffer = TransitionBuffer(5, 2, num_rows, torch.device("cpu"))
    rng = np.random.default_rng(seed)
    for _ in range(num_rows):
        buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=intervention)
    return buffer.split(buffer.rows)


def test_actor_rl_weight_zero_trains_the_actor_on_bc_alone():
    # Catches the Q or entropy term still reaching the actor (the BC-only
    # control would then still be RL), or the option silently ignored.
    batch = _progress_batch()
    agent = RLPDAgent(5, 2, dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", actor_rl_weight=0.0),
                      torch.device("cpu"))
    params = [p for p in agent.actor.parameters()]

    def grads(pick):
        terms, _ = agent._actor_loss_terms(batch.observations, batch)
        return torch.autograd.grad(pick(terms), params, allow_unused=True, retain_graph=False)

    full = grads(lambda t: sum(t.values()))
    bc_only = grads(lambda t: t["bc"])
    for a, b in zip(full, bc_only):
        if a is None or b is None:
            assert a is None or torch.count_nonzero(a) == 0
            continue
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="actor_rl_weight"):
        RLPDAgent(5, 2, dataclasses.replace(SMALL, actor_rl_weight=0.0), torch.device("cpu"))


def test_discounted_returns_stop_at_the_episode_end():
    # Catches bootstrapping past a truncation, ignoring the terminal mask, or
    # an off-by-one in the backward sum.
    from rlpd.data import discounted_returns
    np.testing.assert_allclose(discounted_returns([0.0, 0.0, 1.0], [1.0, 1.0, 0.0], 0.5), [0.25, 0.5, 1.0])
    np.testing.assert_allclose(discounted_returns([1.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.5), [1.0, 0.0, 0.0])


def test_buffer_records_returns_without_moving_other_columns():
    # Catches the return column shifting bc (set_bc writing the return, or
    # split reading bc from the wrong column), or a buffer without returns
    # giving anything but NaN.
    buffer = TransitionBuffer(5, 2, 4, torch.device("cpu"), with_returns=True)
    for i in range(3):
        buffer.add(np.full(5, i), np.zeros(2), 0.0, 1.0, np.full(5, i + 1.0))
    buffer.set_bc([1])
    buffer.set_returns([0, 2], [0.5, 2.0])
    batch = buffer.split(buffer.rows[:3])
    torch.testing.assert_close(batch.bc, torch.tensor([0.0, 1.0, 0.0]))
    assert batch.returns[0] == 0.5 and batch.returns[2] == 2.0 and torch.isnan(batch.returns[1])
    torch.testing.assert_close(batch.next_observations[:, 0], torch.tensor([1.0, 2.0, 3.0]))
    plain = _progress_batch()
    assert torch.isnan(plain.returns).all()


def _sil_batch():
    """Rows: a demo, a robot move that beat expectations, one that fell short,
    a human action that beat them, one that fell short, and a robot move of an
    unfinished episode (unknown return)."""
    buffer = TransitionBuffer(5, 2, 6, torch.device("cpu"), with_returns=True)
    for i, human in enumerate([False, False, False, True, True, False]):
        buffer.add(np.full(5, 0.1 * i), np.full(2, 0.1), 0.0, 1.0, np.full(5, 0.1 * i), intervention=human)
    buffer.set_returns([0, 1, 2, 3, 4], [5.0, 5.0, -5.0, 5.0, -5.0])
    return buffer.split(buffer.rows)


@pytest.mark.parametrize("mode, expected", [("robot", [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
                                            ("all", [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]),
                                            ("inputs", [0.0, 1.0, 1.0, 1.0, 1.0, 1.0])])
def test_sil_clones_only_moves_that_beat_the_critic(mode, expected):
    # Catches robot moves still chosen by closeness progress, a return below
    # the critic's value (or an unknown one) passing, or "all" not filtering
    # human actions (and "robot" filtering them).
    agent = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, sil=mode))
    torch.testing.assert_close(agent.bc_weights(_sil_batch()), torch.tensor(expected), rtol=1e-5, atol=1e-6)
    # During the warm-up: every human action, and no robot move.
    warming = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, sil=mode, meta_warmup_steps=5))
    torch.testing.assert_close(warming.bc_weights(_sil_batch()), torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
                               rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="sil"):
        _progress_agent(dataclasses.replace(SMALL_PROGRESS, sil=mode))


def test_outcome_inputs_work_on_human_actions_only():
    # Catches the return inputs or the outcome allocator requiring robot
    # candidates: with bc_progress off, only human actions are cloned.
    config = dataclasses.replace(SMALL_META_PROGRESS, bc_progress=False, sil="inputs", allocator_objective="outcome")
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    batch = _sil_batch()
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0]), rtol=1e-5, atol=1e-6)
    assert torch.isfinite(agent._update_allocator_outcome(batch)["allocator_loss"])


def test_allocator_sees_the_collected_return_and_its_gap():
    # Catches the outcome inputs missing (the allocator could not tell rows
    # that turned out well from ones that did not) or NaN leaking into them.
    agent = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, sil="inputs"))
    with torch.no_grad():
        agent.allocator[-1].weight.normal_(0.0, 1.0)
    batch = _sil_batch()
    weights = agent._allocator_weights(batch)
    assert torch.isfinite(weights).all()
    flipped = batch._replace(returns=-batch.returns)
    assert not torch.allclose(weights, agent._allocator_weights(flipped))


def test_normalized_meta_weights_keep_a_fixed_budget():
    # Catches the budget not applied (the allocator could raise every weight)
    # or applied in a way that changes which rows it prefers.
    agent = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, sil="robot", bc_normalize_weights=True))
    with torch.no_grad():
        agent.allocator[-1].weight.normal_(0.0, 1.0)
    batch = _sil_batch()
    weights = agent.bc_weights(batch)
    eligible = weights > 0
    torch.testing.assert_close(weights.sum() / eligible.sum(), torch.tensor(1.0))
    raw = agent._eligible(batch) * agent._allocator_weights(batch).detach()
    torch.testing.assert_close(weights[eligible] / weights[eligible].sum(), raw[eligible] / raw[eligible].sum())


def test_direction_only_steps_give_no_credit_for_length():
    # Catches the direction-only step still passing gradient through its
    # length: scaling the loss (as larger BC weights do) must not pay.
    from rlpd.agent import _virtual_step
    w = torch.tensor([1.0, -2.0], requires_grad=True)
    scale = torch.tensor(3.0, requires_grad=True)
    target = torch.tensor([5.0, 5.0])
    for direction_only, credited in ((False, True), (True, False)):
        params = {"w": w}
        stepped = _virtual_step(params, scale * ((params["w"] - target) ** 2).sum(), 0.01, direction_only)
        objective = -((stepped["w"] - target) ** 2).sum()
        grad, = torch.autograd.grad(objective, scale)
        assert (abs(float(grad)) > 1e-4) == credited


GREEDY_FREE = dict(meta_unroll_steps=3, meta_inner_rl=True, meta_direction_only=True)


def _meta_objective(config, seed=0):
    torch.manual_seed(seed)
    agent = _progress_agent(dataclasses.replace(config, meta_lr=0.0))
    batch = _sil_batch()
    torch.manual_seed(seed + 1)
    return float(agent._update_meta(batch, batch, batch.observations)["meta_objective"])


def test_pessimistic_grading_and_the_unrolled_objective():
    # Catches the lower bound not applied (it must grade no higher than the
    # mean), the unroll or the RL term being ignored (the objective would not
    # change), or non-finite values from the unrolled steps.
    config = dataclasses.replace(SMALL_META_PROGRESS, sil="inputs")
    greedy = _meta_objective(config)
    assert _meta_objective(dataclasses.replace(config, meta_grade_lcb=1.0)) < greedy
    unrolled = _meta_objective(dataclasses.replace(config, **GREEDY_FREE))
    assert np.isfinite(unrolled) and abs(unrolled - greedy) > 1e-6
    with pytest.raises(ValueError, match="meta_unroll"):
        RLPDAgent(5, 2, dataclasses.replace(SMALL, meta_unroll_steps=2), torch.device("cpu"))


def test_checkpoint_restores_the_allocator_state_for_resuming():
    # Catches a resumed meta run restarting its warm-up (the allocator would
    # freeze again for 30k steps) or losing its optimizer, and old
    # checkpoints without that state failing to load.
    config = dataclasses.replace(SMALL_META_PROGRESS, sil="inputs", meta_warmup_steps=3)
    agent = _progress_agent(config)
    batch = _sil_batch()
    for _ in range(4):
        agent.update(_stacked(batch), batch)
    saved = agent.checkpoint()
    resumed = _progress_agent(config)
    resumed.restore_training_state(saved, updates_so_far=0)
    assert int(resumed.meta_updates) == int(agent.meta_updates) > 0
    assert resumed.allocator_optimizer.state_dict()["state"].keys() == agent.allocator_optimizer.state_dict()["state"].keys()
    torch.testing.assert_close(resumed.bc_weights(batch), agent.bc_weights(batch))
    old = {k: v for k, v in saved.items() if k not in ("allocator_optimizer", "meta_updates")}
    from_old = _progress_agent(config)
    from_old.restore_training_state(old, updates_so_far=7)
    assert int(from_old.meta_updates) == 7


OUTCOME = dataclasses.replace(SMALL_META_PROGRESS, sil="inputs", allocator_objective="outcome")


def _region(observations):
    """A stand-in for the distance to D_good, in epsilons."""
    return (observations - 2.0).norm(dim=-1)


def test_outcome_targets_follow_the_real_return_and_flag_unknown_ones():
    # Catches the target ignoring the collected return (a row that beat the
    # critic must get a higher target than one that fell short), unknown
    # returns leaking NaN, or the flag not marking them.
    agent = _progress_agent(dataclasses.replace(OUTCOME, progress_target="any"))
    batch = _sil_batch()
    target, known, gap = agent._outcome_targets(batch)
    assert torch.isfinite(target).all() and torch.isfinite(gap).all()
    assert known.tolist() == [True, True, True, True, True, False]
    assert target[1] > target[2] and target[3] > target[4]
    assert (target <= math.log(agent.config.bc_weight_max) + 1e-6).all()


def test_outcome_allocator_learns_to_weight_rows_that_beat_the_critic():
    # Catches the regression not training the allocator, or training it
    # toward the wrong rows: after some steps, rows whose returns beat the
    # critic must get more BC weight than rows that fell short.
    torch.manual_seed(0)
    agent = _progress_agent(dataclasses.replace(OUTCOME, progress_target="any", meta_lr=1e-2))
    batch = _sil_batch()
    for _ in range(200):
        info = agent._update_allocator_outcome(batch)
    weights = agent.bc_weights(batch)
    assert weights[1] > 2 * weights[2] and weights[3] > 2 * weights[4]
    assert torch.isfinite(info["allocator_loss"])
    with pytest.raises(ValueError, match="outcome"):
        _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, allocator_objective="outcome"))


def test_allocator_sees_proximity_to_d_good_directly(tmp_path):
    # Catches the D_good inputs missing (moving states nearer D_good would
    # not change the allocator's weights), the option training without a
    # distance to D_good to compute them from, or its checkpoints failing to
    # load for acting (from_checkpoint passes no region).
    config = dataclasses.replace(OUTCOME, allocator_dgood_input=True)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"), closeness=_closeness, good_closeness=_good_closeness,
                      demo_rows=1, region=_region)
    with torch.no_grad():
        agent.allocator[-1].weight.normal_(0.0, 1.0)
    batch = _sil_batch()
    shifted = batch._replace(observations=batch.observations + 1.0, next_observations=batch.next_observations + 1.0)
    assert not torch.allclose(agent._allocator_weights(batch), agent._allocator_weights(shifted))
    with pytest.raises(ValueError, match="region"):
        _progress_agent(config).update(_stacked(batch), batch)
    torch.save(agent.checkpoint(), tmp_path / "step.pt")
    loaded = RLPDAgent.from_checkpoint(str(tmp_path / "step.pt"), torch.device("cpu"))
    torch.testing.assert_close(loaded.allocator[-1].weight, agent.allocator[-1].weight)
    # Human actions only (no robot candidates) works too.
    human_only = RLPDAgent(5, 2, dataclasses.replace(config, bc_progress=False), torch.device("cpu"),
                           closeness=_closeness, good_closeness=_good_closeness, region=_region)
    assert torch.isfinite(human_only._update_allocator_outcome(batch)["allocator_loss"])


def test_progress_input_gives_closeness_changes_without_robot_candidates():
    # Catches the closeness-change inputs missing without bc_progress (moving
    # where the human's move led would not change the weights), robot moves
    # becoming BC candidates, or the option training without the closeness
    # functions it needs.
    config = dataclasses.replace(SMALL_META_PROGRESS, bc_progress=False, allocator_progress_input=True)
    agent = _progress_agent(config)
    batch = _progress_batch()
    torch.testing.assert_close(agent.bc_weights(batch), batch.interventions, rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        agent.allocator[-1].weight.normal_(0.0, 1.0)
    moved = batch._replace(next_observations=batch.next_observations + 1.0)
    assert not torch.allclose(agent._allocator_weights(batch), agent._allocator_weights(moved))
    with pytest.raises(ValueError, match="closeness"):
        RLPDAgent(5, 2, config, torch.device("cpu")).update(_stacked(batch), batch)
    with pytest.raises(ValueError, match="bc_progress"):
        _progress_agent(dataclasses.replace(config, bc_progress=True))


def _standings(observations):
    """A stand-in for the robot's local success rate, all-time and recent:
    highest on D_good's stand-in, and recently half of what it was."""
    past = torch.exp(-_region(observations))
    return past, 0.5 * past


def _stated_standings(observations):
    """A stand-in that reads the two rates off the observation's first two entries."""
    return observations[:, 0], observations[:, 1]


def _stacked(batch, copies=2):
    return Batch(*(field[None].expand(copies, *field.shape) for field in batch))


def _takeover_batch():
    """Rows: a robot move; a two-action takeover (rows 1-2) that began far
    from D_good's stand-in (_region is 0 at (2, 2, 2, 2, 2)) and handed back
    on it, in an episode that went on to succeed; a two-action takeover
    (rows 3-4) that began on it and handed back far away, in an episode that
    failed; and a human action whose takeover and episode are still running."""
    buffer = TransitionBuffer(5, 2, 6, torch.device("cpu"), with_returns=True, with_takeovers=True)
    for i, human in enumerate([False, True, True, True, True, True]):
        buffer.add(np.full(5, 0.1 * i), np.full(2, 0.1 * i), 0.0, 1.0, np.full(5, 0.1 * i), intervention=human)
    buffer.set_returns([0, 1, 2, 3, 4], [5.0, 5.0, 6.0, 0.0, 0.0])
    far, near = np.zeros(5), np.full(5, 2.0)
    buffer.set_takeover([1, 2], far, near)
    buffer.set_takeover([3, 4], near, far)
    return buffer.split(buffer.rows)


TAKEOVER_OUTCOME = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="takeover_outcome")
REFERENCE_ADVANTAGE = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="reference_advantage")
SUCCESS_ONLY = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="success")


def _reference_q(observations, actions):
    """A stand-in reference critic: the higher the first action entry, the better."""
    return actions[:, 0]


def test_reference_advantage_clones_what_beats_the_current_policy():
    # Catches the live oracle judging against anything but the policy's
    # current mean action (the kept set must change when the policy does),
    # cloning robot moves, or running without its reference critic.
    agent = RLPDAgent(5, 2, REFERENCE_ADVANTAGE, torch.device("cpu"), reference_q=_reference_q)
    batch = _takeover_batch()  # human actions 0.1, 0.2, 0.3, 0.4, 0.5 on rows 1-5; row 0 is the robot's
    with torch.no_grad():
        for parameter in agent.actor.mean.parameters():
            parameter.zero_()
        agent.actor.mean.bias[0] = math.atanh(0.25)  # the policy's mean action: 0.25 in every state
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
    with torch.no_grad():
        agent.actor.mean.bias[0] = math.atanh(0.45)  # the learner improved: fewer human actions beat it
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    info = agent.update(_stacked(batch), batch)
    assert all(torch.isfinite(v) for v in info.values())
    with pytest.raises(ValueError, match="reference_q"):
        RLPDAgent(5, 2, REFERENCE_ADVANTAGE, torch.device("cpu")).update(_stacked(batch), batch)
TAKEOVER_INPUTS = dataclasses.replace(
    SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="meta", meta_hidden_dims=(16,), allocator_inputs="takeover"
)


@pytest.mark.parametrize("signals", [("success",), ("progress",), ("standing",), ("success", "progress")])
def test_takeover_outcome_weighs_takeovers_by_how_they_turned_out(signals):
    # Catches a signal ignored or read with the wrong sign (the takeover that
    # led to success and ended nearer D_good must be cloned more), rows of one
    # takeover weighted differently, robot moves cloned, or rows of a running
    # episode scored. Each signal is +1 / -1 standard deviations on the two
    # takeovers, so the weights are e^k and e^-k with k signals.
    agent = RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_OUTCOME, takeover_outcome_signals=signals),
                      torch.device("cpu"), region=_region, standings=_standings)
    weights = agent.bc_weights(_takeover_batch())
    expected = math.exp(len(signals))
    torch.testing.assert_close(
        weights, torch.tensor([0.0, expected, expected, 1 / expected, 1 / expected, 1.0]), rtol=1e-4, atol=1e-6
    )


def test_takeover_outcome_budget_and_its_requirements():
    # Catches the budget not applied or changing which takeover is preferred,
    # the progress signal used without a distance to D_good (it would raise
    # deep in the update, or score garbage), or an unknown signal accepted.
    batch = _takeover_batch()
    budget = RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_OUTCOME, bc_normalize_weights=True),
                       torch.device("cpu"), region=_region)
    weights = budget.bc_weights(batch)
    torch.testing.assert_close(weights[1:].mean(), torch.tensor(1.0))
    assert weights[0] == 0 and weights[1] > weights[5] > weights[3]
    info = budget.update(_stacked(batch), batch)
    assert all(torch.isfinite(v) for v in info.values())
    # 4 of the 5 human rows are scored, half of them in the episode that succeeded.
    torch.testing.assert_close(info["takeover_scored_fraction"], torch.tensor(0.8))
    torch.testing.assert_close(info["takeover_success_fraction"], torch.tensor(0.5))
    with pytest.raises(ValueError, match="region"):
        RLPDAgent(5, 2, TAKEOVER_OUTCOME, torch.device("cpu")).update(_stacked(batch), batch)
    with pytest.raises(ValueError, match="standings"):
        RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_OUTCOME, takeover_outcome_signals=("standing",)),
                  torch.device("cpu")).update(_stacked(batch), batch)


def _need_batch():
    """Rows, with the robot's (all-time, recent) success rate at each state:
    a human action where it still fails (0.2, 0.1), one where it now succeeds
    (0.9, 0.9), a robot action from an unaided success where it has since got
    worse (0.8, 0.3), one where it has got better (0.4, 0.7), and a robot
    action that is not from an unaided success, where it has got worse."""
    buffer = TransitionBuffer(5, 2, 5, torch.device("cpu"))
    rates = [(0.2, 0.1), (0.9, 0.9), (0.8, 0.3), (0.4, 0.7), (0.8, 0.3)]
    for (past, recent), human in zip(rates, [True, True, False, False, False]):
        observation = np.array([past, recent, 0.0, 0.0, 0.0])
        buffer.add(observation, np.zeros(2), 0.0, 1.0, observation, intervention=human)
    buffer.set_bc([2, 3])
    return buffer.split(buffer.rows)


def test_cloning_by_need_fades_where_the_robot_succeeds_and_recalls_its_own_past_where_it_got_worse():
    # Catches need read from the all-time rate (cloning would never return
    # after a regression), a human action where the robot succeeds still
    # cloned in full, recall of robot actions that were not unaided successes
    # or where it has not got worse, recall without recall_weight, or the
    # matched-amount control rescaling the recalled rows.
    need = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="need")
    device = torch.device("cpu")
    weights = RLPDAgent(5, 2, need, device, standings=_stated_standings).bc_weights(_need_batch())
    np.testing.assert_allclose(weights.numpy(), [0.9, 0.1, 0.0, 0.0, 0.0], atol=1e-6)
    recalling = dataclasses.replace(need, recall_weight=2.0)
    half = lambda observations: torch.full((len(observations),), math.log(2.0))  # recall factor 0.5 everywhere
    weights = RLPDAgent(5, 2, recalling, device, standings=_stated_standings, recent_failures=half).bc_weights(_need_batch())
    np.testing.assert_allclose(weights.numpy(), [0.9, 0.1, 1.0, 1.0, 0.0], atol=1e-6)
    matched = dataclasses.replace(recalling, bc_normalize_weights=True)
    weights = RLPDAgent(5, 2, matched, device, standings=_stated_standings, recent_failures=half).bc_weights(_need_batch())
    np.testing.assert_allclose(weights.numpy(), [1.8, 0.2, 1.0, 1.0, 0.0], atol=1e-6)


def test_recall_clones_the_robots_own_successes_where_it_has_recently_failed():
    # Catches recall of robot steps that were not unaided successes, recall
    # where it has not failed lately, a weight that does not saturate, human
    # steps losing weight under "recall", or recall leaking into "need"
    # without recall_weight.
    failures = lambda observations: observations[:, 2]  # stated in the third entry
    buffer = TransitionBuffer(5, 2, 4, torch.device("cpu"))
    for human, failed_nearby in [(True, 0.0), (False, 0.0), (False, math.log(2.0)), (False, 50.0)]:
        observation = np.array([0.5, 0.5, failed_nearby, 0.0, 0.0])
        buffer.add(observation, np.zeros(2), 0.0, 1.0, observation, intervention=human)
    buffer.set_bc([1, 2])  # the fourth row is a robot step that was not an unaided success
    batch = buffer.split(buffer.rows)
    recall = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="recall", recall_weight=2.0)
    agent = RLPDAgent(5, 2, recall, torch.device("cpu"), recent_failures=failures)
    np.testing.assert_allclose(agent.bc_weights(batch).numpy(), [1.0, 0.0, 1.0, 0.0], atol=1e-6)
    buffer.set_bc([3])
    np.testing.assert_allclose(agent.bc_weights(buffer.split(buffer.rows)).numpy(), [1.0, 0.0, 1.0, 2.0], atol=1e-6)
    with pytest.raises(ValueError, match="recent_failures"):
        RLPDAgent(5, 2, recall, torch.device("cpu")).update(_stacked(batch), batch)


def test_cloning_by_need_requires_the_robots_record_and_recall_requires_cloning_by_need():
    need = dataclasses.replace(SMALL, bc_weight=1.0, bc_loss="mse", bc_weighting="need")
    batch = _need_batch()
    with pytest.raises(ValueError, match="standings"):
        RLPDAgent(5, 2, need, torch.device("cpu")).update(_stacked(batch), batch)
    with pytest.raises(ValueError, match="recall_weight"):
        RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_OUTCOME, recall_weight=1.0), torch.device("cpu"))
    with pytest.raises(ValueError, match="takeover_outcome_signals"):
        RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_OUTCOME, takeover_outcome_signals=("return",)),
                  torch.device("cpu"))


def test_success_weighting_clones_only_human_actions_of_episodes_that_succeeded():
    # Catches cloning the takeovers of failed or still-running episodes (most
    # human steps on Can), or robot moves of an episode that succeeded.
    agent = RLPDAgent(5, 2, SUCCESS_ONLY, torch.device("cpu"))
    batch = _takeover_batch()  # row 0 robot (succeeded); 1-2 human, succeeded; 3-4 human, failed; 5 human, running
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    info = agent.update(_stacked(batch), batch)
    assert all(torch.isfinite(v) for v in info.values())
    torch.testing.assert_close(info["bc_mean_weight"], torch.tensor(0.4))  # 2 of the 5 human rows


RETURN_FLOOR = dataclasses.replace(SMALL, critic_return_floor=1.0)


def test_return_floor_penalises_critics_below_the_return_a_human_action_led_to():
    # Catches the floor applied to robot moves, to failed or still-running
    # episodes (their return 0 or NaN would pull Q toward 0 or poison the
    # loss), a penalty for valuing an action above its return, or a floor
    # that does not raise the critic.
    torch.manual_seed(0)
    agent = RLPDAgent(5, 2, RETURN_FLOOR, torch.device("cpu"))
    torch.manual_seed(0)
    plain = RLPDAgent(5, 2, SMALL, torch.device("cpu"))
    batch = _takeover_batch()  # row 0 robot (succeeded); 1-2 human, returns 5 and 6; 3-4 human, failed; 5 human, running
    with torch.no_grad():
        qs = agent.critic(batch.observations, batch.actions)  # about 0 at first: below both returns
        shortfall = torch.relu(torch.tensor([5.0, 6.0]) - qs[:, 1:3])
        expected = (shortfall ** 2).sum() / qs.numel()
    info = agent._update_critic(batch)
    torch.testing.assert_close(info["critic_floor_loss"], expected)
    torch.testing.assert_close(info["critic_floor_fraction"], torch.tensor(2 / 6))
    for _ in range(200):
        agent._update_critic(batch)
        plain._update_critic(batch)
    with torch.no_grad():
        floored = agent.critic(batch.observations, batch.actions).mean(dim=0)
        unfloored = plain.critic(batch.observations, batch.actions).mean(dim=0)
    assert (floored[1:3] > unfloored[1:3] + 1.0).all()  # raised toward 5 and 6
    assert torch.isfinite(floored).all()
    # Above its return nothing pushes an action down: the loss is one-sided.
    lower_returns = batch._replace(returns=torch.tensor([5.0, 0.5, 0.5, 0.0, 0.0, float("nan")]))
    assert agent._update_critic(lower_returns)["critic_floor_loss"] == 0
    with pytest.raises(ValueError):
        RLPDAgent(5, 2, dataclasses.replace(RETURN_FLOOR, bonus=0.5), torch.device("cpu"))
    with pytest.raises(ValueError):
        RLPDAgent(5, 2, dataclasses.replace(SMALL, critic_return_floor=-1.0), torch.device("cpu"))


def test_takeover_inputs_give_each_takeover_one_weight():
    # Catches per-row information reaching the takeover-level allocator (the
    # rows of a takeover have different states and actions but must share a
    # weight), takeovers not told apart, rows of an unfinished takeover
    # cloned, the meta step not training it, or per-row extras accepted.
    agent = RLPDAgent(5, 2, TAKEOVER_INPUTS, torch.device("cpu"))
    with torch.no_grad():
        agent.allocator[-1].weight.normal_(0.0, 1.0)
    batch = _takeover_batch()
    weights = agent.bc_weights(batch)
    assert weights[0] == 0 and weights[5] == 0
    assert weights[1] == weights[2] and weights[3] == weights[4]
    assert not torch.isclose(weights[1], weights[3])
    before = agent.allocator[-1].weight.detach().clone()
    info = agent.update(_stacked(batch), batch)
    assert all(torch.isfinite(v) for v in info.values())
    assert not torch.equal(before, agent.allocator[-1].weight)
    for extra in (dict(allocator_dgood_input=True), dict(sil="inputs"), dict(allocator_objective="outcome")):
        with pytest.raises(ValueError, match="takeover"):
            RLPDAgent(5, 2, dataclasses.replace(TAKEOVER_INPUTS, **extra), torch.device("cpu"))


# Second-critic shaping whose allocator also gets the outcome, D_good and
# closeness-change inputs, on human actions only.
SHAPING_ALL_INPUTS = dataclasses.replace(
    SMALL_META_PROGRESS, bc_progress=False, meta_shaping=True, task_critic_num_qs=2, sil="inputs",
    allocator_dgood_input=True, allocator_progress_input=True,
)


def _shaping_agent(config, device=torch.device("cpu")):
    # _closeness stands in for PHASE's potential too: both are in (0, 1].
    return RLPDAgent(5, 2, config, device, potential=_closeness, closeness=_closeness,
                     good_closeness=_good_closeness, region=_region)


def test_return_gaps_use_the_task_critic_under_learned_shaping():
    # Catches the gap input comparing the task-only return with the shaped
    # critic, whose values learned shaping shifts by c(s) Phi(s): inflating
    # that critic must leave the gaps alone, and raising the task critic's
    # values must lower them by as much.
    agent = _shaping_agent(SHAPING_ALL_INPUTS)
    batch = _sil_batch()
    before = agent._sil_gaps(batch)
    with torch.no_grad():
        for member in agent.critic.critics:
            member[-1].bias.add_(100.0)
    torch.testing.assert_close(agent._sil_gaps(batch), before, equal_nan=True)
    with torch.no_grad():
        for member in agent.task_critic.critics:
            member[-1].bias.add_(1.0)
    torch.testing.assert_close(agent._sil_gaps(batch), before - 1.0, equal_nan=True)


def test_learned_shaping_with_all_allocator_inputs_updates():
    # Catches the combination (shaping network, task critic, and the return,
    # D_good and closeness-change inputs) failing to build or train: a wrong
    # allocator width, or an input missing on the meta step.
    agent = _shaping_agent(SHAPING_ALL_INPUTS)
    batch = _sil_batch()
    info = agent.update(_stacked(batch), batch)
    assert {"meta_objective", "shaping_scale_mean"} <= set(info)
    assert all(torch.isfinite(v) for v in info.values())


def test_actor_terms_weigh_states_and_ignore_empty_human_slots():
    # Catches empty human slots (all-zero rows sampled before the first
    # takeover) entering the actor's Q term, which would train the policy on
    # a state that never occurs.
    agent = RLPDAgent(5, 2, SMALL, torch.device("cpu"))
    observations = torch.randn(4, 5)
    torch.manual_seed(0)
    weighted, _ = agent._actor_loss_terms(observations, None, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    torch.manual_seed(0)
    actions, _ = agent.actor.sample(observations)
    q = agent.critic(observations, actions).mean(0)
    torch.testing.assert_close(weighted["q"], -q[:2].mean())


def test_human_state_fraction_needs_human_states_and_runs():
    # Catches the option silently training on the minibatch alone.
    agent = RLPDAgent(5, 2, SMALL_HSTATE, torch.device("cpu"))
    batch = _buffer()
    with pytest.raises(ValueError, match="human_batch"):
        agent.update(_stacked(batch))
    info = agent.update(_stacked(batch), human_batch=_buffer(seed=1))
    assert all(torch.isfinite(v) for v in info.values())


def test_idm_bc_clones_the_models_action_or_the_humans_in_the_control():
    # Catches the inverse-dynamics arm cloning the human's action (no
    # different from plain BC) or the control cloning the model's.
    goals = _buffer()
    for idm_targets in (True, False):
        agent = RLPDAgent(5, 2, dataclasses.replace(SMALL_IDM, idm_targets=idm_targets), torch.device("cpu"))
        with torch.no_grad():
            agent.idm[-2].weight.zero_()
            agent.idm[-2].bias.fill_(0.5)  # the model's action: tanh(0.5) everywhere
        mean, _ = agent.actor(goals.observations)
        targets = torch.full_like(mean, float(np.tanh(0.5))) if idm_targets else goals.actions
        expected = ((torch.tanh(mean) - targets) ** 2).sum(-1).mean()
        terms, _ = agent._actor_loss_terms(goals.observations, goals)
        torch.testing.assert_close(terms["bc"], expected)


def test_inverse_dynamics_model_learns_from_windows():
    # Catches the model's regression not training (e.g. a detached target or
    # the wrong inputs): on windows where a_t = clip(s_{t+k} - s_t), its loss falls.
    agent = RLPDAgent(5, 2, dataclasses.replace(SMALL_IDM, idm_lr=1e-2), torch.device("cpu"))
    buffer = TransitionBuffer(5, 2, 256, torch.device("cpu"))
    rng = np.random.default_rng(0)
    for _ in range(256):
        s, g = rng.normal(size=5), rng.normal(size=5)
        buffer.add(s, np.clip(g[:2] - s[:2], -1, 1), 0.0, 1.0, g, intervention=True)
    windows = buffer.split(buffer.rows)
    first = agent._update_idm(windows)["idm_loss"]
    for _ in range(200):
        last = agent._update_idm(windows)["idm_loss"]
    assert last < 0.3 * first


def test_windows_and_goals_follow_the_trajectory():
    # Catches windows that span a takeover or an episode end, or goals that
    # look past the handback: with k = 2, robot steps r0 r1 r2, a takeover of
    # 3 steps (states h0..h3), and robot step r3.
    data = InverseDynamicsData(2, 1, 1, 32, torch.device("cpu"))
    state = lambda x: np.array([float(x)])
    trajectory = [(0, False), (1, False), (2, False), (10, True), (11, True), (12, True), (13, False), (14, False)]
    for (s, human), (next_s, _) in zip(trajectory, trajectory[1:] + [(15, False)]):
        data.step(state(s), np.array([0.0]), state(next_s), human)
    data.end_episode()
    windows = data.windows.split(data.windows.rows[: len(data.windows)])
    goals = data.goals.split(data.goals.rows[: len(data.goals)])
    # Robot windows of two robot steps each: 0 -> 2, then 1 -> 10 (the robot's
    # steps from 1 and 2 end where the human takes over), none during the
    # takeover, and 13 -> 15 after the handback.
    assert windows.observations.flatten().tolist() == [0.0, 1.0, 13.0]
    assert windows.next_observations.flatten().tolist() == [2.0, 10.0, 15.0]
    # Human steps at states 10, 11, 12 (s_0..s_3 = 10..13): goals 12, 13, 13.
    assert goals.observations.flatten().tolist() == [10.0, 11.0, 12.0]
    assert goals.next_observations.flatten().tolist() == [12.0, 13.0, 13.0]



def _progress_batch():
    """Rows: a demo, a robot step toward the origin, a robot step away, a
    human step toward the origin, a robot step that barely moves."""
    near, far = torch.zeros(5), torch.full((5,), 2.0)
    observations = torch.stack([far, far, near, far, far])
    next_observations = torch.stack([near, near, far, near, far + 1e-3])
    buffer = TransitionBuffer(5, 2, 5, torch.device("cpu"))
    for i, human in enumerate([False, False, False, True, False]):
        buffer.add(observations[i], np.full(2, 0.1 * i), 0.0, 1.0, next_observations[i], intervention=human)
    return buffer.split(buffer.rows)


def test_progress_clones_only_the_robots_own_moves_toward_human_states():
    # Catches progress BC cloning demo rows, human actions, or moves away
    # from (or barely toward) the human-visited states.
    agent = _progress_agent(SMALL_PROGRESS)
    torch.testing.assert_close(agent.bc_weights(_progress_batch()), torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]))


def test_progress_with_bc_labels_also_clones_the_labeled_human_actions():
    # Catches the combined mode dropping the robot's progress moves or the
    # labeled human actions, cloning a human action PHASE did not label, or
    # the option accepted without progress weighting (it would do nothing).
    batch = _progress_batch()
    labeled = batch._replace(bc=batch.interventions)  # as under label_rule="all"
    agent = _progress_agent(dataclasses.replace(SMALL_PROGRESS, progress_with_bc_labels=True))
    torch.testing.assert_close(agent.bc_weights(labeled), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]))
    info = agent.update(_stacked(labeled), labeled)
    torch.testing.assert_close(info["robot_bc_share"], torch.tensor(0.5))
    with pytest.raises(ValueError, match="progress_with_bc_labels"):
        RLPDAgent(5, 2, dataclasses.replace(SMALL, bc_weight=1.0, progress_with_bc_labels=True), torch.device("cpu"))


def test_progress_target_picks_which_moves_count():
    # Catches the target choice being ignored: toward D_good (2, ..., 2),
    # the move from the origin out to 2 is progress and the moves to the
    # origin are not; "either" counts both kinds.
    batch = _progress_batch()
    good = _progress_agent(dataclasses.replace(SMALL_PROGRESS, progress_target="good"))
    torch.testing.assert_close(good.bc_weights(batch), torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]))
    either = _progress_agent(dataclasses.replace(SMALL_PROGRESS, progress_target="either"))
    torch.testing.assert_close(either.bc_weights(batch), torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0]))


def test_any_target_lets_the_allocator_weigh_every_robot_move():
    # Catches "any" still filtering by progress (the barely-moving robot row
    # must be a candidate too), cloning demo rows, or being allowed with
    # fixed weighting, where it would clone every robot move.
    agent = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, progress_target="any"))
    torch.testing.assert_close(agent.bc_weights(_progress_batch()), torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]),
                               rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="any"):
        _progress_agent(dataclasses.replace(SMALL_PROGRESS, progress_target="any"))


def test_meta_progress_lets_the_allocator_weigh_human_and_robot_rows():
    # Catches the allocator ignoring progress-making robot actions, or
    # starting away from uniform weights on them.
    agent = _progress_agent(SMALL_META_PROGRESS)
    weights = agent.bc_weights(_progress_batch())
    torch.testing.assert_close(weights, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]), rtol=1e-5, atol=1e-6)


def test_meta_warmup_clones_no_robot_moves_until_it_ends():
    # Catches the frozen allocator cloning every robot move that counts as
    # progress during the warm-up (including drifts toward stuck spots).
    agent = _progress_agent(dataclasses.replace(SMALL_META_PROGRESS, meta_warmup_steps=3))
    batch = _progress_batch()
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]), rtol=1e-5, atol=1e-6)
    agent.meta_updates.fill_(3)
    torch.testing.assert_close(agent.bc_weights(batch), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("config", [SMALL_PROGRESS, SMALL_META_PROGRESS], ids=["progress", "meta_progress"])
def test_progress_updates_need_closeness_and_run(config):
    # Catches the progress arms silently training without their signal.
    batch = _progress_batch()
    with pytest.raises(ValueError, match="closeness"):
        RLPDAgent(5, 2, config, torch.device("cpu")).update(_stacked(batch), batch)
    agent = _progress_agent(config)
    info = agent.update(_stacked(batch), batch)
    assert all(torch.isfinite(v) for v in info.values())

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "config", [SMALL_HSTATE, SMALL_IDM, SMALL_PROGRESS, SMALL_META_PROGRESS,
               dataclasses.replace(SMALL_META_PROGRESS, sil="all", bc_normalize_weights=True),
               dataclasses.replace(SMALL_META_PROGRESS, sil="inputs", bc_normalize_weights=True, meta_grade_lcb=1.0,
                                   **GREEDY_FREE),
               dataclasses.replace(OUTCOME, allocator_dgood_input=True), SHAPING_ALL_INPUTS,
               TAKEOVER_INPUTS, TAKEOVER_OUTCOME, dataclasses.replace(SMALL_PROGRESS, progress_with_bc_labels=True),
               REFERENCE_ADVANTAGE, SUCCESS_ONLY, RETURN_FLOOR],
    ids=["human_states", "idm", "progress", "meta_progress", "sil_budget", "robust_objective", "outcome_dgood",
         "shaping_all_inputs", "takeover_inputs", "takeover_outcome", "progress_labels", "reference_advantage",
         "success_only", "return_floor"],
)
def test_new_update_paths_replay_in_a_cuda_graph(config):
    # Catches the human-state actor or the inverse-dynamics update failing to
    # record (host reads, changing shapes) or replays that do not update.
    from rlpd.agent import capture_cuda_graph
    from rlpd.data import sample_mixed

    device = torch.device("cuda")
    takeovers = config.allocator_inputs == "takeover" or config.bc_weighting == "takeover_outcome"
    with_returns = (config.sil != "off" or takeovers or config.bc_weighting == "success"
                    or config.critic_return_floor > 0)
    online = TransitionBuffer(5, 2, 64, device, with_returns=with_returns, with_takeovers=takeovers)
    rng = np.random.default_rng(0)
    for i in range(64):
        online.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=i % 2 == 0)
    if with_returns:
        online.set_returns(list(range(48)), rng.normal(size=48))
    if takeovers:
        for row in range(0, 48, 2):  # the human rows, as one-action takeovers
            online.set_takeover([row], rng.normal(size=5), rng.normal(size=5))
    gains = config.bc_weighting == "progress" or config.bc_progress or config.allocator_progress_input
    closeness = _closeness if gains or config.allocator_dgood_input else None
    good = _good_closeness if closeness is not None else None
    region = _region if config.allocator_dgood_input or config.bc_weighting == "takeover_outcome" else None
    potential = _closeness if config.meta_shaping else None
    reference_q = _reference_q if config.bc_weighting == "reference_advantage" else None
    agent = RLPDAgent(5, 2, config, device, closeness=closeness, good_closeness=good, region=region,
                      potential=potential, reference_q=reference_q)

    def step():
        rows = online.split(online.sample_rows((16,)))
        return agent.update(sample_mixed(None, online, 0, 16, num_minibatches=2), rows, rows, rows)

    before = agent.actor.mean.weight.detach().clone()
    replay = capture_cuda_graph(step, num_warmup=3)
    after_warmup = agent.actor.mean.weight.detach().clone()
    for _ in range(3):
        info = replay()
    torch.cuda.synchronize()
    assert not torch.equal(before, after_warmup)
    assert not torch.equal(after_warmup, agent.actor.mean.weight)
    assert all(torch.isfinite(v) for v in info.values())
