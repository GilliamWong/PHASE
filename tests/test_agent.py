"""Checks the RLPD agent's math, its Q-OIL options and its CUDA-graph update."""

import copy
import dataclasses

import numpy as np
import pytest
import torch
from scipy.stats import norm

from rlpd.agent import Actor, AgentConfig, EnsembleCritic, RLPDAgent, capture_cuda_graph
from rlpd.data import TransitionBuffer, sample_mixed

SMALL = AgentConfig(hidden_dims=(32, 32), num_qs=4, num_min_qs=2)
SMALL_QOIL = AgentConfig(
    hidden_dims=(32, 32), num_qs=4, num_min_qs=2, bonus=0.5, optimistic_critic=True, bc_weight=0.1
)
SMALL_AW = AgentConfig(
    hidden_dims=(32, 32), num_qs=4, num_min_qs=2, bc_weight=1.0, bc_loss="mse", bc_weighting="advantage"
)
SMALL_META = AgentConfig(
    hidden_dims=(32, 32), num_qs=4, num_min_qs=2, bc_weight=1.0, bc_loss="mse", bc_weighting="meta",
    meta_hidden_dims=(16,),
)
SMALL_META_SHAPING = dataclasses.replace(SMALL_META, meta_shaping=True)


def _potential(observations):
    """A stand-in for PHASE's kernel potential: in (0, 1], highest at 0."""
    return torch.exp(-0.1 * observations.square().sum(-1))


def test_log_prob_matches_change_of_variables_reference():
    # Catches a wrong Jacobian term or Gaussian density in the entropy terms.
    torch.manual_seed(0)
    actor = Actor(obs_dim=5, action_dim=3, hidden_dims=(16,)).double()
    observations = torch.randn(4, 5, dtype=torch.float64)

    with torch.no_grad():
        mean, std = actor(observations)
        actions, log_probs = actor.sample(observations)

        given_log_probs = actor.log_prob(observations, actions, eps=1e-5)

    a = actions.numpy()
    expected = norm.logpdf(np.arctanh(a), mean.numpy(), std.numpy()).sum(-1)
    expected -= np.log1p(-(a**2)).sum(-1)
    np.testing.assert_allclose(log_probs.numpy(), expected, rtol=1e-6)
    # The BC term's density of given actions, where log_prob does not clamp.
    unclamped = (np.abs(a) < 1 - 1e-5).all(-1)
    assert unclamped.sum() >= 2
    np.testing.assert_allclose(given_log_probs.numpy()[unclamped], expected[unclamped], rtol=1e-6)


def test_log_prob_stays_finite_for_saturated_actions():
    # tanh(10) rounds to 1.0 in float32; an arctanh-based log_prob would be inf.
    actor = Actor(obs_dim=2, action_dim=2, hidden_dims=(8,))
    with torch.no_grad():
        actor.mean.weight.zero_()
        actor.mean.bias.fill_(10.0)
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(np.log(0.1))
        actions, log_probs = actor.sample(torch.randn(4, 2))
    assert (actions.abs() == 1).all() and torch.isfinite(log_probs).all()


def _buffer(obs_dim, action_dim, num_rows, masks, seed=0):
    rng = np.random.default_rng(seed)
    buffer = TransitionBuffer(obs_dim, action_dim, num_rows, torch.device("cpu"))
    buffer.add_many(
        rng.normal(size=(num_rows, obs_dim)),
        rng.uniform(-1, 1, (num_rows, action_dim)),
        rng.normal(size=num_rows),
        np.full(num_rows, masks),
        rng.normal(size=(num_rows, obs_dim)),
    )
    return buffer


def _repeated_row_buffer(obs_dim, action_dim, num_rows, device, intervention):
    """num_rows copies of one random transition with mask 0 (terminal); an
    intervention buffer is Q-OIL's D_int, whose rows are all cloned."""
    rng = np.random.default_rng(0)
    obs, next_obs = rng.normal(size=obs_dim), rng.normal(size=obs_dim)
    action = rng.uniform(-1, 1, action_dim)
    buffer = TransitionBuffer(obs_dim, action_dim, num_rows, device)
    for _ in range(num_rows):
        buffer.add(obs, action, 1.0, 0.0, next_obs, intervention=intervention, bc=intervention)
    return buffer


@pytest.mark.parametrize("config", [SMALL, SMALL_QOIL], ids=["rlpd", "qoil"])
def test_update_runs_and_is_finite(config):
    buffer = _buffer(5, 2, 64, masks=1.0)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    interventions = _repeated_row_buffer(5, 2, 16, torch.device("cpu"), intervention=True)

    info = agent.update(
        sample_mixed(None, buffer, 0, 16, num_minibatches=3),
        interventions.split(interventions.sample_rows((16,))),
    )

    assert all(torch.isfinite(v) for v in info.values())
    action = agent.act(np.zeros(5, np.float32))
    assert action.shape == (2,) and np.all(np.abs(action) <= 1)


@pytest.mark.parametrize("layer_norm", [True, False])
def test_batched_critic_matches_running_members_one_by_one(layer_norm):
    # Catches the batched forward mixing up members or layers (e.g. one
    # member's weights applied to another's activations, or LayerNorm's
    # affine parameters dropped), in the Q-values or in the gradients that
    # train each member and the actor.
    torch.manual_seed(0)
    critic = EnsembleCritic(5, 2, (64, 64), num_qs=4, layer_norm=layer_norm)
    for p in critic.parameters():  # LayerNorm starts at the identity; move it
        p.data.add_(0.1 * torch.randn_like(p))
    obs = torch.randn(32, 5)
    actions = torch.randn(32, 2, requires_grad=True)

    batched_q = critic(obs, actions)
    batched_q.square().sum().backward()
    batched_grads = [p.grad.clone() for p in critic.parameters()]
    batched_action_grad = actions.grad.clone()
    critic.zero_grad()
    actions.grad = None
    x = torch.cat([obs, actions], dim=-1)
    serial_q = torch.stack([member(x) for member in critic.critics]).squeeze(-1)
    serial_q.square().sum().backward()

    torch.testing.assert_close(batched_q, serial_q)
    torch.testing.assert_close(batched_action_grad, actions.grad)
    for batched_grad, p in zip(batched_grads, critic.parameters()):
        torch.testing.assert_close(batched_grad, p.grad)
    members = torch.tensor([2, 0])
    torch.testing.assert_close(critic(obs, actions, members), serial_q[members])


def test_checkpoints_saving_the_removed_streams_option_still_load(tmp_path):
    # Catches evaluate_checkpoints failing on every run saved while
    # AgentConfig had critic_parallel_streams (2026-11 to 2026-12).
    agent = RLPDAgent(5, 2, SMALL, torch.device("cpu"))
    checkpoint = agent.checkpoint()
    checkpoint["config"]["critic_parallel_streams"] = False
    torch.save(checkpoint, tmp_path / "step.pt")
    loaded = RLPDAgent.from_checkpoint(str(tmp_path / "step.pt"), torch.device("cpu"))
    obs = torch.randn(3, 5)
    torch.testing.assert_close(loaded.actor(obs)[0], agent.actor(obs)[0])


def test_decoupling_keeps_the_bonus_out_of_earlier_states():
    # Catches the optimistic critic bootstrapping from itself (or the bonus
    # reaching the task critic), which would let the bonus propagate back
    # from intervention states: Q-OIL's central design choice. Also checks
    # that the no-decoupling ablation does propagate it.
    # Chain s0 -> s1 -> end, reward 0; only the step from s1 is an
    # intervention. Decoupled, Q_opt(s0) stays at Q_TD(s0) = 0; coupled,
    # Q(s0) learns discount * bonus.
    s0, s1, action = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros(1)
    buffer = TransitionBuffer(2, 1, 2, torch.device("cpu"))
    buffer.add(s0, action, 0.0, 1.0, s1, intervention=False)
    buffer.add(s1, action, 0.0, 0.0, s1, intervention=True)
    bonus, discount = 5.0, 0.99
    s0_and_s1 = torch.tensor(np.stack([s0, s1]), dtype=torch.float32)
    actions = torch.zeros(2, 1)

    results = {}
    for decoupled in (True, False):
        torch.manual_seed(0)
        config = AgentConfig(
            hidden_dims=(32, 32),
            num_qs=2,
            num_min_qs=2,
            critic_lr=3e-3,
            discount=discount,
            tau=0.05,
            bonus=bonus,
            optimistic_critic=decoupled,
        )
        agent = RLPDAgent(2, 1, config, torch.device("cpu"))
        for _ in range(300):
            agent.update(sample_mixed(None, buffer, 0, 8, num_minibatches=4))
        with torch.no_grad():
            task_q = agent.critic(s0_and_s1, actions).mean(0)
            policy_critic = agent.optimistic_critic if decoupled else agent.critic
            policy_q = policy_critic(s0_and_s1, actions).mean(0)
        results[decoupled] = (task_q, policy_q)

    task_q, optimistic_q = results[True]
    assert task_q.abs().max() < 0.25  # the task critic never sees the bonus
    assert abs(optimistic_q[1] - bonus) < 0.5  # the bonus at the intervention...
    assert abs(optimistic_q[0]) < 0.25  # ...and none at the state before it
    coupled_q = results[False][1]
    assert abs(coupled_q[0] - discount * bonus) < 0.5


def test_actor_gradient_norms_measure_each_term_without_updating():
    # Catches the diagnostic changing weights, missing a term, or giving the
    # BC term weight before any intervention exists (D_int sampled empty).
    agent = RLPDAgent(5, 2, SMALL_QOIL, torch.device("cpu"))
    observations = torch.randn(16, 5)
    filled = _repeated_row_buffer(5, 2, 16, torch.device("cpu"), intervention=True)
    empty = TransitionBuffer(5, 2, 16, torch.device("cpu"))
    weights = {k: v.clone() for k, v in agent.state_dict().items()}

    norms = agent.actor_gradient_norms(observations, filled.split(filled.sample_rows((16,))))
    empty_norms = agent.actor_gradient_norms(observations, empty.split(empty.sample_rows((16,))))

    assert set(norms) == {"actor_grad_norm_q", "actor_grad_norm_entropy", "actor_grad_norm_bc"}
    assert all(torch.isfinite(v) and v > 0 for v in norms.values())
    assert empty_norms["actor_grad_norm_bc"] == 0
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(value, weights[name], rtol=0, atol=0)


def test_mse_bc_fits_the_mean_action_and_leaves_the_std_alone():
    # Catches the MSE form computing a different loss, or still training the
    # std, which is what lets the log_prob form grow without bound.
    config = AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=0.1, bc_loss="mse")
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    interventions = _repeated_row_buffer(5, 2, 16, torch.device("cpu"), intervention=True)
    batch = interventions.split(interventions.sample_rows((16,)))

    terms, _ = agent._actor_loss_terms(torch.randn(16, 5), batch)
    std_grads = torch.autograd.grad(terms["bc"], list(agent.actor.log_std.parameters()), allow_unused=True)

    with torch.no_grad():
        mean, _ = agent.actor(batch.observations)
    expected = 0.1 * ((np.tanh(mean.numpy()) - batch.actions.numpy()) ** 2).sum(-1).mean()
    np.testing.assert_allclose(terms["bc"].item(), expected, rtol=1e-5)
    assert all(g is None or (g == 0).all() for g in std_grads)
    # The gradient-norm diagnostic must cope with the unused std weights.
    assert agent.actor_gradient_norms(torch.randn(16, 5), batch)["actor_grad_norm_bc"] > 0


def test_advantage_weights_follow_the_pessimistic_ensemble_advantage():
    # Catches weights computed from the wrong actions or critic, a missing
    # ensemble penalty or cap, or BC reaching rows that are not interventions.
    torch.manual_seed(0)
    config = AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=1.0, bc_loss="mse",
                         bc_weighting="advantage", bc_temperature=0.5, bc_weight_max=3.0, bc_agreement_k=1.0)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    buffer = TransitionBuffer(5, 2, 64, torch.device("cpu"))
    rng = np.random.default_rng(0)
    for i in range(64):
        buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=i % 2 == 0)
    batch = buffer.split(buffer.rows)

    weights = agent.bc_weights(batch)

    with torch.no_grad():
        q_human = agent.critic(batch.observations, batch.actions).numpy()
        q_policy = agent.critic(batch.observations, agent.actor.mode(batch.observations)).numpy()
    advantages = q_human - q_policy  # (members, rows)
    pessimistic = advantages.mean(0) - advantages.std(0, ddof=1)
    expected = np.minimum(np.exp(pessimistic / 0.5), 3.0) * (np.arange(64) % 2 == 0)
    np.testing.assert_allclose(weights.numpy(), expected, rtol=1e-5, atol=1e-6)


def test_normalized_advantage_weights_average_one_over_interventions():
    # Catches the matched-amount control changing the total amount of BC
    # (its weights must average 1 over intervention rows) or its ranking.
    torch.manual_seed(0)
    config = AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=1.0, bc_loss="mse",
                         bc_weighting="advantage", bc_normalize_weights=True)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    buffer = TransitionBuffer(5, 2, 64, torch.device("cpu"))
    rng = np.random.default_rng(0)
    for i in range(64):
        buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=i % 3 > 0)
    batch = buffer.split(buffer.rows)

    weights = agent.bc_weights(batch).numpy()
    flags = batch.interventions.numpy() == 1
    np.testing.assert_allclose(weights[flags].mean(), 1.0, rtol=1e-5)
    assert (weights[~flags] == 0).all()
    unnormalized = RLPDAgent(5, 2, dataclasses.replace(config, bc_normalize_weights=False), torch.device("cpu"))
    unnormalized.load_state_dict(agent.state_dict())
    np.testing.assert_array_equal(np.argsort(unnormalized.bc_weights(batch).numpy()[flags]), np.argsort(weights[flags]))


def _mixed_buffer(num_rows=64, seed=0):
    buffer = TransitionBuffer(5, 2, num_rows, torch.device("cpu"))
    rng = np.random.default_rng(seed)
    for i in range(num_rows):
        buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=i % 2 == 0)
    return buffer.split(buffer.rows)


def test_allocator_weights_start_at_one_on_interventions_only():
    # Catches an allocator that starts away from uniform BC (so the meta
    # version would differ from BC-all before learning anything) or weights
    # reaching rows that are not interventions.
    agent = RLPDAgent(5, 2, SMALL_META, torch.device("cpu"))
    weights = agent.bc_weights(_mixed_buffer()).numpy()
    np.testing.assert_allclose(weights[::2], 1.0, rtol=1e-6)
    assert (weights[1::2] == 0).all()


def test_meta_gradient_matches_a_finite_difference():
    # Catches a meta-gradient that does not differentiate through the
    # virtual actor step (e.g. a detached BC gradient) or evaluates the wrong
    # states: the allocator's gradient must match the change in the critic's
    # value after a real gradient step on a copy of the actor.
    torch.manual_seed(0)
    config = dataclasses.replace(SMALL_META, meta_lr=0.0, meta_inner_lr=0.05)
    agent = RLPDAgent(5, 2, config, torch.device("cpu")).double()
    batch = _mixed_buffer()
    batch = type(batch)(*(field.double() for field in batch))
    held_out = torch.randn(32, 5, dtype=torch.float64)
    bias = agent.allocator[-1].bias

    def objective(b):
        with torch.no_grad():
            bias.fill_(b)
        actor = copy.deepcopy(agent.actor)
        weights = agent.bc_weights(batch)
        mean, std = actor(batch.observations)
        loss = config.bc_weight * (weights * ((torch.tanh(mean) - batch.actions) ** 2).sum(-1)).mean()
        grads = torch.autograd.grad(loss, list(actor.parameters()), allow_unused=True)
        with torch.no_grad():
            for param, grad in zip(actor.parameters(), grads):
                if grad is not None:
                    param -= config.meta_inner_lr * grad
            return agent.critic(held_out, actor.mode(held_out)).mean().item()

    b0, h = bias.item(), 1e-4
    numeric = (objective(b0 + h) - objective(b0 - h)) / (2 * h)
    with torch.no_grad():
        bias.fill_(b0)
    agent._update_meta(batch, batch, held_out)  # meta_lr = 0: fills the gradient only
    np.testing.assert_allclose(-bias.grad.item(), numeric, rtol=1e-4, atol=1e-9)


def test_learned_shaping_starts_as_fixed_shaping_at_the_initial_scale():
    # Catches the learned scale entering F wrongly (e.g. scaling only one of
    # Phi(s), Phi(s'), or starting away from shaping_scale_init), which
    # would make the full meta version differ from PHASE at c = 0.2 before
    # it has learned anything.
    agent = RLPDAgent(5, 2, SMALL_META_SHAPING, torch.device("cpu"), potential=_potential)
    batch = _mixed_buffer()
    c = SMALL_META_SHAPING.shaping_scale_init
    expected = (SMALL_META_SHAPING.discount * batch.masks * c * _potential(batch.next_observations)
                - c * _potential(batch.observations))
    with torch.no_grad():
        torch.testing.assert_close(agent._shaping_reward(batch), expected)


def test_shaping_meta_gradient_matches_a_finite_difference():
    # Catches a shaping-scale gradient that does not pass through the virtual
    # critic step and then the virtual actor step (e.g. detached targets, or
    # an actor step that ignores the virtual critic): it must match the change
    # in the critic's value after real gradient steps on copies of the critic
    # and actor, with the same random draws for the critic targets.
    config = dataclasses.replace(SMALL_META_SHAPING, meta_lr=0.0, meta_inner_lr=0.05)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"), potential=_potential).double()
    batch = _mixed_buffer()
    batch = type(batch)(*(field.double() for field in batch))
    held_out = torch.randn(32, 5, dtype=torch.float64)
    bias = agent.shaping_net[-1].bias

    def objective(b):
        with torch.no_grad():
            bias.fill_(b)
        critic, actor = copy.deepcopy(agent.critic), copy.deepcopy(agent.actor)
        torch.manual_seed(1)
        with torch.no_grad():
            targets = agent._task_targets(batch) + agent._shaping_reward(batch)
        td_loss = ((critic(batch.observations, batch.actions) - targets) ** 2).mean()
        grads = torch.autograd.grad(td_loss, list(critic.parameters()))
        with torch.no_grad():
            for param, grad in zip(critic.parameters(), grads):
                param -= config.meta_inner_lr * grad
        weights = agent.bc_weights(batch)
        mean, _ = actor(batch.observations)
        loss = (config.bc_weight * (weights * ((torch.tanh(mean) - batch.actions) ** 2).sum(-1)).mean()
                - critic(batch.observations, torch.tanh(mean)).mean())
        grads = torch.autograd.grad(loss, list(actor.parameters()), allow_unused=True)
        with torch.no_grad():
            for param, grad in zip(actor.parameters(), grads):
                if grad is not None:
                    param -= config.meta_inner_lr * grad
            return agent.critic(held_out, actor.mode(held_out)).mean().item()

    b0, h = bias.item(), 1e-4
    numeric = (objective(b0 + h) - objective(b0 - h)) / (2 * h)
    with torch.no_grad():
        bias.fill_(b0)
    torch.manual_seed(1)
    agent._update_meta(batch, batch, held_out)  # meta_lr = 0: fills the gradient only
    assert numeric != 0
    np.testing.assert_allclose(-bias.grad.item(), numeric, rtol=1e-4, atol=1e-9)


def test_without_hints_the_networks_ignore_phase_labels_and_potential():
    # Catches the no-hint arm still reading PHASE's label or Phi(s), which
    # would hand it the rule's split it is meant to find by itself.
    config = dataclasses.replace(SMALL_META_SHAPING, meta_hints=False)
    torch.manual_seed(0)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"), potential=_potential)
    for net in (agent.allocator, agent.shaping_net):  # move off the uniform start
        with torch.no_grad():
            net[-1].weight.normal_()
    batch = _mixed_buffer()
    relabeled = batch._replace(bc=1 - batch.bc)
    weights = agent.bc_weights(batch)
    assert weights.std() > 0
    torch.testing.assert_close(agent.bc_weights(relabeled), weights)
    agent.potential = lambda observations: torch.zeros(len(observations))
    torch.testing.assert_close(agent.bc_weights(batch), weights)
    with torch.no_grad():
        scales = agent._shaping_scales(batch.observations, torch.rand(len(batch.observations)))
        torch.testing.assert_close(agent._shaping_scales(batch.observations, torch.zeros(len(batch.observations))), scales)


def test_zero_shaping_meta_lr_keeps_the_scale_fixed_but_trains_the_allocator():
    # Catches the fixed-shaping control drifting from shaping_scale_init (so
    # it would not isolate learning the shaping) or freezing the BC weights too.
    config = dataclasses.replace(SMALL_META_SHAPING, shaping_meta_lr=0.0, meta_lr=1e-2)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"), potential=_potential)
    shaping_before = [p.detach().clone() for p in agent.shaping_net.parameters()]
    allocator_before = [p.detach().clone() for p in agent.allocator.parameters()]
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None].expand(3, *field.shape) for field in batch))
    for _ in range(3):
        info = agent.update(stacked, batch)
    for before, after in zip(shaping_before, agent.shaping_net.parameters()):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert any(not torch.equal(b, a) for b, a in zip(allocator_before, agent.allocator.parameters()))
    torch.testing.assert_close(info["shaping_scale_mean"], torch.tensor(config.shaping_scale_init))


def test_meta_warmup_keeps_bc_all_and_fixed_shaping_until_it_ends():
    # Catches the warm-up not holding the allocator and shaping network at
    # their start (weights 1, scale at shaping_scale_init), or never ending.
    config = dataclasses.replace(SMALL_META_SHAPING, meta_warmup_steps=3, meta_lr=1e-2)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"), potential=_potential)
    start = [p.detach().clone() for p in [*agent.allocator.parameters(), *agent.shaping_net.parameters()]]
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None].expand(3, *field.shape) for field in batch))
    params = lambda: [*agent.allocator.parameters(), *agent.shaping_net.parameters()]
    for _ in range(3):
        agent.update(stacked, batch)
    for before, after in zip(start, params()):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    agent.update(stacked, batch)
    assert any(not torch.equal(b, a) for b, a in zip(start, params()))


def test_bc_weight_floor_starts_at_one_and_holds():
    # Catches a floor that moves the starting weight away from 1 or lets the
    # allocator push weights below it.
    config = dataclasses.replace(SMALL_META, bc_weight_min=0.1)
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    batch = _mixed_buffer()
    np.testing.assert_allclose(agent.bc_weights(batch).numpy()[::2], 1.0, rtol=1e-6)
    with torch.no_grad():
        agent.allocator[-1].bias.fill_(-50.0)
    np.testing.assert_allclose(agent.bc_weights(batch).numpy()[::2], 0.1, rtol=1e-6)


def _region(observations):
    """A stand-in for the distance to D_good in epsilons: the norm."""
    return observations.norm(dim=-1)


SMALL_META_BINS = dataclasses.replace(SMALL_META_SHAPING, shaping_scale_bins=(1.0, 2.0, 4.0))


def test_banded_shaping_scale_is_one_value_per_band():
    # Catches states picking the wrong band, or bands sharing a parameter,
    # which would make the banded scale unable to tell regions apart.
    agent = RLPDAgent(5, 2, SMALL_META_BINS, torch.device("cpu"), potential=_potential, region=_region)
    with torch.no_grad():
        agent.shaping_net.weight.copy_(torch.tensor([[-3.0], [-1.0], [0.0], [2.0]]))
    states = torch.zeros(5, 5)
    states[:, 0] = torch.tensor([0.5, 1.5, 3.0, 4.5, 0.9])  # bands 0, 1, 2, 3, 0
    with torch.no_grad():
        scales = agent._shaping_scales(states, _potential(states))
    expected = torch.sigmoid(torch.tensor([-3.0, -1.0, 0.0, 2.0, -3.0])) * SMALL_META_BINS.shaping_scale_max
    torch.testing.assert_close(scales, expected)


def test_banded_shaping_starts_at_the_initial_scale_and_trains():
    # Catches a banded scale that starts away from shaping_scale_init or never
    # receives a meta-gradient.
    agent = RLPDAgent(5, 2, dataclasses.replace(SMALL_META_BINS, meta_lr=1e-2), torch.device("cpu"),
                      potential=_potential, region=_region)
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None].expand(3, *field.shape) for field in batch))
    before = agent.shaping_net.weight.detach().clone()
    info = agent.update(stacked, batch)
    torch.testing.assert_close(info["shaping_scale_band0"], torch.tensor(SMALL_META_BINS.shaping_scale_init))
    for _ in range(3):
        agent.update(stacked, batch)
    assert not torch.equal(before, agent.shaping_net.weight)


SMALL_META_TASK_CRITIC = dataclasses.replace(SMALL_META_SHAPING, task_critic_num_qs=2)


def test_task_critic_grades_the_meta_step_so_inflating_the_shaped_critic_does_not_pay():
    # Catches the meta-objective still being the shaped critic's value: then
    # anything that inflates that critic (as runaway shaping did) would raise
    # the objective. With the task critic grading, it must not move.
    batch = _mixed_buffer()
    held_out = torch.randn(32, 5)
    objectives = {}
    for name, config in (("shaped", SMALL_META_SHAPING), ("task", SMALL_META_TASK_CRITIC)):
        agent = RLPDAgent(5, 2, dataclasses.replace(config, meta_lr=0.0), torch.device("cpu"), potential=_potential)
        torch.manual_seed(1)
        before = float(agent._update_meta(batch, batch, held_out)["meta_objective"])
        with torch.no_grad():
            for member in agent.critic.critics:
                member[-1].bias.add_(100.0)
        torch.manual_seed(1)
        after = float(agent._update_meta(batch, batch, held_out)["meta_objective"])
        objectives[name] = after - before
    assert objectives["shaped"] > 50.0
    assert abs(objectives["task"]) < 1e-3


def test_task_critic_trains_on_the_task_reward_and_tracks_its_target():
    # Catches the task critic not training, training on shaped rewards, or
    # its target network not following it.
    agent = RLPDAgent(5, 2, SMALL_META_TASK_CRITIC, torch.device("cpu"), potential=_potential)
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None].expand(3, *field.shape) for field in batch))
    critic_before = [p.detach().clone() for p in agent.task_critic.parameters()]
    target_before = [p.detach().clone() for p in agent.task_target_critic.parameters()]
    info = agent.update(stacked, batch)
    assert {"task_critic_loss", "task_q"} <= set(info)
    assert any(not torch.equal(b, a) for b, a in zip(critic_before, agent.task_critic.parameters()))
    assert any(not torch.equal(b, a) for b, a in zip(target_before, agent.task_target_critic.parameters()))
    # Its targets carry no shaping: the same as the main critic's task targets
    # computed against its own target network.
    torch.manual_seed(2)
    task_targets = agent._task_targets(batch, agent.task_target_critic)
    torch.manual_seed(2)
    next_actions, _ = agent.actor.sample(batch.next_observations)
    expected = batch.rewards + agent.config.discount * batch.masks * agent.task_target_critic(
        batch.next_observations, next_actions).min(dim=0).values
    torch.testing.assert_close(task_targets, expected)


def test_meta_shaping_needs_a_potential_to_train_but_not_to_load(tmp_path):
    # Catches a meta-shaping agent training without shaping (silently plain
    # meta-BC), and evaluation scripts failing to load its checkpoints.
    agent = RLPDAgent(5, 2, SMALL_META_SHAPING, torch.device("cpu"))
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None] for field in batch))
    with pytest.raises(ValueError, match="potential"):
        agent.update(stacked, batch)
    torch.save(agent.checkpoint(), tmp_path / "step.pt")
    loaded = RLPDAgent.from_checkpoint(str(tmp_path / "step.pt"), torch.device("cpu"))
    torch.testing.assert_close(loaded.shaping_net[-1].bias, agent.shaping_net[-1].bias)


def test_meta_update_runs_and_reports_the_objective():
    # Catches the meta step breaking the ordinary update or its logging.
    agent = RLPDAgent(5, 2, SMALL_META, torch.device("cpu"))
    batch = _mixed_buffer()
    stacked = type(batch)(*(field[None].expand(3, *field.shape) for field in batch))
    info = agent.update(stacked, batch)
    assert {"meta_objective", "bc_mean_weight", "bc_weight_std"} <= set(info)
    shaped = RLPDAgent(5, 2, SMALL_META_SHAPING, torch.device("cpu"), potential=_potential)
    info = shaped.update(stacked, batch)
    assert {"meta_objective", "shaping_scale_mean", "shaping", "bc_mean_weight"} <= set(info)
    assert all(torch.isfinite(v) for v in info.values())
    assert all(torch.isfinite(v) for v in info.values())


def test_label_eligibility_restricts_advantage_weights_to_bc_labels():
    # Catches advantage weighting cloning human actions that PHASE did not
    # label as recovery, when told to stay within the labels.
    config = dataclasses.replace(SMALL_AW, bc_eligibility="labels")
    agent = RLPDAgent(5, 2, config, torch.device("cpu"))
    buffer = TransitionBuffer(5, 2, 16, torch.device("cpu"))
    rng = np.random.default_rng(0)
    rows = [buffer.add(rng.normal(size=5), rng.uniform(-1, 1, 2), 0.0, 1.0, rng.normal(size=5), intervention=True)
            for _ in range(16)]
    buffer.set_bc(rows[:5])
    weights = agent.bc_weights(buffer.split(buffer.rows)).numpy()
    assert (weights[:5] > 0).all() and (weights[5:] == 0).all()


def test_label_weighting_keeps_the_bc_column():
    # Catches the default mode changing which rows Q-OIL and PHASE clone.
    agent = RLPDAgent(5, 2, SMALL_QOIL, torch.device("cpu"))
    buffer = _repeated_row_buffer(5, 2, 8, torch.device("cpu"), intervention=True)
    batch = buffer.split(buffer.rows)
    torch.testing.assert_close(agent.bc_weights(batch), batch.bc)


def test_bc_action_eps_below_float32_resolution_is_rejected():
    # Catches an eps whose 1 - eps rounds to 1 in float32, which would make
    # BC's log-density infinite and the actor NaN partway through a run.
    with pytest.raises(ValueError, match="bc_action_eps"):
        RLPDAgent(5, 2, AgentConfig(bc_action_eps=1e-9), torch.device("cpu"))


def test_checkpoint_round_trip_rebuilds_the_agent(tmp_path):
    # Catches checkpoints missing what a corrector needs to be rebuilt
    # (config, dimensions, the optimistic critic's weights).
    agent = RLPDAgent(5, 2, SMALL_QOIL, torch.device("cpu"))
    path = tmp_path / "step_0000000.pt"
    torch.save(agent.checkpoint(), path)

    loaded = RLPDAgent.from_checkpoint(str(path), torch.device("cpu"))

    observation = np.random.default_rng(0).normal(size=5).astype(np.float32)
    np.testing.assert_array_equal(
        loaded.act(observation, deterministic=True), agent.act(observation, deterministic=True)
    )
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)


def test_slimmed_checkpoints_act_the_same_and_reject_missing_actor_weights(tmp_path):
    # Catches slimming that changes the policy, drops the critics it should
    # keep, or an actor-only load that silently acts with random weights.
    from scripts.slim_runs import slim_run

    agent = RLPDAgent(5, 2, SMALL_QOIL, torch.device("cpu"))
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    for step in (0, 50000, 60000):
        torch.save({"step": step, **agent.checkpoint()}, checkpoints / f"step_{step:07d}.pt")

    slim_run(str(tmp_path), {50000})

    observation = np.random.default_rng(0).normal(size=5).astype(np.float32)
    expected = agent.act(observation, deterministic=True)
    for step in (0, 50000, 60000):
        path = str(checkpoints / f"step_{step:07d}.pt")
        np.testing.assert_array_equal(
            RLPDAgent.from_checkpoint(path, torch.device("cpu")).act(observation, deterministic=True), expected
        )
        saved = torch.load(path)
        assert "critic_optimizer" not in saved
        assert saved.get("actor_only", False) == (step == 0)  # 50k asked for, 60k the last
    broken = torch.load(checkpoints / "step_0000000.pt")
    del broken["model"][next(k for k in broken["model"] if k.startswith("actor."))]
    torch.save(broken, checkpoints / "broken.pt")
    with pytest.raises(ValueError, match="missing"):
        RLPDAgent.from_checkpoint(str(checkpoints / "broken.pt"), torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "config",
    [SMALL, SMALL_QOIL, SMALL_AW, SMALL_META, SMALL_META_SHAPING, SMALL_META_BINS, SMALL_META_TASK_CRITIC],
    ids=["rlpd", "qoil", "advantage_bc", "meta_bc", "meta_shaping", "meta_shaping_bins", "task_critic"],
)
def test_cuda_graph_replay_matches_eager_updates(config):
    # Catches replays that do not really update: tensors captured by value,
    # Adam's step count frozen on the host, or the target critic not tracked.
    # With masks 0 and identical rows, critic updates are deterministic, so the
    # graph and the eager loop must reach the same critics.
    device = torch.device("cuda")
    obs_dim, action_dim = 5, 2
    # Every row an intervention, so Q-OIL's bonus and BC term are exercised.
    buffer = _repeated_row_buffer(obs_dim, action_dim, 64, device, intervention=True)

    torch.manual_seed(0)
    potential = _potential if config.meta_shaping else None
    region = _region if config.shaping_scale_bins else None
    eager = RLPDAgent(obs_dim, action_dim, config, device, potential=potential, region=region)
    graphed = RLPDAgent(obs_dim, action_dim, config, device, potential=potential, region=region)
    graphed.load_state_dict(eager.state_dict())

    def step(agent):
        return lambda: agent.update(
            sample_mixed(None, buffer, 0, 16, num_minibatches=4),
            buffer.split(buffer.sample_rows((16,))),
        )

    initial_actor_weight = graphed.actor.mean.weight.detach().clone()
    replay = capture_cuda_graph(step(graphed), num_warmup=3)
    after_warmup = graphed.actor.mean.weight.detach().clone()
    for _ in range(5):
        replay()
    for _ in range(3 + 5):
        step(eager)()
    torch.cuda.synchronize()

    critics = ["critic", "target_critic"]
    if config.task_critic_num_qs:
        critics += ["task_critic", "task_target_critic"]
    if config.optimistic_critic:
        critics.append("optimistic_critic")
    for name in critics:
        for p_eager, p_graph in zip(getattr(eager, name).parameters(), getattr(graphed, name).parameters()):
            torch.testing.assert_close(p_graph, p_eager, rtol=1e-4, atol=1e-5)
    # The actor's updates are random, so only check that replays move it.
    assert not torch.allclose(after_warmup, initial_actor_weight)
    assert not torch.allclose(graphed.actor.mean.weight, after_warmup)


def test_bc_log_prob_cap_stops_the_pull_on_well_fit_actions():
    # Catches the cap clipping the wrong side (blocking BC on poorly fit
    # actions) or not cutting the gradient once log pi exceeds it.
    torch.manual_seed(0)
    agent = RLPDAgent(5, 2, AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=1.0), torch.device("cpu"))
    batch = _repeated_row_buffer(5, 2, 16, torch.device("cpu"), intervention=True)
    batch = batch.split(batch.sample_rows((16,)))
    with torch.no_grad():
        log_prob = agent.actor.log_prob(batch.observations, batch.actions, 1e-5)[0].item()

    def bc_grad(cap):
        agent.config.bc_log_prob_cap = cap
        terms, _ = agent._actor_loss_terms(torch.randn(16, 5), batch)
        return torch.autograd.grad(terms["bc"], agent.actor.mean.weight)[0]

    torch.testing.assert_close(bc_grad(log_prob + 1.0), bc_grad(None))  # below the cap: unchanged
    assert (bc_grad(log_prob - 1.0) == 0).all()  # above the cap: no pull


def test_bc_per_cloned_row_keeps_cloning_strength_when_robot_rows_fill_the_batch():
    # Catches the BC term still shrinking with the cloned rows' share of the
    # batch (the fade seen in live sessions), or changing when every row is cloned.
    def bc_term(per_cloned_row, cloned):
        torch.manual_seed(0)
        config = AgentConfig(hidden_dims=(32, 32), num_qs=4, bc_weight=1.0, bc_loss="mse", bc_per_cloned_row=per_cloned_row)
        agent = RLPDAgent(5, 2, config, torch.device("cpu"))
        buffer = TransitionBuffer(5, 2, 16, torch.device("cpu"))
        rng = np.random.default_rng(0)
        for row in range(16):
            buffer.add(rng.normal(size=5), rng.uniform(-0.9, 0.9, size=2), 0.0, 1.0, rng.normal(size=5),
                       intervention=row < cloned, bc=row < cloned)
        return agent._actor_loss_terms(torch.randn(16, 5), buffer.split(buffer.rows[:16]))[0]["bc"].item()

    # 4 cloned rows among 16: averaged over the batch the term is a quarter of the cloned rows' mean.
    np.testing.assert_allclose(bc_term(True, 4), 4 * bc_term(False, 4), rtol=1e-5)
    # With every row cloned the two forms agree.
    np.testing.assert_allclose(bc_term(True, 16), bc_term(False, 16), rtol=1e-5)
    assert bc_term(True, 0) == 0


def test_intended_gripper_sends_the_mean_side_and_keeps_the_arm_exploring():
    # Catches the gripper still being sampled (noise flips it), being sent as
    # a fraction rather than +-1, taking the wrong side, or the arm no longer
    # being sampled.
    torch.manual_seed(0)
    agent = RLPDAgent(5, 4, AgentConfig(hidden_dims=(32, 32), num_qs=4), torch.device("cpu"))
    observation = np.random.default_rng(0).normal(size=5).astype(np.float32)
    mean_side = 1.0 if agent.act(observation, deterministic=True)[-1] >= 0 else -1.0
    actions = np.stack([agent.act(observation, intended_gripper=True) for _ in range(50)])
    assert (actions[:, -1] == mean_side).all()
    assert actions[:, :3].std(axis=0).min() > 0.05
    sampled = np.stack([agent.act(observation) for _ in range(50)])
    assert len(np.unique(sampled[:, -1])) > 10  # without the option the gripper is sampled
