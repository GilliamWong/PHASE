"""RLPD (Ball et al., 2023, https://arxiv.org/abs/2302.02948), with Q-OIL and
PHASE's reward shaping as options.

RLPD is SAC with three changes: a large critic ensemble with LayerNorm, whose
targets use the min over a random subset of members (REDQ); many critic
updates per environment step; and batches that are half demonstrations, half
online data (data.sample_mixed).

Q-OIL (Teegavarapu et al., CoRL 2026) learns from human interventions. It
adds a bonus reward to intervention transitions, trained into a second,
optimistic critic that bootstraps from the task critic's targets; the actor
maximizes the optimistic critic plus a BC term on intervention actions. The
AgentConfig defaults turn all of it off.
"""

import copy
import dataclasses
import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rlpd.data import Batch

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
# state_dict keys an actor-only checkpoint keeps: all that acting needs.
ACTOR_ONLY_PREFIXES = ("actor.", "log_temp")


@dataclass
class AgentConfig:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    hidden_dims: Tuple[int, ...] = (256, 256, 256)
    discount: float = 0.99
    tau: float = 0.005  # target-critic update rate
    num_qs: int = 10  # critic ensemble size
    num_min_qs: Optional[int] = 2  # members in each target's min; None uses all
    critic_layer_norm: bool = True
    init_temperature: float = 1.0
    target_entropy: Optional[float] = None  # None means -action_dim / 2
    # Off for sparse rewards, as RLPD does for Adroit: with it on, the entropy
    # bonus swamped the 0/10 success reward and Lift Q-values reached ~240
    # when no return can exceed 10.
    backup_entropy: bool = False

    # Q-OIL. The paper's settings are bonus=0.025 (with rewards of 0 or 10),
    # optimistic_critic, bc_weight=0.1 and utd_ratio=10.
    # Reward added to intervention transitions. With optimistic_critic only
    # the optimistic critic sees it; without, it enters the single critic's
    # reward (the paper's no-decoupling ablation).
    bonus: float = 0.0
    # A second critic ensemble, trained on reward + bonus with targets from
    # the task critic's target network so the bonus does not propagate to
    # earlier states. The actor maximizes it instead of the task critic.
    optimistic_critic: bool = False
    # Weight of the BC term over intervention (s, a).
    bc_weight: float = 0.0
    # Scales the actor's RL terms (Q and entropy). 0 trains the actor on BC
    # alone, while the critic (and so the meta allocator's signal) still
    # trains: a control for how much RL adds on top of the cloning.
    actor_rl_weight: float = 1.0
    # The BC term's form, which the paper does not give:
    # "log_prob": -E[log pi(a | s)]. On a deterministic corrector it can
    #   grow without bound as the policy's std shrinks (log_std reaches -20),
    #   so bc_weight does not fix its strength;
    # "mse": E[sum_i (tanh(mean_i(s)) - a_i)^2], on the mean action only. It
    #   is bounded (at most 4 per action dimension) and leaves the std to
    #   the entropy term.
    bc_loss: str = "log_prob"
    # For bc_loss="log_prob": the most each sample's log pi(a | s) can count.
    # Above it BC stops pulling, so it cannot keep narrowing the policy once
    # the human's action is likely enough. None: uncapped. A natural value is
    # -target_entropy (action_dim / 2 = 3.5 here), the log-density the
    # entropy term holds the policy's own samples to.
    bc_log_prob_cap: Optional[float] = None
    # BC clamps intervention actions to within this of +-1, where the tanh
    # policy's log-density is infinite. For saturated actions it sets BC's
    # pre-tanh target (atanh(1 - eps), about 6.1 at 1e-5) and so the BC
    # gradient; the paper does not say how it handles them.
    bc_action_eps: float = 1e-5
    # Which human actions BC clones, and how strongly:
    # "label": the rows with bc = 1 (Q-OIL's interventions, PHASE's labels),
    #   each with weight 1;
    # "advantage": every intervention row, with weight
    #   min(exp(A / bc_temperature), bc_weight_max), where A is the critic's
    #   advantage of the human action over the policy's own (mean) action,
    #   recomputed at every update, so BC fades where the learner's action is
    #   rated as good (AWAC/AWR; a hard Q-filter as bc_temperature -> 0).
    #   A is pessimistic: mean_i(A_i) - bc_agreement_k * std_i(A_i) over the
    #   critic ensemble's members, so actions the critics disagree on (early,
    #   or far from the data) are cloned less.
    #   "idm": every row of a separate buffer of human steps, cloning not the
    #   human's action but the action an inverse-dynamics model (trained on
    #   the robot's own and the demos' k-step windows) infers for getting from
    #   the row's state to where the human was idm_horizon steps later (the
    #   row's next_observation; see train.py), so BC follows where the human
    #   went rather than what they pressed.
    #   "progress": no human action; the robot's own actions in the actor's
    #   minibatch (online, not human-controlled) whose transition raised the
    #   closeness to the shaping support (PHASE's kernel; with
    #   --shape_all_interventions, to every human-visited state) by more than
    #   progress_margin, each with weight 1: self-imitation of the moves that
    #   got the robot nearer to where humans went, with no change to the reward.
    #   With progress_with_bc_labels the rows with bc = 1 (PHASE's labels, e.g.
    #   every human action under --label_rule=all) are cloned as well, each
    #   with weight 1: human cloning plus self-imitation toward human states.
    #   "reference_advantage": an oracle control. Every eligible row weighs 1
    #   if a reference critic (a well-trained agent's, given to the agent as
    #   reference_q) values its action above the policy's current mean action
    #   in that state, else 0. Judged again at every update, so cloning stops
    #   wherever the learner has caught up: an upper bound on choosing which
    #   steps to copy, as far as that critic can be trusted.
    #   "need": by the robot's own record of where it succeeds (PHASE's
    #   standings(): its local success rate, all-time and recent). Every
    #   human action weighs 1 minus the recent rate at its state, so cloning
    #   fades wherever the robot has become competent and returns where it
    #   starts failing. Needs the agent built with standings.
    #   "recall": every human action weighs 1 (as "label" does under
    #   --label_rule=all); meant for use with recall_weight.
    #   recall_weight (with "need" or "recall"): the robot's own actions from
    #   the unaided final stretch of episodes that succeeded (rows with bc = 1
    #   that are not human) are cloned too, each with recall_weight times
    #   1 - exp(-m), m being how much it has recently failed near that state
    #   (PHASE's recent_failures()): where it gets into trouble now, it
    #   re-learns at once from how it used to succeed there, and that fades
    #   as the failures age. Needs the agent built with recent_failures.
    #   "takeover_outcome": no critic and no learned allocator. Every human
    #   action's weight is exp(score / outcome_beta), clipped to
    #   [1 / bc_weight_max, bc_weight_max], where score sums, over the signals
    #   in takeover_outcome_signals, the signal's z-score among the batch's
    #   human actions whose episode has ended:
    #   "success": 1 if the episode went on to succeed, else 0 (read from the
    #     collected return being positive, which holds for the tasks'
    #     success-only reward);
    #   "progress": how much nearer to D_good the takeover's handback state is
    #     than its first state (distances in epsilons, each capped at 10;
    #     needs the agent built with a region, and a buffer that tracks
    #     takeovers).
    #   "standing": how much higher the robot's local success rate is at the
    #     handback state than at the takeover's first state (PHASE's
    #     standing(): of its own past states nearby, the share from which it
    #     went on to succeed unaided). Unlike "progress" it also credits a
    #     rescue that starts near D_good, where the robot keeps failing;
    #     unlike "success" it does not depend on what happens after the
    #     handback. Needs the agent built with standings, and takeovers tracked.
    #   All are the same for every action of a takeover, so it is judged as a
    #   whole. Actions whose episode is still running weigh 1. With
    #   bc_normalize_weights the rule only moves a fixed cloning budget toward
    #   the takeovers that turned out well.
    #   "success": no critic and no learned allocator. A human action weighs 1
    #   if its episode went on to succeed (a positive collected return, as for
    #   takeover_outcome's success signal), else 0; actions whose episode is
    #   still running weigh 0 until it ends. Needs a buffer that tracks returns.
    bc_weighting: str = "label"
    progress_with_bc_labels: bool = False
    takeover_outcome_signals: Tuple[str, ...] = ("success", "progress")
    bc_temperature: float = 1.0
    bc_weight_max: float = 20.0
    bc_agreement_k: float = 1.0
    # With bc_weighting="advantage", "meta", "takeover_outcome" or "need":
    # rescale the weights (of human actions) to average 1 over the batch's
    # eligible rows, so the total amount of BC matches cloning every
    # intervention and only its allocation between actions differs (a
    # matched-amount control).
    bc_normalize_weights: bool = False
    # False: the BC term is averaged over the whole BC batch, so with PHASE
    # (whose BC batch is the mixed minibatch) its strength is bc_weight times
    # the cloned rows' share of the batch, and fades as robot steps
    # accumulate: in live Can sessions from about 0.28 at 2,000 steps to 0.09
    # at 30,000, as the person steps back. True: averaged over the cloned
    # rows, so its strength is bc_weight however many other rows share the
    # batch (as it is for Q-OIL's intervention batch, where every row is cloned).
    bc_per_cloned_row: bool = False
    recall_weight: float = 0.0  # see bc_weighting above
    # Which rows advantage or meta weighting may clone: "interventions" (every
    # human action) or "labels" (the rows with bc = 1, i.e. PHASE's recovery
    # actions, so the critic can only veto or boost those).
    bc_eligibility: str = "interventions"
    # bc_weighting="meta": a small network (the allocator) gives each
    # intervention row its BC weight, in (0, bc_weight_max) and about 1 at
    # first, from the state, the human action and the critic ensemble's
    # advantage of it (mean and spread). It is trained by a one-step
    # meta-gradient: a virtual actor step on the weighted BC loss (step size
    # meta_inner_lr) should raise the critic's value of the policy's mean
    # action on other states (the first critic minibatch). The critic's
    # targets never depend on the allocator, so it cannot raise the objective
    # by changing them.
    meta_lr: float = 3e-4
    meta_inner_lr: float = 3e-4
    # A less greedy meta-objective (with bc_weighting="meta", without
    # meta_shaping). The default grades one virtual BC step by the critic's
    # mean Q, which rewards longer steps (so weights drift to the maximum),
    # cannot see costs that arrive later, and trusts a critic that may be
    # flat or wrong. meta_unroll_steps: virtual actor steps before grading.
    # meta_inner_rl: each virtual step also follows the actor's Q term, so
    # cloning only pays where it beats what RL would do anyway.
    # meta_direction_only: each virtual step keeps its length but its
    # gradient flows only through its direction, so the allocator gets no
    # credit for making it longer. meta_grade_lcb: grade by the critics'
    # mean minus this many standard deviations, so the allocator cannot
    # exploit optimistic errors.
    # How the meta allocator is trained. "meta": the meta-gradient objective
    # above. "outcome": no virtual steps; the allocator regresses (in log
    # space) each candidate row's weight on exp(gap / beta), clipped to
    # [1 / bc_weight_max, bc_weight_max], where gap is the row's collected
    # return minus the critic's value of its state V(s) (the return its policy
    # would get), or, while the episode is still running, the critic's
    # estimate Q(s, a) - V(s) instead; the allocator's "return known" input
    # tells the two apart. beta is outcome_beta times the spread of the gaps
    # in the batch. Needs sil != "off" (returns tracked, outcome inputs).
    # outcome_beta is also the temperature of bc_weighting="takeover_outcome".
    allocator_objective: str = "meta"
    outcome_beta: float = 1.0
    # Give the allocator the state's proximity to D_good directly: its
    # closeness and its distance (in epsilons, capped at 10), not only the
    # change in closeness over the move. Needs the agent built with a region.
    allocator_dgood_input: bool = False
    # Give the allocator each row's change in closeness to the human-visited
    # states and to D_good over its transition (the inputs bc_progress adds),
    # without making the robot's own moves BC candidates. Needs the agent
    # built with closeness and good_closeness.
    allocator_progress_input: bool = False
    # What the allocator sees. "row": each row's own state and action, the
    # critic's advantage of it, and the extras above. "takeover": only the
    # takeover the row belongs to (its first state, its handback state and
    # the log of its length), nothing about the single row and nothing from
    # the critic. Every action of a takeover then gets the same weight, so the
    # meta-gradient's evidence is pooled over them and a takeover is judged as
    # a whole. Rows of a takeover still in progress are not cloned yet. Needs
    # a buffer that tracks takeovers, and none of the per-row extras.
    allocator_inputs: str = "row"
    meta_unroll_steps: int = 1
    meta_inner_rl: bool = False
    meta_direction_only: bool = False
    meta_grade_lcb: float = 0.0
    meta_hidden_dims: Tuple[int, ...] = (64, 64)
    # With bc_weighting="meta" and PHASE: also learn where and how strongly
    # to shape. A second small network gives each state a shaping scale
    # c(s) in (0, shaping_scale_max), starting at shaping_scale_init, and the
    # potential becomes c(s) * Phi(s) (PHASE's kernel with --shaping_scale=1).
    # A function of the state only is still a potential, so the optimal policy
    # is unchanged. The meta step then also takes a virtual critic step on
    # the shaped TD loss before the virtual actor step, which now includes the
    # critic's Q as well as the weighted BC term, and the outer objective (the
    # current critic's value of the updated actor) trains both networks. The
    # shaped critic can grade actions because potential shaping shifts every
    # action's value at a state by the same Phi(s), so no task-only critic is
    # needed. The allocator also sees Phi(s) and each row's PHASE label.
    meta_shaping: bool = False
    # With meta_shaping: whether the networks get PHASE's hints, i.e. the
    # allocator Phi(s) and each row's PHASE label, and the shaping network
    # Phi(s). Without them both see only what plain meta-BC sees (the state,
    # and for the allocator the human action and its advantages); with
    # --shape_all_interventions nothing from the rule or D_good then reaches
    # training, and the split is left entirely to the meta-gradient.
    meta_hints: bool = True
    # With meta_shaping: if not empty, the shaping scale is one learned value
    # per band of distance to D_good instead of a network over the state.
    # The edges are in multiples of PHASE's epsilon, so (1, 2, 4) gives the
    # bands [0, 1), [1, 2), [2, 4) and [4, inf). Few parameters, each pooling
    # the meta-gradient over all states in its band, so where to shape can be
    # learned from a signal that, per state, mostly averages out.
    shaping_scale_bins: Tuple[float, ...] = ()
    # bc_weighting="idm": the window length k, the model's widths and step
    # size, and whether to clone its actions (True) or, as the control on
    # the same rows, the human's own (False).
    idm_horizon: int = 5
    idm_hidden_dims: Tuple[int, ...] = (256, 256)
    idm_lr: float = 3e-4
    idm_targets: bool = True
    # Share of the actor's states (for its Q and entropy terms, not BC) drawn
    # from human-visited states instead of its minibatch: the policy learns to
    # act well, by the critic's judgment, where the human took it, without
    # trusting the human's actions. 0 is off.
    actor_human_state_fraction: float = 0.0
    # bc_weighting="meta" only: the allocator may also clone those
    # progress-making robot actions, alongside the human ones, and sees which
    # kind each row is.
    bc_progress: bool = False
    progress_margin: float = 0.01
    # What a robot move must get closer to, by more than progress_margin, to
    # count as progress: "human" (the shaping support: with
    # --shape_all_interventions every human-visited state, including where
    # takeovers start, often stuck spots), "good" (D_good, where the robot
    # was before succeeding), or "either". With bc_progress the allocator
    # also sees both changes in closeness, so it can learn which progress
    # is worth cloning.
    # "any" makes every robot move a candidate, progress or not, so the meta
    # allocator alone decides which of the robot's own moves to clone (it
    # still sees both changes in closeness as inputs).
    progress_target: str = "human"
    # Self-imitation by outcome (with bc_progress): "robot" makes a robot move
    # a BC candidate only if the return actually collected from it exceeded
    # the critic's value of its state, V(s) = Q(s, policy mean), by more than
    # sil_margin, instead of by closeness progress; "all" applies the same
    # test to human actions too. "inputs" filters nothing (every robot move is
    # a candidate) and only gives the allocator the information. In every
    # mode but "off" the allocator sees the collected return, its gap to
    # V(s) and whether the return is known yet. Needs a replay buffer that
    # records returns.
    sil: str = "off"
    sil_margin: float = 0.0
    # A floor under the critic from what actually happened, for human actions
    # the BC term does not clone as well as those it does: for a human action
    # whose episode went on to succeed, the discounted return then collected
    # is a lower bound on the action's value, whoever acted after it. Each
    # critic is penalised by critic_return_floor times the squared amount by
    # which it values the action below that return (mean over the minibatch,
    # other rows counting 0). The actor is not pulled toward these actions; it
    # only learns from a critic that knows they were at least this good. 0 is
    # off. Needs a replay buffer that records returns, and rewards without
    # shaping or bonus: the returns are of the task reward alone.
    critic_return_floor: float = 0.0
    # Meta weighting: if > 0, a second, small critic ensemble with this many
    # members (and its own target network) is trained on the task reward
    # only (no shaping, no bonus), and the meta-objective is its value of the
    # updated policy instead of the main (shaped) critic's. Learned shaping
    # changes the main critic's targets, so graded by that critic it could
    # raise its own objective by inflating Q (a run with the scale allowed up
    # to 10 did: Q reached 65 where returns cannot exceed 10). 0 is off.
    task_critic_num_qs: int = 0
    shaping_scale_max: float = 1.0
    shaping_scale_init: float = 0.2
    # The shaping network's meta learning rate; None uses meta_lr. 0 keeps
    # c(s) at shaping_scale_init everywhere while everything else about
    # meta_shaping stays the same (the allocator's inputs and its meta step,
    # which still sees the critic's Q): the control that isolates learning
    # the shaping strength from shaping at a fixed strength.
    shaping_meta_lr: Optional[float] = None
    # Meta weighting only: the allocator (and the shaping network) learn only
    # after this many updates, so a run starts as BC-all (every weight 1, the
    # shaping scale at shaping_scale_init). On Square the critic sees no
    # successes for tens of thousands of steps, and an allocator trained on
    # that uninformed critic switched BC off within a few thousand steps, so
    # the policy never got the BC that leads to the first successes.
    meta_warmup_steps: int = 0
    # Meta weighting only: the least weight a cloned row can get, so the
    # allocator can scale BC down but not switch it off. Weights are
    # bc_weight_min + (bc_weight_max - bc_weight_min) * sigmoid(z), still 1 at first.
    bc_weight_min: float = 0.0


def _tanh_gaussian_log_prob(
    x: torch.Tensor, standardized: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Log-density of tanh(x), x ~ N(mean, std), summed over action dimensions.

    standardized is (x - mean) / std; sample() passes its noise draw directly.
    """
    gaussian_log_prob = (-0.5 * standardized**2 - torch.log(std) - _HALF_LOG_2PI).sum(-1)
    # log(1 - tanh(x)^2), in a form that stays finite for large |x|.
    log_det_jacobian = 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))
    return gaussian_log_prob - log_det_jacobian.sum(-1)


def _bc_per_sample(
    config: AgentConfig, mean: torch.Tensor, std: torch.Tensor, actions: torch.Tensor
) -> torch.Tensor:
    """Each row's BC loss (see AgentConfig.bc_loss) for an actor output of
    pre-tanh mean and std and the given (human) actions."""
    if config.bc_loss == "mse":
        return ((torch.tanh(mean) - actions) ** 2).sum(-1)
    # As Actor.log_prob, from the outputs, so the meta-gradient can take
    # them from a functional call with virtual weights.
    eps = config.bc_action_eps
    x = torch.atanh(actions.clamp(-1.0 + eps, 1.0 - eps))
    log_probs = _tanh_gaussian_log_prob(x, (x - mean) / std, std)
    if config.bc_log_prob_cap is not None:
        log_probs = log_probs.clamp(max=config.bc_log_prob_cap)
    return -log_probs


class Actor(nn.Module):
    """A state-dependent diagonal Gaussian squashed into (-1, 1) by tanh."""

    log_std_min = -20.0
    log_std_max = 2.0

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        layers, width = [], obs_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.mean = nn.Linear(width, action_dim)
        self.log_std = nn.Linear(width, action_dim)
        # Xavier-uniform weights and zero biases, as in the JAX version.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the pre-tanh mean and standard deviation."""
        features = self.trunk(observations)
        log_std = self.log_std(features).clamp(self.log_std_min, self.log_std_max)
        return self.mean(features), log_std.exp()

    def sample(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples tanh(x), x ~ N(mean, std), and returns it with its log-density.

        The log-density uses the pre-tanh x; recovering x from the action with
        arctanh is inaccurate once tanh saturates.
        """
        mean, std = self(observations)
        noise = torch.randn_like(mean)
        x = mean + std * noise
        return torch.tanh(x), _tanh_gaussian_log_prob(x, noise, std)

    def log_prob(
        self, observations: torch.Tensor, actions: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """Log-density of given actions, e.g. a human's for BC.

        Actions are clamped to within eps of +-1, where arctanh is infinite.
        Saturated actions (a corrector's tanh output can round to exactly +-1
        in float32) therefore land at |pre-tanh| = atanh(1 - eps), and their
        log-density depends on eps.
        """
        x = torch.atanh(actions.clamp(-1.0 + eps, 1.0 - eps))
        mean, std = self(observations)
        return _tanh_gaussian_log_prob(x, (x - mean) / std, std)

    def mode(self, observations: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(observations)[0])


def _critic_mlp(in_dim: int, hidden_dims: Sequence[int], layer_norm: bool) -> nn.Sequential:
    """One Q(s, a) network: Linear, LayerNorm, ReLU per hidden layer, then Linear to 1."""
    layers = []
    for hidden in hidden_dims:
        layers.append(nn.Linear(in_dim, hidden))
        if layer_norm:
            # eps matches Flax's LayerNorm, which the JAX version used.
            layers.append(nn.LayerNorm(hidden, eps=1e-6))
        layers.append(nn.ReLU())
        in_dim = hidden
    layers.append(nn.Linear(in_dim, 1))
    # Xavier-uniform weights and zero biases, as in the JAX version.
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


def _virtual_step(params: Dict[str, torch.Tensor], loss: torch.Tensor, lr: float, direction_only: bool):
    """One differentiable gradient step on params. With direction_only the
    step keeps its length, but its gradient flows only through its direction
    (the length is treated as a constant)."""
    grads = torch.autograd.grad(loss, list(params.values()), create_graph=True, allow_unused=True)
    if direction_only:
        norm = torch.sqrt(sum((g ** 2).sum() for g in grads if g is not None)).clamp(min=1e-12)
        grads = [None if g is None else g * (norm.detach() / norm) for g in grads]
    return {name: p if g is None else p - lr * g for (name, p), g in zip(params.items(), grads)}


def _meta_network(in_dim: int, hidden_dims: Sequence[int], initial_fraction: float) -> nn.Sequential:
    """A ReLU MLP to one logit, whose sigmoid is initial_fraction for every
    input at first (zero last-layer weights); the meta-learned BC weights and
    shaping scales are a maximum times that sigmoid."""
    layers, width = [], in_dim
    for hidden in hidden_dims:
        layers += [nn.Linear(width, hidden), nn.ReLU()]
        width = hidden
    last = nn.Linear(width, 1)
    nn.init.zeros_(last.weight)
    nn.init.constant_(last.bias, math.log(initial_fraction / (1.0 - initial_fraction)))
    return nn.Sequential(*layers, last)


class EnsembleCritic(nn.Module):
    """num_qs independent Q(s, a) networks, evaluated together.

    Each member is its own nn.Sequential, which fixes the parameters and the
    checkpoint layout. forward stacks the members' parameters layer by layer
    and runs each layer for all members at once (one batched matrix multiply
    per Linear). The networks are small, so one after another they leave most
    of the GPU idle: ten runs sharing a Colab L4 trained at less than half
    the speed. CUDA streams per member were as fast, but are the main suspect
    in illegal-memory-access crashes on that L4.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int],
        num_qs: int,
        layer_norm: bool,
    ):
        super().__init__()
        self.critics = nn.ModuleList(
            _critic_mlp(obs_dim + action_dim, hidden_dims, layer_norm) for _ in range(num_qs)
        )

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        members: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns Q-values of shape (num_qs, batch), as running each member
        on its own would (up to floating-point rounding).

        members optionally selects a subset of the critics by index; all of
        them are still computed.
        """
        x = torch.cat([observations, actions], dim=-1)
        h = x.expand(len(self.critics), *x.shape)  # (num_qs, batch, features)
        for layers in zip(*self.critics):  # the same layer of every member
            if isinstance(layers[0], nn.Linear):
                weight = torch.stack([layer.weight for layer in layers])  # (num_qs, out, in)
                bias = torch.stack([layer.bias for layer in layers])
                h = torch.baddbmm(bias.unsqueeze(1), h, weight.transpose(1, 2))
            elif isinstance(layers[0], nn.LayerNorm):
                h = F.layer_norm(h, layers[0].normalized_shape, eps=layers[0].eps)
                scale = torch.stack([layer.weight for layer in layers])
                shift = torch.stack([layer.bias for layer in layers])
                h = h * scale.unsqueeze(1) + shift.unsqueeze(1)
            else:  # ReLU
                h = layers[0](h)
        q = h.squeeze(-1)
        return q if members is None else q[members]


class RLPDAgent(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: AgentConfig,
        device: torch.device,
        shaping: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        potential: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        region: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        standings: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        recent_failures: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        closeness: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        demo_rows: int = 0,
        good_closeness: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        reference_q: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ):
        """shaping, if given, maps (observations, next_observations, masks)
        to a shaping reward added to the task reward in the critic targets
        (PHASE's F). With meta_shaping, potential maps observations to PHASE's
        Phi(s) instead, and the agent forms F from its learned scale; with
        shaping_scale_bins, region maps observations to their distance to
        D_good in multiples of epsilon, which picks the band. All must be
        graph-safe, like the rest of update(). None is needed to act, so
        from_checkpoint passes none."""
        super().__init__()
        if not np.float32(1.0 - config.bc_action_eps) < 1.0:
            # 1 - eps would round to 1 in float32, making BC's log-density
            # infinite and the actor's weights NaN.
            raise ValueError(f"bc_action_eps={config.bc_action_eps} is too small for float32")
        if config.bc_loss not in ("log_prob", "mse"):
            raise ValueError(f"unknown bc_loss {config.bc_loss!r}; use 'log_prob' or 'mse'")
        weightings = (
            "label", "advantage", "meta", "idm", "progress", "takeover_outcome", "success", "reference_advantage",
            "need", "recall",
        )
        if config.bc_weighting not in weightings:
            raise ValueError(f"unknown bc_weighting {config.bc_weighting!r}; use one of {weightings}")
        if config.progress_with_bc_labels and config.bc_weighting != "progress":
            raise ValueError("progress_with_bc_labels needs bc_weighting='progress'")
        signals = config.takeover_outcome_signals
        if not signals or len(set(signals)) != len(signals) or not set(signals) <= {"success", "progress", "standing"}:
            raise ValueError(f"takeover_outcome_signals {signals} must be among 'success', 'progress' and 'standing'")
        if config.allocator_inputs not in ("row", "takeover"):
            raise ValueError(f"unknown allocator_inputs {config.allocator_inputs!r}; use 'row' or 'takeover'")
        if config.allocator_inputs == "takeover":
            row_extras = (config.bc_progress or config.allocator_progress_input or config.allocator_dgood_input
                          or config.sil != "off" or (config.meta_shaping and config.meta_hints))
            if config.bc_weighting != "meta" or config.allocator_objective != "meta" or row_extras:
                raise ValueError("allocator_inputs='takeover' needs bc_weighting='meta' with the meta objective, and "
                                 "none of the options that add per-row inputs (bc_progress, the allocator_*_input "
                                 "options, sil, or meta_shaping's hints)")
        if config.actor_rl_weight < 0 or (config.actor_rl_weight == 0 and config.bc_weight <= 0):
            raise ValueError("need actor_rl_weight >= 0, and bc_weight > 0 when it is 0 (the actor needs a loss)")
        if config.bc_progress and config.bc_weighting != "meta":
            raise ValueError("bc_progress needs bc_weighting='meta'")
        greedy = (config.meta_unroll_steps, config.meta_inner_rl, config.meta_direction_only, config.meta_grade_lcb)
        if greedy != (1, False, False, 0.0):
            if config.bc_weighting != "meta" or config.meta_shaping:
                raise ValueError("the meta_unroll/inner_rl/direction_only/grade_lcb objective needs "
                                 "bc_weighting='meta' without meta_shaping")
            if config.meta_unroll_steps < 1 or config.meta_grade_lcb < 0:
                raise ValueError("need meta_unroll_steps >= 1 and meta_grade_lcb >= 0")
        if config.allocator_objective not in ("meta", "outcome"):
            raise ValueError(f"unknown allocator_objective {config.allocator_objective!r}; use 'meta' or 'outcome'")
        if config.allocator_objective == "outcome" and (
            config.bc_weighting != "meta" or config.meta_shaping or config.sil == "off"
        ):
            raise ValueError("allocator_objective='outcome' needs bc_weighting='meta', no meta_shaping, and sil != 'off'")
        if (config.allocator_dgood_input or config.allocator_progress_input) and config.bc_weighting != "meta":
            raise ValueError("allocator_dgood_input and allocator_progress_input need bc_weighting='meta' "
                             "(they are inputs of its allocator)")
        if config.allocator_progress_input and config.bc_progress:
            raise ValueError("bc_progress already gives the allocator the closeness changes; "
                             "allocator_progress_input is for runs without it")
        if config.recall_weight < 0 or (config.recall_weight > 0 and config.bc_weighting not in ("need", "recall")):
            raise ValueError("recall_weight must not be negative, and needs bc_weighting='need' or 'recall'")
        if config.sil not in ("off", "robot", "all", "inputs"):
            raise ValueError(f"unknown sil {config.sil!r}; use 'off', 'robot', 'all' or 'inputs'")
        if config.sil != "off" and config.bc_weighting != "meta":
            raise ValueError("sil needs bc_weighting='meta'")
        if config.sil == "robot" and not config.bc_progress:
            raise ValueError("sil='robot' needs bc_progress (it decides which robot moves are candidates)")
        if config.progress_target not in ("human", "good", "either", "any"):
            raise ValueError(
                f"unknown progress_target {config.progress_target!r}; use 'human', 'good', 'either' or 'any'"
            )
        if config.progress_target == "any" and config.bc_weighting != "meta":
            raise ValueError("progress_target='any' needs bc_weighting='meta' (fixed weighting would clone every move)")
        if not 0.0 <= config.actor_human_state_fraction < 1.0:
            raise ValueError("actor_human_state_fraction must be in [0, 1)")
        if config.bc_eligibility not in ("interventions", "labels"):
            raise ValueError(f"unknown bc_eligibility {config.bc_eligibility!r}; use 'interventions' or 'labels'")
        if config.bc_temperature <= 0 or config.bc_weight_max <= 0:
            raise ValueError("bc_temperature and bc_weight_max must be positive")
        if config.critic_return_floor < 0:
            raise ValueError("critic_return_floor must not be negative")
        if config.critic_return_floor > 0 and (config.bonus != 0 or config.meta_shaping):
            # The collected returns are of the task reward: no floor for a
            # critic whose targets also carry a bonus or learned shaping.
            raise ValueError("critic_return_floor needs bonus = 0 and no meta_shaping")
        if config.meta_shaping:
            if config.bc_weighting != "meta" or config.optimistic_critic or shaping is not None:
                raise ValueError("meta_shaping needs bc_weighting='meta', no optimistic critic, "
                                 "and a potential instead of a fixed shaping")
            if not 0 < config.shaping_scale_init < config.shaping_scale_max:
                raise ValueError("meta_shaping needs 0 < shaping_scale_init < shaping_scale_max")
        if config.shaping_scale_bins and (not config.meta_shaping or list(config.shaping_scale_bins) != sorted(config.shaping_scale_bins)):
            raise ValueError("shaping_scale_bins needs meta_shaping and increasing edges")
        self.config = config
        self.device = device
        self.shaping = shaping
        self.potential = potential
        self.region = region
        self.standings = standings
        self.recent_failures = recent_failures
        # For progress self-imitation: closeness to the shaping support, and
        # how many leading rows of the actor's minibatch are demos (not the
        # robot's own transitions).
        self.closeness = closeness
        self.demo_rows = demo_rows
        self.good_closeness = good_closeness
        # For bc_weighting="reference_advantage": maps (observations, actions)
        # to the reference critic's Q, one value per row. A plain callable,
        # not a submodule, so it stays out of this agent's checkpoints.
        self.reference_q = reference_q
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.target_entropy = (
            -action_dim / 2 if config.target_entropy is None else config.target_entropy
        )

        self.actor = Actor(obs_dim, action_dim, config.hidden_dims)
        self.critic = EnsembleCritic(
            obs_dim, action_dim, config.hidden_dims, config.num_qs, config.critic_layer_norm
        )
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.task_critic = self.task_target_critic = None
        if config.task_critic_num_qs > 0:
            if config.bc_weighting != "meta":
                raise ValueError("task_critic_num_qs > 0 needs bc_weighting='meta' (it grades the meta step)")
            self.task_critic = EnsembleCritic(
                obs_dim, action_dim, config.hidden_dims, config.task_critic_num_qs, config.critic_layer_norm
            )
            self.task_target_critic = copy.deepcopy(self.task_critic).requires_grad_(False)
        # Q-OIL's optimistic critic. Its targets come from the task critic's
        # target network, so it has no target network of its own.
        self.optimistic_critic = (
            EnsembleCritic(
                obs_dim, action_dim, config.hidden_dims, config.num_qs, config.critic_layer_norm
            )
            if config.optimistic_critic
            else None
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(config.init_temperature)))
        self.allocator = self.shaping_net = None
        if config.bc_weighting == "meta":
            # Inputs: state, human action, the advantage's mean and spread over
            # the critics, and with PHASE's hints also Phi(s) and the label.
            hinted = config.meta_shaping and config.meta_hints
            # With bc_progress: whether the row is human, and its changes in
            # closeness to the human-visited states and to D_good (only the
            # changes with allocator_progress_input).
            width = (obs_dim + action_dim + 2 + (2 if hinted else 0) + (3 if config.bc_progress else 0)
                     + (2 if config.allocator_progress_input else 0)
                     + (3 if config.sil != "off" else 0) + (2 if config.allocator_dgood_input else 0))
            if config.allocator_inputs == "takeover":
                # The takeover's first state, handback state and log length.
                width = 2 * obs_dim + 1
            # Weight bc_weight_max * sigmoid(z): start at exactly 1 everywhere.
            self.allocator = _meta_network(
                width, config.meta_hidden_dims,
                (1.0 - config.bc_weight_min) / (config.bc_weight_max - config.bc_weight_min),
            )
            # Updates so far, counted on the device for the warm-up. Not saved
            # in checkpoints, which predate it and are only used for acting.
            self.register_buffer("meta_updates", torch.zeros((), dtype=torch.long), persistent=False)
        if config.meta_shaping and config.shaping_scale_bins:
            # One logit per band, all starting at shaping_scale_init.
            fraction = config.shaping_scale_init / config.shaping_scale_max
            self.shaping_net = nn.Embedding(len(config.shaping_scale_bins) + 1, 1)
            nn.init.constant_(self.shaping_net.weight, math.log(fraction / (1.0 - fraction)))
            self.register_buffer("shaping_edges", torch.tensor(config.shaping_scale_bins), persistent=False)
        elif config.meta_shaping:
            # Inputs: state, and Phi(s) with hints. Scale shaping_scale_max * sigmoid(z).
            self.shaping_net = _meta_network(
                obs_dim + (1 if config.meta_hints else 0),
                config.meta_hidden_dims,
                config.shaping_scale_init / config.shaping_scale_max,
            )
        self.to(device)

        # capturable keeps Adam's step count on the GPU, so steps can be
        # recorded into a CUDA graph.
        on_gpu = device.type == "cuda"
        adam = partial(torch.optim.Adam, fused=on_gpu, capturable=on_gpu)
        self.actor_optimizer = adam(self.actor.parameters(), lr=config.actor_lr)
        critic_params = list(self.critic.parameters())
        if self.task_critic is not None:
            critic_params += list(self.task_critic.parameters())
        if self.optimistic_critic is not None:
            # Adam works per parameter, so one optimizer over both ensembles
            # updates each exactly as separate optimizers would.
            critic_params += list(self.optimistic_critic.parameters())
        self.critic_optimizer = adam(critic_params, lr=config.critic_lr)
        self.temp_optimizer = adam([self.log_temp], lr=config.temp_lr)
        self.idm = None
        if config.bc_weighting == "idm":
            # (s_t, s_{t+k}) -> a_t in (-1, 1).
            layers, width = [], 2 * obs_dim
            for hidden in config.idm_hidden_dims:
                layers += [nn.Linear(width, hidden), nn.ReLU()]
                width = hidden
            self.idm = nn.Sequential(*layers, nn.Linear(width, action_dim), nn.Tanh()).to(device)
            self.idm_optimizer = adam(self.idm.parameters(), lr=config.idm_lr)
        if self.allocator is not None:
            if not 0.0 <= config.bc_weight_min < 1.0:
                raise ValueError("bc_weight_min must be in [0, 1) (weights start at 1)")
            if config.bc_weight_max <= 1.0:
                raise ValueError("bc_weighting='meta' needs bc_weight_max > 1 (weights start at 1)")
            groups = [{"params": list(self.allocator.parameters())}]
            if self.shaping_net is not None:
                shaping_lr = config.meta_lr if config.shaping_meta_lr is None else config.shaping_meta_lr
                groups.append({"params": list(self.shaping_net.parameters()), "lr": shaping_lr})
            self.allocator_optimizer = adam(groups, lr=config.meta_lr)

    @classmethod
    def from_checkpoint(cls, path: str, device: torch.device) -> "RLPDAgent":
        """Loads a checkpoint written by train.py, for acting or evaluation
        (the optimizer state is not restored). Checkpoints slimmed by
        scripts/slim_runs.py to the actor ("actor_only") load the actor and
        temperature only; their critics stay at initialization."""
        checkpoint = torch.load(path, map_location=device)
        saved = dict(checkpoint["config"])
        # Removed option (the critic now always batches its members); runs
        # from 2026-11 and 2026-12 saved it. It did not change the values.
        saved.pop("critic_parallel_streams", None)
        config = AgentConfig(**saved)
        agent = cls(checkpoint["obs_dim"], checkpoint["action_dim"], config, device)
        if checkpoint.get("actor_only"):
            missing, unexpected = agent.load_state_dict(checkpoint["model"], strict=False)
            # A missing actor weight would silently act with a random policy.
            missing_actor = [k for k in missing if k.startswith(ACTOR_ONLY_PREFIXES)]
            if missing_actor or unexpected:
                raise ValueError(f"{path}: actor-only checkpoint is missing {missing_actor} "
                                 f"or has unexpected {unexpected}")
        else:
            agent.load_state_dict(checkpoint["model"])
        return agent

    @torch.no_grad()
    def act(self, observation: np.ndarray, deterministic: bool = False, intended_gripper: bool = False) -> np.ndarray:
        """Action for one observation: sampled for training, the mean for eval.
        intended_gripper: the last entry (the gripper) is not sampled but the
        side the mean is on, +1 (close) or -1 (open), as a keyboard sends it."""
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)[None]
        if deterministic:
            action = self.actor.mode(obs)
        else:
            action = self.actor.sample(obs)[0]
            if intended_gripper:
                action[..., -1] = torch.where(self.actor.mode(obs)[..., -1] >= 0, 1.0, -1.0)
        return action[0].cpu().numpy()

    def update(
        self,
        batch: Batch,
        bc_batch: Optional[Batch] = None,
        human_batch: Optional[Batch] = None,
        idm_batch: Optional[Batch] = None,
    ) -> Dict[str, torch.Tensor]:
        """One RLPD step: a critic update per minibatch, then one actor and one
        temperature update on the last minibatch.

        batch fields have shape (num_minibatches, minibatch_size, ...).
        bc_batch, a (minibatch_size, ...) batch whose rows with bc = 1 the BC
        term clones, is needed when bc_weight > 0: a sample of Q-OIL's
        intervention buffer, or for PHASE the actor's own minibatch.
        human_batch, needed with actor_human_state_fraction > 0, samples
        human-controlled transitions (rows with interventions = 0 are empty
        slots and are ignored); idm_batch, needed with bc_weighting="idm",
        samples k-step windows whose next_observation is s_{t+k}. Every
        operation stays on the device, so this can be recorded as a CUDA graph.
        """
        if self.config.bc_weight > 0 and bc_batch is None:
            raise ValueError("bc_weight > 0 needs a bc_batch")
        if self.shaping_net is not None and self.potential is None:
            raise ValueError("meta_shaping needs the agent built with a potential")
        if self.config.shaping_scale_bins and self.region is None:
            raise ValueError("shaping_scale_bins needs the agent built with a region")
        uses_gains = (self.config.bc_weighting == "progress" or self.config.bc_progress
                      or self.config.allocator_progress_input)
        if uses_gains and (self.closeness is None or self.good_closeness is None):
            raise ValueError("progress self-imitation and allocator_progress_input need the agent built with "
                             "a closeness and good_closeness")
        # Checked here rather than at construction, so that from_checkpoint,
        # which passes none of these, can still load such runs for acting.
        if self.config.allocator_dgood_input and (self.region is None or self.good_closeness is None):
            raise ValueError("allocator_dgood_input needs the agent built with a region and good_closeness")
        if self.config.bc_weighting == "reference_advantage" and self.reference_q is None:
            raise ValueError("bc_weighting='reference_advantage' needs the agent built with a reference_q")
        if (self.config.bc_weighting == "takeover_outcome" and "progress" in self.config.takeover_outcome_signals
                and self.region is None):
            raise ValueError("takeover_outcome's progress signal needs the agent built with a region")
        reads_standings = self.config.bc_weighting == "need" or (
            self.config.bc_weighting == "takeover_outcome" and "standing" in self.config.takeover_outcome_signals)
        if self.config.recall_weight > 0 and self.recent_failures is None:
            raise ValueError("recall_weight needs the agent built with recent_failures")
        if reads_standings and self.standings is None:
            raise ValueError("bc_weighting='need' and takeover_outcome's standing signal need the agent built "
                             "with standings")
        if self.config.actor_human_state_fraction > 0 and human_batch is None:
            raise ValueError("actor_human_state_fraction > 0 needs a human_batch")
        if self.idm is not None and idm_batch is None:
            raise ValueError("bc_weighting='idm' needs an idm_batch")
        for i in range(batch.rewards.shape[0]):
            minibatch = Batch(*(field[i] for field in batch))
            critic_info = self._update_critic(minibatch)
        meta_info = {}
        if self.allocator is not None and self.config.allocator_objective == "outcome":
            meta_info = self._update_allocator_outcome(bc_batch)
        elif self.allocator is not None:
            # Held-out states: the first minibatch, when there are several.
            meta_info = self._update_meta(minibatch, bc_batch, batch.observations[0])
        idm_info = self._update_idm(idm_batch) if self.idm is not None else {}
        observations, weights = minibatch.observations, None
        if self.config.actor_human_state_fraction > 0:
            # Replace the minibatch's last rows with human states, keeping its
            # size; empty human slots (before the first takeover) weigh 0.
            num_human = round(len(observations) * self.config.actor_human_state_fraction)
            keep = len(observations) - num_human
            observations = torch.cat([observations[:keep], human_batch.observations[:num_human]])
            weights = torch.cat([torch.ones(keep, device=self.device), human_batch.interventions[:num_human]])
        actor_info = self._update_actor(observations, bc_batch, weights)
        temp_info = self._update_temperature(actor_info["entropy"])
        return {**critic_info, **meta_info, **idm_info, **actor_info, **temp_info}

    def _update_idm(self, idm_batch: Batch) -> Dict[str, torch.Tensor]:
        """One regression step of the inverse-dynamics model on k-step windows
        (rows with interventions = 1 hold windows; others are empty slots)."""
        valid = idm_batch.interventions
        predicted = self.idm(torch.cat([idm_batch.observations, idm_batch.next_observations], dim=-1))
        per_row = ((predicted - idm_batch.actions.clamp(-1.0, 1.0)) ** 2).sum(-1)
        loss = (valid * per_row).sum() / valid.sum().clamp(min=1)
        self.idm_optimizer.zero_grad(set_to_none=False)
        loss.backward()
        self.idm_optimizer.step()
        return {"idm_loss": loss.detach()}

    def _task_targets(self, batch: Batch, target_critic: Optional[EnsembleCritic] = None) -> torch.Tensor:
        """r + gamma * mask * (the min over a random subset of target-critic
        members at a sampled next action), without shaping or bonus; no
        gradient. target_critic defaults to the main one; the task critic's
        own (small) target takes the min over all its members."""
        config = self.config
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(batch.next_observations)
            members = None
            if target_critic is None:
                target_critic = self.target_critic
                if config.num_min_qs is not None:
                    # A random subset of members, drawn on the device (REDQ).
                    members = torch.rand(config.num_qs, device=self.device).argsort()
                    members = members[: config.num_min_qs]
            next_q = target_critic(batch.next_observations, next_actions, members)
            next_q = next_q.min(dim=0).values
            target_q = batch.rewards + config.discount * batch.masks * next_q
            if config.backup_entropy:
                target_q -= (
                    config.discount * batch.masks * self.log_temp.exp() * next_log_probs
                )
        return target_q

    def _shaping_scales(self, observations: torch.Tensor, potentials: torch.Tensor) -> torch.Tensor:
        """meta_shaping's scale c(s) of each state, with gradient to the network."""
        if self.config.shaping_scale_bins:
            logits = self.shaping_net(torch.bucketize(self.region(observations), self.shaping_edges)).squeeze(-1)
        else:
            inputs = torch.cat([observations, potentials[:, None]], dim=-1) if self.config.meta_hints else observations
            logits = self.shaping_net(inputs).squeeze(-1)
        return self.config.shaping_scale_max * torch.sigmoid(logits)

    def _shaping_reward(self, batch: Batch) -> Optional[torch.Tensor]:
        """PHASE's F(s, s') = gamma * mask * Phi(s') - Phi(s) for each row, with
        Phi scaled by the learned c(s) under meta_shaping (with gradient to
        it); None without shaping."""
        if self.shaping_net is None:
            if self.shaping is None:
                return None
            return self.shaping(batch.observations, batch.next_observations, batch.masks)
        states = torch.cat([batch.observations, batch.next_observations])
        raw = self.potential(states)
        scaled = self._shaping_scales(states, raw) * raw
        potential, next_potential = scaled.split(len(batch.observations))
        return self.config.discount * batch.masks * next_potential - potential

    def _update_critic(self, batch: Batch) -> Dict[str, torch.Tensor]:
        config = self.config
        target_q = self._task_targets(batch)
        with torch.no_grad():
            shaping = self._shaping_reward(batch)
            if shaping is not None:
                target_q = target_q + shaping
            bonus = config.bonus * batch.interventions
            if self.optimistic_critic is None:
                # Without decoupling the bonus goes into the single critic and
                # propagates through its own targets (zero when bonus is 0).
                target_q = target_q + bonus
            else:
                optimistic_target_q = target_q + bonus

        qs = self.critic(batch.observations, batch.actions)
        critic_loss = ((qs - target_q) ** 2).mean()
        info = {
            "critic_loss": critic_loss.detach(),
            "q": qs.detach().mean(),
            # Q-OIL claims bonus transitions are sampled in proportion to the
            # current intervention rate; this is their actual share of batches.
            "batch_intervention_fraction": batch.interventions.mean(),
        }
        if shaping is not None:
            info["shaping"] = shaping.mean()
            info["shaping_abs"] = shaping.abs().mean()
        loss = critic_loss
        if config.critic_return_floor > 0:
            # NaN returns (the episode is still running) and those of failed
            # episodes (0) set no floor.
            returns = torch.nan_to_num(batch.returns)
            floored = batch.interventions * (returns > 0).float()
            floor_loss = ((torch.relu(returns - qs) * floored) ** 2).mean()
            loss = loss + config.critic_return_floor * floor_loss
            info.update(critic_floor_loss=floor_loss.detach(), critic_floor_fraction=floored.mean())
        if self.task_critic is not None:
            task_qs = self.task_critic(batch.observations, batch.actions)
            task_loss = ((task_qs - self._task_targets(batch, self.task_target_critic)) ** 2).mean()
            loss = loss + task_loss
            info.update(task_critic_loss=task_loss.detach(), task_q=task_qs.detach().mean())
        if self.optimistic_critic is not None:
            optimistic_qs = self.optimistic_critic(batch.observations, batch.actions)
            optimistic_loss = ((optimistic_qs - optimistic_target_q) ** 2).mean()
            loss = loss + optimistic_loss
            # Mean optimistic-minus-task gap, separately on intervention and
            # other transitions (each 0 when the minibatch has none).
            gap = (optimistic_qs - qs).detach().mean(dim=0)
            flags = batch.interventions
            num_flagged = flags.sum()
            info.update(
                optimistic_critic_loss=optimistic_loss.detach(),
                optimistic_q=optimistic_qs.detach().mean(),
                gap_intervention=(gap * flags).sum() / num_flagged.clamp(min=1),
                gap_other=(gap * (1 - flags)).sum() / (flags.numel() - num_flagged).clamp(min=1),
            )
        # Zeroing in place keeps gradient buffers at fixed addresses, which
        # CUDA graph replay relies on.
        self.critic_optimizer.zero_grad(set_to_none=False)
        loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_critic.parameters()),
                list(self.critic.parameters()),
                config.tau,
            )
            if self.task_critic is not None:
                torch._foreach_lerp_(
                    list(self.task_target_critic.parameters()),
                    list(self.task_critic.parameters()),
                    config.tau,
                )
        return info

    def _critics(self) -> list:
        """The critics; the last is the one the actor maximizes (Q-OIL's
        optimistic critic, or RLPD's task critic)."""
        if self.optimistic_critic is None:
            return [self.critic]
        return [self.critic, self.optimistic_critic]

    def _actor_loss_terms(
        self, observations: torch.Tensor, bc_batch: Optional[Batch], weights: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """The actor loss split into its weighted terms, which sum to it, and
        the log-probabilities of the sampled actions. weights, if given,
        weigh the states in the Q and entropy terms (a weighted mean)."""
        actions, log_probs = self.actor.sample(observations)
        q = self._critics()[-1](observations, actions).mean(dim=0)
        temperature = self.log_temp.exp().detach()
        if weights is None:
            weights = torch.ones_like(q)
        total = weights.sum().clamp(min=1)
        rl = self.config.actor_rl_weight
        terms = {"q": -rl * (weights * q).sum() / total, "entropy": rl * (weights * temperature * log_probs).sum() / total}
        if self.config.bc_weight > 0:
            mean, std = self.actor(bc_batch.observations)
            targets = bc_batch.actions
            if self.idm is not None and self.config.idm_targets:
                with torch.no_grad():
                    targets = self.idm(torch.cat([bc_batch.observations, bc_batch.next_observations], dim=-1))
            per_sample = _bc_per_sample(self.config, mean, std, targets)
            # Averaged over the whole batch, not the cloned rows. In Q-OIL's
            # intervention buffer every row has bc = 1, except the all-zero rows
            # sampled before the first intervention, which this drops. For
            # PHASE, BC's effective weight is bc_weight times the BC share of
            # the batch, which shrinks as data accumulates.
            bc_row_weights = self.bc_weights(bc_batch)
            if self.config.bc_per_cloned_row:
                bc_loss = (bc_row_weights * per_sample).sum() / (bc_row_weights > 0).sum().clamp(min=1)
            else:
                bc_loss = (bc_row_weights * per_sample).mean()
            terms["bc"] = self.config.bc_weight * bc_loss
        return terms, log_probs

    def _advantages(self, bc_batch: Batch) -> torch.Tensor:
        """Per critic member (rows of the result), each row's Q of the human
        action minus Q of the policy's mean action; no gradient."""
        with torch.no_grad():
            critic = self._critics()[-1]
            observations = bc_batch.observations
            return critic(observations, bc_batch.actions) - critic(
                observations, self.actor.mode(observations)
            )

    def _eligible(self, bc_batch: Batch) -> torch.Tensor:
        """1 on the rows advantage or meta weighting may clone, else 0."""
        human = bc_batch.interventions if self.config.bc_eligibility == "interventions" else bc_batch.bc
        if self.config.allocator_inputs == "takeover":
            # The allocator's inputs exist only once the takeover has ended.
            human = human * (bc_batch.takeover_steps > 0).float()
        if self.config.sil == "all":
            # Human actions too only if what followed beat the critic's
            # expectation (NaN gaps, of unfinished episodes, never pass), but
            # all of them during the meta warm-up, while the critic knows too
            # little to judge and successes are rare.
            learning = (self.meta_updates >= self.config.meta_warmup_steps).float()
            passed = (self._sil_gaps(bc_batch) > self.config.sil_margin).float()
            human = human * torch.maximum(1.0 - learning, passed)
        if self.config.bc_progress:
            # Robot progress moves only once the allocator learns: during the
            # warm-up its weights are all 1, so it would clone every move that
            # counts as progress, including drifts toward stuck takeover spots.
            learning = (self.meta_updates >= self.config.meta_warmup_steps).float()
            return torch.maximum(human, learning * self._progress_rows(bc_batch))
        return human

    def _progress_gains(self, bc_batch: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each row's change in closeness to the human-visited states (the
        shaping support) and to D_good over its transition; no gradient."""
        with torch.no_grad():
            states = torch.cat([bc_batch.observations, bc_batch.next_observations])
            num = len(bc_batch.observations)
            human_before, human_after = self.closeness(states).split(num)
            good_before, good_after = self.good_closeness(states).split(num)
            return human_after - human_before, good_after - good_before

    def _progress_rows(self, bc_batch: Batch) -> torch.Tensor:
        """1 on the robot's own transitions (online rows, after the first
        demo_rows, not human-controlled) that got closer to progress_target
        by more than progress_margin (all of them for "any"); no gradient."""
        online = (torch.arange(len(bc_batch.interventions), device=bc_batch.interventions.device) >= self.demo_rows)
        robot = online.float() * (1.0 - bc_batch.interventions)
        if self.config.sil == "inputs":
            return robot
        if self.config.sil != "off":
            return robot * (self._sil_gaps(bc_batch) > self.config.sil_margin).float()
        if self.config.progress_target == "any":
            return robot
        human_gain, good_gain = self._progress_gains(bc_batch)
        gain = {"human": human_gain, "good": good_gain, "either": torch.maximum(human_gain, good_gain)}[
            self.config.progress_target
        ]
        return robot * (gain > self.config.progress_margin).float()

    def _sil_gaps(self, bc_batch: Batch) -> torch.Tensor:
        """Each row's collected return minus the critic's value of its state
        (the mean over critics of Q at the policy's mean action); NaN where the
        return is unknown. No gradient."""
        with torch.no_grad():
            observations = bc_batch.observations
            # The collected return is task reward only, but under meta_shaping
            # the main critic's values are shifted by the learned shaping
            # potential c(s) Phi(s), so compare with the task critic.
            critic = self.task_critic if self.task_critic is not None else self._critics()[-1]
            value = critic(observations, self.actor.mode(observations)).mean(dim=0)
            return bc_batch.returns - value

    def _meta_bc_weights(self, bc_batch: Batch) -> torch.Tensor:
        """Eligibility times the allocator's weights (with gradient to the
        allocator). With bc_normalize_weights they are rescaled to average 1
        over the eligible rows: a fixed cloning budget the allocator can only
        move between rows, not raise everywhere."""
        eligible = self._eligible(bc_batch)
        weights = eligible * self._allocator_weights(bc_batch)
        if self.config.bc_normalize_weights:
            weights = weights * eligible.sum().clamp(min=1) / weights.sum().clamp(min=1e-6)
        return weights

    def _progress_kinds(self, bc_batch: Batch, robot_weights: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Where the cloned robot moves led: the share of their BC weight on
        moves that got closer to D_good, and on moves that got closer only to
        human-visited states (for example toward stuck takeover spots)."""
        with torch.no_grad():
            human_gain, good_gain = self._progress_gains(bc_batch)
            margin = self.config.progress_margin
            toward_good = (good_gain > margin).float()
            only_human = (human_gain > margin).float() * (1.0 - toward_good)
            total = robot_weights.sum().clamp(min=1e-6)
            return {
                "robot_bc_toward_good": (robot_weights * toward_good).sum() / total,
                "robot_bc_only_toward_human": (robot_weights * only_human).sum() / total,
            }

    def _allocator_weights(self, bc_batch: Batch) -> torch.Tensor:
        """The allocator's weight for each row, with gradient to its weights."""
        if self.config.allocator_inputs == "takeover":
            # The same for every row of a takeover, so they share one weight.
            # (The per-row extras below are excluded at construction.)
            inputs = [bc_batch.takeover_start, bc_batch.takeover_end, torch.log1p(bc_batch.takeover_steps)[:, None]]
        else:
            advantages = self._advantages(bc_batch)
            inputs = [bc_batch.observations, bc_batch.actions, advantages.mean(0)[:, None], advantages.std(0)[:, None]]
        if self.shaping_net is not None and self.config.meta_hints:
            # Where PHASE would clone or shape: closeness to the shaping
            # support, and the row's recovery label.
            inputs += [self.potential(bc_batch.observations)[:, None], bc_batch.bc[:, None]]
        if self.config.bc_progress or self.config.allocator_progress_input:
            human_gain, good_gain = self._progress_gains(bc_batch)
            if self.config.bc_progress:
                # Human (1) or the robot's own (0).
                inputs.append(bc_batch.interventions[:, None])
            # Where the row's move led.
            inputs += [human_gain[:, None], good_gain[:, None]]
        if self.config.allocator_dgood_input:
            # How close the state already is to D_good (not only the change).
            inputs += [self.good_closeness(bc_batch.observations)[:, None],
                       (self.region(bc_batch.observations).clamp(max=10.0) / 10.0)[:, None]]
        if self.config.sil != "off":
            # The return the row actually led to, how much better than the
            # critic expected that was, and whether it is known yet (0s if not).
            known = (~torch.isnan(bc_batch.returns)).float()
            inputs += [torch.nan_to_num(bc_batch.returns, nan=0.0)[:, None],
                       torch.nan_to_num(self._sil_gaps(bc_batch), nan=0.0).clamp(-10.0, 10.0)[:, None],
                       known[:, None]]
        logits = self.allocator(torch.cat(inputs, dim=-1)).squeeze(-1)
        low, high = self.config.bc_weight_min, self.config.bc_weight_max
        return low + (high - low) * torch.sigmoid(logits)

    def _update_meta(self, batch: Batch, bc_batch: Batch, held_out: torch.Tensor) -> Dict[str, torch.Tensor]:
        """One meta-gradient step on the allocator, and under meta_shaping on
        the shaping-scale network (see AgentConfig). batch is the critic
        minibatch the actor trains on; held_out are other states."""
        config = self.config
        critic = self._critics()[-1]
        actor_params = dict(self.actor.named_parameters())
        weights = self._meta_bc_weights(bc_batch)
        mean, std = torch.func.functional_call(self.actor, actor_params, (bc_batch.observations,))
        inner = config.bc_weight * (weights * _bc_per_sample(config, mean, std, bc_batch.actions)).mean()
        if config.meta_inner_rl:
            inner = inner - self._virtual_q(critic, actor_params, batch.observations)
        info = {}
        if self.shaping_net is None:
            critic.requires_grad_(False)
        else:
            # A virtual critic step on the shaped TD loss, so the shaping
            # scales reach the objective through the critic the actor follows.
            critic_params = dict(critic.named_parameters())
            targets = self._task_targets(batch) + self._shaping_reward(batch)
            qs = torch.func.functional_call(critic, critic_params, (batch.observations, batch.actions))
            td_loss = ((qs - targets) ** 2).mean()
            critic_grads = torch.autograd.grad(td_loss, list(critic_params.values()), create_graph=True)
            virtual_critic = {
                name: param - config.meta_inner_lr * grad
                for (name, param), grad in zip(critic_params.items(), critic_grads)
            }
            policy_mean, _ = torch.func.functional_call(self.actor, actor_params, (batch.observations,))
            virtual_q = torch.func.functional_call(
                critic, virtual_critic, (batch.observations, torch.tanh(policy_mean))
            )
            inner = inner - virtual_q.mean()
            with torch.no_grad():
                scales = self._shaping_scales(batch.observations, self.potential(batch.observations))
            info.update(shaping_scale_mean=scales.mean(), shaping_scale_std=scales.std())
            if self.config.shaping_scale_bins:
                band_scales = self.config.shaping_scale_max * torch.sigmoid(self.shaping_net.weight.detach().squeeze(-1))
                info.update({f"shaping_scale_band{k}": band_scales[k] for k in range(len(band_scales))})
        virtual_actor = _virtual_step(actor_params, inner, config.meta_inner_lr, config.meta_direction_only)
        for _ in range(config.meta_unroll_steps - 1):
            mean, std = torch.func.functional_call(self.actor, virtual_actor, (bc_batch.observations,))
            inner = config.bc_weight * (weights * _bc_per_sample(config, mean, std, bc_batch.actions)).mean()
            if config.meta_inner_rl:
                inner = inner - self._virtual_q(critic, virtual_actor, batch.observations)
            virtual_actor = _virtual_step(virtual_actor, inner, config.meta_inner_lr, config.meta_direction_only)
        virtual_mean, _ = torch.func.functional_call(self.actor, virtual_actor, (held_out,))
        # Graded by the task-only critic when there is one, which shaping
        # cannot inflate; pessimistically with meta_grade_lcb.
        grader = self.task_critic if self.task_critic is not None else critic
        graded = grader(held_out, torch.tanh(virtual_mean))
        if config.meta_grade_lcb > 0:
            objective = (graded.mean(dim=0) - config.meta_grade_lcb * graded.std(dim=0)).mean()
        else:
            objective = graded.mean()
        meta_params = [p for group in self.allocator_optimizer.param_groups for p in group["params"]]
        self.allocator_optimizer.zero_grad(set_to_none=False)
        # inputs= leaves the critic's and actor's own gradients untouched.
        # During the warm-up the gradient is zero, which leaves Adam's
        # parameters unchanged (its first moment stays zero).
        learning = (self.meta_updates >= config.meta_warmup_steps).float()
        (-objective * learning).backward(inputs=meta_params)
        self.meta_updates += 1
        self.allocator_optimizer.step()
        critic.requires_grad_(True)
        return {"meta_objective": objective.detach(), **info}

    def _outcome_targets(self, bc_batch: Batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each row's target log-weight, whether its return is known, and its
        gap (see AgentConfig.allocator_objective); no gradient."""
        config = self.config
        with torch.no_grad():
            observations = bc_batch.observations
            critic = self._critics()[-1]
            value = critic(observations, self.actor.mode(observations)).mean(dim=0)
            estimate = critic(observations, bc_batch.actions).mean(dim=0) - value
            known = ~torch.isnan(bc_batch.returns)
            gap = torch.where(known, torch.nan_to_num(bc_batch.returns) - value, estimate)
            eligible = self._eligible(bc_batch)
            count = eligible.sum().clamp(min=1)
            mean = (eligible * gap).sum() / count
            spread = torch.sqrt((eligible * (gap - mean) ** 2).sum() / count).clamp(min=1e-3)
            limit = math.log(config.bc_weight_max)
            floor = math.log(max(config.bc_weight_min, 1.0 / config.bc_weight_max))
            target = (gap / (config.outcome_beta * spread)).clamp(-limit, limit).clamp(min=floor)
            return target, known, gap

    def _update_allocator_outcome(self, bc_batch: Batch) -> Dict[str, torch.Tensor]:
        """One regression step of the allocator's log-weights onto the outcome
        targets, over the candidate rows (no virtual steps)."""
        target, known, gap = self._outcome_targets(bc_batch)
        eligible = self._eligible(bc_batch)
        log_weights = torch.log(self._allocator_weights(bc_batch).clamp(min=1e-6))
        loss = (eligible * (log_weights - target) ** 2).sum() / eligible.sum().clamp(min=1)
        meta_params = [p for group in self.allocator_optimizer.param_groups for p in group["params"]]
        self.allocator_optimizer.zero_grad(set_to_none=False)
        loss.backward(inputs=meta_params)
        self.allocator_optimizer.step()
        self.meta_updates += 1
        count = eligible.sum().clamp(min=1)
        return {
            "allocator_loss": loss.detach(),
            "outcome_known_fraction": (eligible * known.float()).sum() / count,
            "outcome_gap_mean": (eligible * gap).sum() / count,
            "outcome_target_weight_mean": (eligible * target.exp()).sum() / count,
        }

    def _virtual_q(self, critic, actor_params: Dict[str, torch.Tensor], observations: torch.Tensor) -> torch.Tensor:
        """The actor's Q term, scaled like in its loss, for a virtual actor:
        the critics' mean Q of its mean action."""
        mean, _ = torch.func.functional_call(self.actor, actor_params, (observations,))
        return self.config.actor_rl_weight * critic(observations, torch.tanh(mean)).mean()

    def _takeover_outcome(self, bc_batch: Batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For bc_weighting="takeover_outcome": 1 on the rows it may clone, 1
        on those of them that are scored (their episode has ended), and each
        row's score, the sum of its signals' z-scores over the scored rows (0
        on the others). No gradient."""
        config = self.config
        with torch.no_grad():
            eligible = self._eligible(bc_batch)
            scored = eligible * (~torch.isnan(bc_batch.returns)).float()
            signals = []
            if "success" in config.takeover_outcome_signals:
                signals.append((torch.nan_to_num(bc_batch.returns) > 0).float())
            if "progress" in config.takeover_outcome_signals:
                # A takeover's columns are written when it ends, at the latest
                # with its episode's returns; rows without them are not scored.
                scored = scored * (bc_batch.takeover_steps > 0).float()
                start = self.region(bc_batch.takeover_start).clamp(max=10.0)
                end = self.region(bc_batch.takeover_end).clamp(max=10.0)
                signals.append(start - end)
            if "standing" in config.takeover_outcome_signals:
                scored = scored * (bc_batch.takeover_steps > 0).float()
                signals.append(self.standings(bc_batch.takeover_end)[0] - self.standings(bc_batch.takeover_start)[0])
            count = scored.sum().clamp(min=1)
            score = torch.zeros_like(scored)
            for signal in signals:
                mean = (scored * signal).sum() / count
                spread = torch.sqrt((scored * (signal - mean) ** 2).sum() / count).clamp(min=1e-3)
                score = score + scored * (signal - mean) / spread
            return eligible, scored, score

    def _takeover_outcome_weights(self, bc_batch: Batch) -> torch.Tensor:
        eligible, _, score = self._takeover_outcome(bc_batch)
        limit = math.log(self.config.bc_weight_max)
        # Unscored rows have score 0, so they weigh 1.
        weights = eligible * torch.exp((score / self.config.outcome_beta).clamp(-limit, limit))
        if self.config.bc_normalize_weights:
            weights = weights * eligible.sum().clamp(min=1) / weights.sum().clamp(min=1e-6)
        return weights

    def bc_weights(self, bc_batch: Batch) -> torch.Tensor:
        """Each row's weight in the BC term (see AgentConfig.bc_weighting)."""
        if self.config.bc_weighting == "label":
            return bc_batch.bc
        if self.config.bc_weighting == "takeover_outcome":
            return self._takeover_outcome_weights(bc_batch)
        if self.config.bc_weighting in ("need", "recall"):
            human = bc_batch.interventions
            with torch.no_grad():
                # A human action weighs 1, or its raised cloning weight (bc above 1).
                weights = human * bc_batch.bc.clamp(min=1.0)
                if self.config.bc_weighting == "need":
                    weights = human * (1.0 - self.standings(bc_batch.observations)[1])
                    if self.config.bc_normalize_weights:
                        weights = weights * human.sum().clamp(min=1) / weights.sum().clamp(min=1e-6)
                if self.config.recall_weight > 0:
                    own_successes = (bc_batch.bc > 0).float() * (1.0 - human)
                    troubled = 1.0 - torch.exp(-self.recent_failures(bc_batch.observations))
                    weights = weights + self.config.recall_weight * own_successes * troubled
            return weights
        if self.config.bc_weighting == "success":
            # NaN returns (the episode is still running) count as not succeeded.
            return self._eligible(bc_batch) * (torch.nan_to_num(bc_batch.returns) > 0).float()
        if self.config.bc_weighting == "reference_advantage":
            with torch.no_grad():
                observations = bc_batch.observations
                own = self.reference_q(observations, self.actor.mode(observations))
                better = self.reference_q(observations, bc_batch.actions) > own
                return self._eligible(bc_batch) * better.float()
        if self.config.bc_weighting == "idm":
            return bc_batch.interventions  # every filled row of the human-step buffer
        if self.config.bc_weighting == "progress":
            rows = self._progress_rows(bc_batch)
            return torch.maximum(rows, bc_batch.bc) if self.config.progress_with_bc_labels else rows
        if self.config.bc_weighting == "meta":
            with torch.no_grad():
                return self._meta_bc_weights(bc_batch)
        with torch.no_grad():
            advantages = self._advantages(bc_batch)
            pessimistic = advantages.mean(dim=0) - self.config.bc_agreement_k * advantages.std(dim=0)
            eligible = self._eligible(bc_batch)
            weights = eligible * torch.exp(pessimistic / self.config.bc_temperature).clamp(
                max=self.config.bc_weight_max
            )
            if self.config.bc_normalize_weights:
                mean_weight = weights.sum() / eligible.sum().clamp(min=1)
                weights = weights / mean_weight.clamp(min=1e-6)
        return weights

    def _update_actor(
        self, observations: torch.Tensor, bc_batch: Optional[Batch], weights: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        critics = self._critics()
        # The critics are fixed here; this skips computing their parameter gradients.
        for critic in critics:
            critic.requires_grad_(False)
        terms, log_probs = self._actor_loss_terms(observations, bc_batch, weights)
        actor_loss = sum(terms.values())
        self.actor_optimizer.zero_grad(set_to_none=False)
        actor_loss.backward()
        self.actor_optimizer.step()
        for critic in critics:
            critic.requires_grad_(True)
        info = {
            "actor_loss": actor_loss.detach(),
            "actor_q": -terms["q"].detach(),
            "entropy": -log_probs.detach().mean() if weights is None
            else -(weights * log_probs.detach()).sum() / weights.sum().clamp(min=1),
        }
        if "bc" in terms:
            info["bc_loss"] = terms["bc"].detach() / self.config.bc_weight  # unweighted
            if self.config.bc_weighting == "label":
                info["batch_bc_fraction"] = (bc_batch.bc > 0).float().mean()
            elif self.config.bc_weighting == "progress":
                robot_rows, weights = self._progress_rows(bc_batch), self.bc_weights(bc_batch)
                info["batch_bc_fraction"] = weights.mean()
                if self.config.progress_with_bc_labels:
                    # The robot's moves' share of everything cloned.
                    info["robot_bc_share"] = robot_rows.sum() / weights.sum().clamp(min=1e-6)
                info.update(self._progress_kinds(bc_batch, robot_rows))
            elif self.config.bc_weighting in ("need", "recall"):
                human, weights = bc_batch.interventions, self.bc_weights(bc_batch)
                info.update(
                    batch_bc_fraction=human.mean(),
                    # The human actions' mean weight, and the robot's own
                    # recalled actions' share of all BC weight.
                    bc_mean_weight=(weights * human).sum() / human.sum().clamp(min=1),
                    robot_bc_share=(weights * (1.0 - human)).sum() / weights.sum().clamp(min=1e-6),
                )
            elif self.config.bc_weighting == "idm":
                info["batch_bc_fraction"] = bc_batch.interventions.mean()
                if self.config.idm_targets:
                    with torch.no_grad():
                        inferred = self.idm(torch.cat([bc_batch.observations, bc_batch.next_observations], dim=-1))
                        gap = ((inferred - bc_batch.actions.clamp(-1.0, 1.0)) ** 2).sum(-1)
                    # How far the inferred actions are from the human's own.
                    info["idm_human_gap"] = (bc_batch.interventions * gap).sum() / bc_batch.interventions.sum().clamp(min=1)
            else:
                flags = self._eligible(bc_batch)
                weights = self.bc_weights(bc_batch)
                num_flagged = flags.sum().clamp(min=1)
                mean_weight = weights.sum() / num_flagged
                info.update(
                    batch_bc_fraction=flags.mean(),
                    # Over the intervention rows: the BC weights' mean and
                    # spread, and the share cloned more strongly than uniform
                    # BC would.
                    bc_mean_weight=mean_weight,
                    bc_weight_std=((flags * (weights - mean_weight) ** 2).sum() / num_flagged).sqrt(),
                    bc_upweighted_fraction=(flags * (weights > 1)).sum() / num_flagged,
                )
                if self.config.bc_weighting == "takeover_outcome":
                    _, scored, _ = self._takeover_outcome(bc_batch)
                    succeeded = scored * (torch.nan_to_num(bc_batch.returns) > 0).float()
                    info.update(
                        # Of the human rows: the share whose episode has ended,
                        # and of those, the share whose episode succeeded.
                        takeover_scored_fraction=scored.sum() / num_flagged,
                        takeover_success_fraction=succeeded.sum() / scored.sum().clamp(min=1),
                    )
                if self.config.bc_progress:
                    robot_weights = weights * (1.0 - bc_batch.interventions)
                    # The robot's moves' share of all BC weight, and where they led.
                    info["robot_bc_share"] = robot_weights.sum() / weights.sum().clamp(min=1e-6)
                    info.update(self._progress_kinds(bc_batch, robot_weights))
        return info

    def actor_gradient_norms(
        self, observations: torch.Tensor, bc_batch: Optional[Batch] = None
    ) -> Dict[str, torch.Tensor]:
        """The L2 norm of each actor-loss term's gradient over the actor's
        weights, on one batch: how hard each term pushes the policy. Unlike
        the loss values, these ignore constants such as BC's tanh correction,
        log(1 - a^2), which depends only on bc_action_eps for saturated
        actions. Draws random numbers but changes no weights."""
        critics = self._critics()
        for critic in critics:
            critic.requires_grad_(False)
        terms, _ = self._actor_loss_terms(observations, bc_batch)
        params = list(self.actor.parameters())
        norms = {}
        for name, term in terms.items():
            # allow_unused: MSE BC never touches the log-std weights.
            grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            norms[f"actor_grad_norm_{name}"] = torch.linalg.vector_norm(
                torch.cat([g.flatten() for g in grads if g is not None])
            )
        for critic in critics:
            critic.requires_grad_(True)
        return norms

    def _update_temperature(self, entropy: torch.Tensor) -> Dict[str, torch.Tensor]:
        temperature = self.log_temp.exp()
        temp_loss = temperature * (entropy - self.target_entropy)
        self.temp_optimizer.zero_grad(set_to_none=False)
        temp_loss.backward()
        self.temp_optimizer.step()
        return {"temperature": temperature.detach(), "temperature_loss": temp_loss.detach()}

    def checkpoint(self) -> dict:
        return {
            # What from_checkpoint needs to rebuild the agent.
            "config": dataclasses.asdict(self.config),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "model": self.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temp_optimizer": self.temp_optimizer.state_dict(),
            # For --resume_from: the meta allocator's optimizer and warm-up count.
            **({"allocator_optimizer": self.allocator_optimizer.state_dict(),
                "meta_updates": int(self.meta_updates)} if self.allocator is not None else {}),
        }

    def restore_training_state(self, checkpoint: dict, updates_so_far: int):
        """Loads a checkpoint's model and optimizer states to continue
        training. Checkpoints from before the allocator's state was saved get
        a fresh allocator optimizer and updates_so_far as its warm-up count."""
        self.load_state_dict(checkpoint["model"])
        for name in ("actor_optimizer", "critic_optimizer", "temp_optimizer"):
            getattr(self, name).load_state_dict(checkpoint[name])
        if self.allocator is not None:
            if "allocator_optimizer" in checkpoint:
                self.allocator_optimizer.load_state_dict(checkpoint["allocator_optimizer"])
            self.meta_updates.fill_(checkpoint.get("meta_updates", updates_so_far))


def capture_cuda_graph(
    step: Callable[[], Dict[str, torch.Tensor]], num_warmup: int = 3
) -> Callable[[], Dict[str, torch.Tensor]]:
    """Records step's GPU work once; the returned function replays it.

    Replaying skips Python and per-kernel launch costs, which dominate RLPD's
    small networks. step must take no inputs from the host, keep tensor shapes
    fixed and never wait on the GPU (no .item(), no data-dependent shapes).
    Recording first runs step num_warmup times, as CUDA requires, and those
    runs are real updates. Each replay overwrites the returned tensors.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(num_warmup):
            step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()

    def replay():
        graph.replay()
        return outputs

    return replay
