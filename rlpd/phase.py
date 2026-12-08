"""PHASE: split each human intervention into a recovery part, whose actions
are behavior-cloned, and a cruise part, whose states become centers of a
shaping potential (PHASE_Algorithmic_Contribution.md, Algorithm).

An intervention is labeled once, when it ends, against D_good: the demo
states plus the robot-controlled states from which an episode went on to
succeed with no further intervention. Distances are Euclidean in a few task
features, each divided by its standard deviation over the demo states.
"""

from dataclasses import dataclass
from typing import Callable, Dict, NamedTuple, Optional, Tuple

import numpy as np
import torch

# Unfilled rows of a FeatureSet sit here, so they are never a nearest
# neighbor and contribute exp(-huge) = 0 to the potential.
_FAR = 1e6
# Floor on a feature's demo standard deviation, in its raw units (meters),
# so a near-constant feature cannot make tiny differences look far apart.
_MIN_FEATURE_STD = 1e-3
# Queries scan at least this many rows of a FeatureSet (see FeatureSet.active).
_MIN_ACTIVE_ROWS = 1024


@dataclass
class PhaseConfig:
    # Label each intervention and train on the labels: BC on recovery actions
    # (weight --bc_weight, loss --bc_loss) and shaping toward cruise states.
    phase: bool = False
    # epsilon, the switch threshold, as a multiple of a demo distance in
    # feature space, chosen by epsilon_reference:
    # "demo_spacing": the median distance from a demo state to the nearest
    #   other demo state, about one control step (usually the same demo's
    #   next state);
    # "cross_demo": the median distance to the nearest state of a different
    #   demo, i.e. how far apart separate good routes run. 2 demo spacings are
    #   1.3 cross-demo distances on Lift but 0.57 on Can, where they left 81%
    #   of interventions never back near D_good; 1.3 cross-demo distances
    #   carry Lift's threshold over to other tasks.
    epsilon_multiple: float = 2.0
    epsilon_reference: str = "demo_spacing"
    # c: the potential's height at a shaping center (the task reward is 10).
    shaping_scale: float = 1.0
    # sigma, the potential's kernel width, as a multiple of epsilon. The
    # write-up ties them (1.0). At epsilon = 2 demo spacings, about two
    # control steps, the potential then rises from 0 to c within a few steps,
    # which made the critic's targets jagged; a larger multiple smooths it
    # without changing the labels.
    kernel_width_multiple: float = 1.0
    # A charge for being far from D_good (the demos and the robot's own states
    # that led to success), in the critic's reward: each step costs leave_cost
    # per epsilon that the state it reaches lies beyond leave_margin epsilons
    # from D_good, up to leave_cap epsilons. Unlike the potential it is not
    # refunded on the way back, so time spent outside costs and heading back
    # is cheaper than staying out; inside the margin exploring is free. D_good
    # grows with the robot's successes, so a new route is charged only until
    # it has worked. 0 is off. (The task pays 10 at success.)
    leave_cost: float = 0.0
    leave_margin: float = 2.0
    leave_cap: float = 5.0
    # The robot's local success rate, Phase.standing(): among its own past
    # states near a state, the share from which it went on to succeed without
    # further help. Successes: its states after the last takeover of an
    # episode that succeeded, and that episode's final state. Failures: its
    # states after the last takeover of an episode that failed. Its states
    # before a takeover count as standing_takeover_weight of a failure each:
    # the human judged it needed help, but nobody saw what it would have done
    # (the simulated supervisors step into about half the episodes that would
    # have succeeded alone, hence 0.5). If the human then gives the episode
    # up, they count as full failures (the robot is the only thing that moves
    # the object, so it caused that state).
    # "Near" is a kernel one cross-demo spacing wide. standing_prior is the
    # weight of one imagined failure everywhere, so a state far from the whole
    # record reads 0. The recent reading weighs evidence by its age, halving
    # every standing_half_life episodes, and falls back on the all-time
    # reading where recent evidence is thin.
    standing_prior: float = 1.0
    standing_half_life: float = 50.0
    standing_takeover_weight: float = 0.5
    # Which human actions are cloned and which states become shaping centers:
    # "first_return" (the write-up): clone up to the first state near D_good,
    #   shape from there to the handback, even where the human drifts away
    #   again (on Lift most splits do);
    # "per_state": clone each action taken far from D_good, and make each
    #   state near D_good a shaping center.
    # "recover_and_finish": as "first_return", and in a takeover that ends
    #   with the task's success also clone its last finish_steps actions (0:
    #   all of them): the recovery and the finish, but not what the human did
    #   in between while already back near D_good.
    # Controls, which ignore D_good: "all" clones every action and makes
    # every state after the takeover a center (the write-up's BC-all +
    # shape-all; with --shaping_scale=0, BC-all alone); "random" clones each
    # action with probability random_bc_fraction and makes the states of the
    # other steps (and the handback state) centers, to match another rule's
    # amount of BC without its placement.
    label_rule: str = "first_return"
    random_bc_fraction: float = 0.7
    finish_steps: int = 0
    # A control for "recover_and_finish": "scattered" clones, in a takeover
    # that ends with success, as many extra actions as "end" would (its last
    # finish_steps), but picked at random among those the recovery left
    # uncloned. The same takeovers and the same amount of cloning, so a
    # difference from "end" is due to where in the takeover the actions are.
    finish_placement: str = "end"
    # For label_rule="first_return": interventions whose takeover state is
    # near D_good are shaped (centers s_1..s_K) instead of cloned in full.
    on_route_shape_only: bool = False
    # A run of fewer than this many consecutive states on one side of epsilon
    # takes the side of the run before it, so brief touches of D_good (or
    # brief excursions from it) do not switch the labels. 1 is off.
    hysteresis_steps: int = 1
    # Every state after the takeover becomes a shaping center, whatever the
    # rule; the BC labels still follow label_rule. For the learned version
    # (--meta_shaping): its per-state scale then decides where shaping counts
    # among all intervention states, and the rule's labels are only an input
    # to its BC weights, so neither side of the split is imposed.
    shape_all_interventions: bool = False
    # Shaping centers join the support only once their episode has gone on to
    # succeed (decided when it ends); those of episodes that did not are
    # dropped. The support then holds the human-visited states that led to
    # success, as targets for progress self-imitation (--bc_weighting=progress)
    # or shaping.
    support_on_success: bool = False
    # Oracle controls: they use ground truth a real system would not have, to
    # measure how much choosing what to clone could gain at best. Both only
    # remove BC labels the rule gave (shaping centers are unaffected); with
    # both, an action must pass both.
    # oracle_correctors: only actions by these correctors (indices into
    # --corrector) are cloned; empty is off. Chooses whose takeovers to copy.
    # oracle_advantage: only human actions that the reference critic
    # (--progress_reference, a well-trained agent) values above the learner's
    # own mean action in that state are cloned. Chooses which steps to copy.
    oracle_correctors: Tuple[int, ...] = ()
    oracle_advantage: bool = False


def lift_features(observations: torch.Tensor) -> torch.Tensor:
    """Lift's task features from flattened observations (env.OBS_KEYS order):
    the cube-minus-end-effector vector, gripper width and cube height.
    Relative position, not absolute, since the cube's placement is random."""
    cube_height = observations[..., 2:3]
    cube_from_eef = observations[..., 7:10]  # object-state's gripper_to_cube_pos
    finger_qpos = observations[..., 17:19]
    gripper_width = finger_qpos[..., :1] - finger_qpos[..., 1:]
    return torch.cat([cube_from_eef, gripper_width, cube_height], dim=-1)


def can_features(observations: torch.Tensor) -> torch.Tensor:
    """Can's task features, chosen as for Lift: the can-minus-end-effector
    vector, gripper width, and the can's position, which measures progress
    toward the target bin (fixed in place, unlike the can's start). Built from
    world positions: object-state's own relative entries (0:7) are in the
    gripper's frame and read 0 right after a reset."""
    can_position = observations[..., 7:10]  # object-state's Can_pos
    eef_position = observations[..., 14:17]
    finger_qpos = observations[..., 21:23]
    gripper_width = finger_qpos[..., :1] - finger_qpos[..., 1:]
    return torch.cat([can_position - eef_position, gripper_width, can_position], dim=-1)


def square_features(observations: torch.Tensor) -> torch.Tensor:
    """Square's task features, chosen as for Lift and Can: the
    nut-minus-end-effector vector, gripper width, and the nut relative to its
    goal, the fixed square peg: its position and its rotation about the
    vertical axis, as cos and sin of 4 times the yaw (the hole is square, so
    turns by 90 degrees fit alike). Built from world positions; the
    observation layout is Can's (object-state 0:14 with SquareNut_pos at
    7:10 and SquareNut_quat, x y z w, at 10:14; end effector 14:17;
    fingers 21:23)."""
    nut_position = observations[..., 7:10]
    x, y, z, w = observations[..., 10:14].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    eef_position = observations[..., 14:17]
    finger_qpos = observations[..., 21:23]
    gripper_width = finger_qpos[..., :1] - finger_qpos[..., 1:]
    return torch.cat(
        [
            nut_position - eef_position,
            gripper_width,
            nut_position,
            torch.stack([torch.cos(4 * yaw), torch.sin(4 * yaw)], dim=-1),
        ],
        dim=-1,
    )


TASK_FEATURES: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "lift": lift_features,
    "can": can_features,
    "square": square_features,
}


class FeatureSet:
    """A fixed-capacity set of feature vectors on the device, for nearest-
    neighbor queries. Its tensor never moves, so a CUDA graph that reads it
    sees later additions.

    Queries scan only the first `active` rows, a power of two (at least
    _MIN_ACTIVE_ROWS) that covers the filled ones, so their cost follows the
    set's size rather than its capacity. A CUDA graph fixes the scanned
    length when it is recorded, so record it again when `active` changes.
    """

    def __init__(self, capacity: int, dim: int, device: torch.device):
        self.points = torch.full((capacity, dim), _FAR, device=device)
        self._squared_norms = (self.points**2).sum(dim=-1)
        self.stamps = torch.zeros(capacity, device=device)  # when each point was added, on the caller's clock
        self.weights = torch.ones(capacity, device=device)  # how much each point counts in masses()
        self._size = 0
        self.active = min(capacity, _MIN_ACTIVE_ROWS)

    def __len__(self) -> int:
        return self._size

    def add(self, points: torch.Tensor, stamp: float = 0.0, weight: float = 1.0):
        end = self._size + len(points)
        if end > len(self.points):
            # Dropping points would silently change the labels or the potential.
            raise ValueError(f"FeatureSet is full ({len(self.points)} points)")
        self.points[self._size : end] = points
        self._squared_norms[self._size : end] = (points**2).sum(dim=-1)
        self.stamps[self._size : end] = stamp
        self.weights[self._size : end] = weight
        self._size = end
        while self.active < end:
            self.active = min(len(self.points), 2 * self.active)

    def min_distance(self, queries: torch.Tensor) -> torch.Tensor:
        """Distance from each query (rows of a 2-D tensor) to its nearest point;
        about _FAR when the set is empty. Graph-safe: fixed shapes, no host reads."""
        return self._squared_distances(queries).min(dim=-1).values.sqrt()

    def masses(self, queries: torch.Tensor, width: float, now: torch.Tensor,
               half_life: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """For each query, the sum over the points of their weight times
        exp(-d^2 / (2 width^2)), d being its distance to the point: about how
        many points lie within `width` of it. And the same sum with each point counting half as much
        for every half_life since it was added (now: a 0-dim tensor on the
        points' clock). Both 0 when the set is empty. Graph-safe."""
        kernel = torch.exp(-0.5 * self._squared_distances(queries) / width**2)
        weights = self.weights[: self.active]
        fade = torch.pow(0.5, (now - self.stamps[: self.active]) / half_life)
        return kernel @ weights, kernel @ (weights * fade)

    def _squared_distances(self, queries: torch.Tensor) -> torch.Tensor:
        """Squared distance from each query to each of the first `active` rows."""
        # |q - p|^2 = |q|^2 + |p|^2 - 2 q.p, as one matmul over all points:
        # computing the differences directly was about 50x slower. The matmul
        # runs in full float32, since TF32's rounding (about 1e-3 of |q||p|)
        # is large next to the distances near epsilon that decide labels.
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            partial = torch.addmm(
                self._squared_norms[: self.active], queries, self.points[: self.active].T, alpha=-2.0
            )
        finally:
            torch.set_float32_matmul_precision(precision)
        return (partial + (queries**2).sum(dim=-1, keepdim=True)).clamp(min=0.0)


class Label(NamedTuple):
    """How one intervention of K human actions is used. case says where its
    states lie: "on_route" (the takeover state is near D_good), "split" (it is
    not, but a later state is) or "no_return" (no state is)."""

    case: str
    bc: np.ndarray  # (K,) bool: which human actions are cloned
    centers: np.ndarray  # indices tau of the states s_tau added as shaping centers
    # The first state near D_good after the takeover (tau >= 1), else K + 1.
    switch: int
    takeover_potential: float  # Phi(s_0) before this intervention's centers are added


class Phase:
    """D_good, the shaping support and the potential, with the labeling rule."""

    def __init__(
        self,
        config: PhaseConfig,
        task: str,
        demo_observations: torch.Tensor,
        capacity: int,
        discount: float,
        demo_ids: Optional[torch.Tensor] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        """demo_ids gives each demo state's demo (any labels), which
        epsilon_reference="cross_demo" needs; rng draws label_rule="random"'s
        labels."""
        if task not in TASK_FEATURES:
            raise ValueError(f"PHASE has features for {sorted(TASK_FEATURES)}, not {task!r}")
        rules = ("first_return", "per_state", "recover_and_finish", "all", "random")
        if config.finish_steps < 0:
            raise ValueError("finish_steps must be 0 (the whole takeover) or a number of steps")
        if config.finish_placement not in ("end", "scattered"):
            raise ValueError(f"unknown finish_placement {config.finish_placement!r}; use 'end' or 'scattered'")
        if config.finish_placement == "scattered" and (rng is None or config.finish_steps == 0):
            raise ValueError("finish_placement='scattered' needs an rng and finish_steps > 0")
        if config.leave_cost < 0 or config.leave_margin < 0 or config.leave_cap <= 0:
            raise ValueError("need leave_cost >= 0, leave_margin >= 0 and leave_cap > 0")
        if config.label_rule not in rules:
            raise ValueError(f"unknown label_rule {config.label_rule!r}; use one of {rules}")
        if config.label_rule == "random" and rng is None:
            raise ValueError("label_rule='random' needs an rng")
        if config.on_route_shape_only and config.label_rule != "first_return":
            # per_state already shapes, and never clones, every state near D_good.
            raise ValueError("on_route_shape_only applies to label_rule='first_return'")
        if config.hysteresis_steps < 1:
            raise ValueError("hysteresis_steps must be at least 1")
        if config.epsilon_reference not in ("demo_spacing", "cross_demo"):
            raise ValueError(f"unknown epsilon_reference {config.epsilon_reference!r}")
        if config.epsilon_reference == "cross_demo" and demo_ids is None:
            raise ValueError("epsilon_reference='cross_demo' needs demo_ids")
        self.config = config
        self._rng = rng
        self._raw_features = TASK_FEATURES[task]
        self.discount = discount
        self.shaping_scale = config.shaping_scale
        demo_features = self._raw_features(demo_observations)
        # Frozen before training, as are epsilon and c. Centering changes no
        # distance; it keeps the norms small (raw cube height is about 270
        # stds from 0) so the matmul form of the distance stays accurate.
        self.feature_mean = demo_features.mean(dim=0)
        self.feature_std = demo_features.std(dim=0).clamp(min=_MIN_FEATURE_STD)
        demo_features = (demo_features - self.feature_mean) / self.feature_std
        self.demo_spacing = _median_nearest_neighbor_distance(demo_features)
        self.cross_demo_spacing = None
        if demo_ids is not None:
            self.cross_demo_spacing = _median_nearest_neighbor_distance(demo_features, demo_ids)
        reference = (
            self.demo_spacing if config.epsilon_reference == "demo_spacing" else self.cross_demo_spacing
        )
        if not reference > 0:
            # epsilon would be 0 (or undefined with a single demo): nothing is
            # ever near D_good, so every intervention would be cloned in full.
            raise ValueError(f"PHASE's {config.epsilon_reference} is {reference} in these demos")
        self.epsilon = config.epsilon_multiple * reference
        self.kernel_width = config.kernel_width_multiple * self.epsilon

        dim, device = demo_features.shape[1], demo_features.device
        self.good = FeatureSet(len(demo_features) + capacity, dim, device)
        self.good.add(demo_features)
        self.support = FeatureSet(capacity, dim, device)
        # The robot's own record for standing(): states from which it went on
        # to succeed (and each success's final state), and from which it did not.
        self.own_good = FeatureSet(2 * capacity, dim, device)
        self.own_bad = FeatureSet(2 * capacity, dim, device)  # a state can be added at a takeover and again at a give-up
        # The record's clock: episodes ended so far (on the device, so a
        # recorded update reads its current value).
        self.episode = torch.zeros((), device=device)
        self.standing_width = self.cross_demo_spacing if self.cross_demo_spacing is not None else self.epsilon
        # With support_on_success: this episode's centers, until it ends.
        self._pending_centers = []

    def features(self, observations: torch.Tensor) -> torch.Tensor:
        return (self._raw_features(observations) - self.feature_mean) / self.feature_std

    def good_closeness(self, observations: torch.Tensor) -> torch.Tensor:
        """As closeness, but to D_good (the demos and the robot's states from
        which episodes succeeded) instead of the shaping support. Graph-safe."""
        distance = self.good.min_distance(self.features(observations))
        return torch.exp(-0.5 * (distance / self.kernel_width) ** 2)

    def good_distance(self, observations: torch.Tensor) -> torch.Tensor:
        """Distance to the nearest D_good state, in multiples of epsilon (so
        below 1 is "near" in the labeling rules); graph-safe."""
        return self.good.min_distance(self.features(observations)) / self.epsilon

    def closeness(self, observations: torch.Tensor) -> torch.Tensor:
        """max_i exp(-|f(s) - f(s_i)|^2 / (2 sigma^2)) over the shaping
        support, in [0, 1]; 0 while it is empty. Graph-safe."""
        distance = self.support.min_distance(self.features(observations))
        return torch.exp(-0.5 * (distance / self.kernel_width) ** 2)

    def potential(self, observations: torch.Tensor) -> torch.Tensor:
        """Phi(s) = c * closeness(s), c being --shaping_scale."""
        return self.shaping_scale * self.closeness(observations)

    def shaping(
        self, observations: torch.Tensor, next_observations: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        """F(s, s') = gamma * mask * Phi(s') - Phi(s), from the current support.
        mask is 0 only at true terminals, so timeouts keep Phi(s'). With
        leave_cost, minus the charge for how far beyond the margin s' lies
        from D_good."""
        potentials = self.potential(torch.cat([observations, next_observations]))
        potential, next_potential = potentials.split(len(observations))
        shaped = self.discount * masks * next_potential - potential
        if self.config.leave_cost > 0:
            beyond = (self.good_distance(next_observations) - self.config.leave_margin).clamp(0.0, self.config.leave_cap)
            shaped = shaped - self.config.leave_cost * beyond
        return shaped

    def add_good(self, observations: np.ndarray):
        """Adds robot-controlled states from which an episode succeeded."""
        if len(observations):
            features = self.features(self._to_device(observations))
            self.good.add(features)
            self.own_good.add(features, float(self.episode))

    def add_succeeded(self, observation: np.ndarray):
        """Adds the final state of an episode that succeeded, whoever finished
        it, to the record standing() reads (not to D_good)."""
        self.own_good.add(self.features(self._to_device(observation[None])), float(self.episode))

    def add_failed(self, observations: np.ndarray, weight: float = 1.0):
        """Adds robot-controlled states from which it did not succeed unaided,
        each counting as `weight` of a failure: those after the last takeover
        of a failed episode, and those before a takeover (see PhaseConfig)."""
        if len(observations):
            self.own_bad.add(self.features(self._to_device(observations)), float(self.episode), weight)

    def standings(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The robot's local success rate at each state, in [0, 1), read two
        ways. All-time: the mass of its successes near the state over that of
        its successes and failures plus standing_prior. Recent: the same with
        evidence counting by its age (standing_half_life episodes) and the
        all-time reading as the prior instead of failure, so a state with no
        recent evidence reads as it always has. Graph-safe."""
        features = self.features(observations)
        prior, half_life = self.config.standing_prior, self.config.standing_half_life
        good, recent_good = self.own_good.masses(features, self.standing_width, self.episode, half_life)
        bad, recent_bad = self.own_bad.masses(features, self.standing_width, self.episode, half_life)
        past = good / (good + bad + prior)
        return past, (recent_good + prior * past) / (recent_good + recent_bad + prior)

    def recent_failures(self, observations: torch.Tensor) -> torch.Tensor:
        """How much the robot has recently failed near each state: the mass of
        its failure states near it, each counting half as much for every
        standing_half_life episodes since. Graph-safe."""
        return self.own_bad.masses(self.features(observations), self.standing_width, self.episode,
                                   self.config.standing_half_life)[1]

    def standing(self, observations: torch.Tensor, recent: bool = False) -> torch.Tensor:
        """One of standings(): the all-time reading, or the recent one."""
        return self.standings(observations)[1 if recent else 0]

    def label(self, states: np.ndarray, cloneable: Optional[np.ndarray] = None, succeeded: bool = False) -> Label:
        """Labels an intervention from its states s_0..s_K (takeover to
        handback, K + 1 rows) and adds its shaping centers to the support.
        The takeover state is never a center. cloneable, if given, is a (K,)
        bool array from the oracle controls (see PhaseConfig): actions it
        marks False are never cloned, whatever the rule says. succeeded:
        the takeover ended with the task's success (its last action completed
        it), which label_rule="recover_and_finish" uses."""
        num_actions = len(states) - 1
        if cloneable is not None and len(cloneable) != num_actions:
            # A misaligned mask would silently filter the wrong actions.
            raise ValueError(f"cloneable has {len(cloneable)} entries for {num_actions} actions")
        features = self.features(self._to_device(states))
        near = (self.good.min_distance(features) < self.epsilon).cpu().numpy()
        near = _absorb_short_runs(near, self.config.hysteresis_steps)
        takeover_potential = float(self.potential(self._to_device(states[:1]))[0])
        back_on_route = np.flatnonzero(near[1:]) + 1
        switch = int(back_on_route[0]) if len(back_on_route) else num_actions + 1
        case = "on_route" if near[0] else "split" if len(back_on_route) else "no_return"
        steps = np.arange(num_actions + 1)

        if self.config.label_rule == "all":
            bc, centers = np.ones(num_actions, bool), steps[1:]
        elif self.config.label_rule == "random":
            bc = self._rng.random(num_actions) < self.config.random_bc_fraction
            centers = steps[1:][~np.append(bc, False)[1:]]
        elif self.config.label_rule == "per_state":
            bc, centers = ~near[:num_actions], back_on_route
        elif case == "on_route" and self.config.on_route_shape_only:
            bc, centers = np.zeros(num_actions, bool), steps[1:]
        elif case == "split":
            bc, centers = steps[:num_actions] < switch, steps[switch:]
        else:
            bc, centers = np.ones(num_actions, bool), steps[:0]
        if self.config.label_rule == "recover_and_finish" and succeeded:
            finish = steps[:num_actions] >= num_actions - (self.config.finish_steps or num_actions)
            if self.config.finish_placement == "scattered":
                extra = int((finish & ~bc).sum())
                finish = np.zeros(num_actions, bool)
                finish[self._rng.choice(np.flatnonzero(~bc), size=extra, replace=False)] = True
            bc = bc | finish
        if cloneable is not None:
            bc = bc & np.asarray(cloneable, dtype=bool)
        if self.config.shape_all_interventions:
            centers = steps[1:]
        if len(centers):
            center_features = features[torch.as_tensor(centers, device=features.device)]
            if self.config.support_on_success:
                self._pending_centers.append(center_features)
            else:
                self.support.add(center_features)
        return Label(case, bc, centers, switch, takeover_potential)

    def end_episode(self, succeeded: bool):
        """Call when an episode ends, after labeling its last intervention.
        With support_on_success, its interventions' shaping centers join the
        support now if it succeeded, and are dropped otherwise."""
        if succeeded and self._pending_centers:
            self.support.add(torch.cat(self._pending_centers))
        self._pending_centers = []
        self.episode += 1

    def _to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.feature_std.device)


def _absorb_short_runs(flags: np.ndarray, min_run: int) -> np.ndarray:
    """flags with each run shorter than min_run, other than the first, set to
    the value of the run before it (after that run's own absorption)."""
    out = flags.copy()
    start = 0
    for end in range(1, len(flags) + 1):
        if end == len(flags) or flags[end] != flags[start]:
            if start > 0 and end - start < min_run:
                out[start:end] = out[start - 1]
            start = end
    return out


def _median_nearest_neighbor_distance(
    points: torch.Tensor, groups: Optional[torch.Tensor] = None
) -> float:
    """Median over points of the distance to the nearest other point, or with
    groups, to the nearest point of another group. Once, before training:
    exact differences, no precision concerns."""
    # In blocks of rows: the full matrix is 14 GB for the 300 multi-human Can
    # demos (~60k states), which ran out of GPU memory.
    nearest = []
    for start in range(0, len(points), 2048):
        block = points[start : start + 2048]
        distances = torch.cdist(block, points, compute_mode="donot_use_mm_for_euclid_dist")
        rows = torch.arange(start, start + len(block), device=points.device)
        if groups is None:
            distances[torch.arange(len(block), device=points.device), rows] = float("inf")
        else:
            distances.masked_fill_(groups[rows][:, None] == groups[None, :], float("inf"))
        nearest.append(distances.min(dim=1).values)
    return torch.cat(nearest).median().item()
