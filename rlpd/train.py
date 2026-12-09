"""Trains RLPD on a Robomimic task, optionally with a synthetic human
intervening and Q-OIL or PHASE learning from the interventions.

Usage: python -m rlpd.train --dataset=lift/ph [--flag=value ...]
Every field of TrainConfig, AgentConfig, HumanConfig and PhaseConfig is a
flag; --help lists them.
Each run writes TensorBoard logs, videos and checkpoints to its own folder
under --log_dir; view them with: tensorboard --logdir runs
"""

import argparse
import collections
import dataclasses
import glob
import json
import os
import signal
import time
import typing
from dataclasses import dataclass
from typing import Mapping, Optional

import gymnasium as gym
import imageio
import numpy as np
import torch
import tqdm
from torch.utils.tensorboard import SummaryWriter

from rlpd.agent import AgentConfig, RLPDAgent, capture_cuda_graph
from rlpd.data import Batch, RowIndex, TransitionBuffer, discounted_returns, load_demo_buffer, sample_mixed
from rlpd.progress import SpearmanGate, fit_progress_model
from rlpd.env import (
    DEFAULT_HORIZON, POSITION_AND_GRIPPER, RobomimicEnv, download_dataset, read_env_args, seed_env, without_rotation,
)
from rlpd.human import HumanConfig, StallTest, SyntheticHuman, critic_q, critic_value
from rlpd.live import LiveHuman, TkScreen
from rlpd.operator import load_corrector
from rlpd.trouble import TroublePredictor
from rlpd.phase import Phase, PhaseConfig


@dataclass
class TrainConfig:
    # Robomimic task/quality, e.g. lift/ph or can/mh. Downloaded on first use;
    # the env is built from the dataset's recorded env config.
    dataset: str = "lift/ph"
    # Fraction of each batch from the demos; 0 is purely online. With --phase
    # and 0 the demos are still loaded, for PHASE's feature scales and D_good
    # only. --offline_ratio=0 --intervention_ratio=0.5 --intervention_lead=0
    # fills half of every batch with the session's own human steps instead of
    # demos (as HIL-SERL does with its intervention buffer), for a task the
    # demos do not match, such as Can without rotation.
    offline_ratio: float = 0.5
    # Fraction of each batch drawn from the steps around interventions (every
    # human step and the robot's last intervention_lead steps before each
    # takeover), taken out of the online share, so that each intervention is
    # learned from more often than uniform sampling of the whole history
    # allows. intervention_recent: draw them from the latest that many such
    # steps only (0: from all). 0: off. Needs --phase.
    intervention_ratio: float = 0.0
    intervention_lead: int = 20
    intervention_recent: int = 0
    num_demos: Optional[int] = None  # use the dataset's first num_demos demos; None uses all
    # Count the demos as interventions: they get Q-OIL's bonus and start the
    # BC buffer (D_int). The paper does not say whether its warm-start demos
    # are part of D_int.
    demos_as_interventions: bool = False
    success_reward: float = 10.0  # reward on the (terminal) success step
    horizon: int = DEFAULT_HORIZON  # max steps per episode
    seed: int = 42
    batch_size: int = 256  # per critic update
    # Critic updates per environment step: Q-OIL's setting for every method
    # (RLPD's own default is 20, about twice as slow).
    utd_ratio: int = 10
    # --no-rotation: the gripper cannot be turned, by the learner or a human
    # (the env ignores every action's rotation entries), as in Q-OIL's data
    # collection. Correctors trained with rotation do not act the same without.
    rotation: bool = True
    # --fixed_start: every training and evaluation episode starts from the
    # same object placement (the one --seed draws), as in Q-OIL's runs,
    # instead of a new random placement each episode.
    fixed_start: bool = False
    # With --no-rotation: False leaves the rotation entries out of the
    # policy's action (4 numbers: position, gripper; see RobomimicEnv). Human
    # and corrector actions are cut to the same four numbers, and so are the
    # demos'. Otherwise the robot's stored actions carry its unused rotation
    # outputs as noise (mean size 0.46 in a live Can session) while a
    # keyboard's carry exact zeros, which tells the critic whose step it is.
    rotation_actions: bool = True
    # --gripper_intended: while training, the robot's gripper command is the
    # side its policy's mean is on (+1 close, -1 open), not a noisy sample;
    # the arm still explores. In live Can sessions noise alone flipped the
    # gripper open and dropped the can in 29 of 135 drops. The first
    # random-action steps send +-1 too. Stored actions are those sent.
    gripper_intended: bool = False
    # The step at which a supervisor (live or simulated) gives up on an
    # episode gets minus this as its reward: their verdict that the state was
    # not worth rescuing, which the critic otherwise never hears (success
    # pays --success_reward). 0 is off.
    give_up_penalty: float = 0.0
    # RLIF (Luo, Dong, Zhai, Ma and Levine, ICLR 2024): the reward is the
    # intervention itself. The robot's transition just before each takeover
    # gets -rlif_penalty (the paper's -1), as does the robot's transition at
    # which a supervisor gives up on the episode (the person's T: a judgment
    # that the robot failed, like a takeover); every other transition gets 0.
    # The task's success reward is not used (needs --success_reward=0, which
    # also zeroes the demos' rewards, as in the paper); success still ends the
    # episode. Use with --bc_weight=0: RLIF does not clone. 0 is off.
    rlif_penalty: float = 0.0
    # Reward-DAgger (Li, Korkmaz and Biyik, arXiv 2610.04054, 2026), adapted
    # to low-dimensional states (rlpd/progress.py): --progress_gate asks for
    # help when a progress model's estimate stops rising, by the paper's
    # two-window rank-correlation rule with these settings (the paper's
    # selected ones by default; calibrate with
    # calibrate_progress_gate.py). The progress model stands in for the
    # paper's Robometer-4B: trained once on the demos before any step, frozen.
    progress_gate: bool = False
    progress_gate_short: int = 75
    progress_gate_tau_short: float = -0.9
    progress_gate_drop: float = 0.05
    progress_gate_long: int = 225
    progress_gate_tau_long: float = 0.0
    # Yoked control for asking: the request shows exactly at the steps it
    # showed in a reference asking session (that session's asks.npy, or its
    # folder), so requests have the same timing, length and frequency over
    # training but no longer depend on the robot's state. A request the person
    # answers by taking over stays off for the rest of that reference request.
    # Excludes the other ways of asking; the request is not held further.
    ask_schedule: str = ""
    # Reward-DAgger: once a person has taken over, the robot does not act
    # again in that episode. When they let go, the arm holds still (zero
    # motion, the gripper as it was); those steps are stored as the robot's,
    # not cloned. Requests stop for the rest of the episode.
    takeover_to_end: bool = False
    # With cloning on the intervention buffer (no --phase): this fraction of
    # the cloning batch is demo steps (Reward-DAgger: 30% demos, 70% expert
    # corrections). 0: the cloning batch is the intervention buffer alone.
    bc_demo_fraction: float = 0.0
    # With --bc_demo_fraction: the human steps of these earlier sessions
    # (their folders) are the demos cloned in that share, in place of the
    # dataset's demos (which still fill the critic's batches and train the
    # progress model). Their human time is not counted in this session's.
    bc_demo_sessions: typing.Tuple[str, ...] = ()
    # An episode a supervisor (live or simulated) ends is stored as a real
    # failed ending: the robot's last own step of it becomes a termination
    # with nothing after it, so the critic values that action at 0 where a
    # success is worth --success_reward. (If a human was in control when
    # they gave up, that is the robot's last step before their takeover: the
    # human's own actions are not marked.) Without this a given-up episode is
    # stored like one cut short by the time limit, and the critic keeps its
    # own guess of what would have followed, so giving up teaches it nothing.
    give_up_terminal: bool = False
    # The robot asks for help (needs --phase and a human): 0 is off, and the
    # human decides alone when to step in. Otherwise the robot asks while the
    # recent reading of its local success rate (PHASE's standing) has been
    # below ask_threshold for ask_patience steps. A simulated human then only
    # steps in while asked (and still only if their own judgement says so); a
    # live one sees the request.
    ask_threshold: float = 0.0
    ask_patience: int = 3
    # The robot asks when it is stuck, judged as the simulated supervisor
    # judges (human.StallTest) but by its own critic's value of the states it
    # passes through since the episode began or control came back to it: no
    # new best for ask_stall steps (0: off), or more than ask_drop below the
    # best for ask_patience steps (0: off). It keeps asking until it sets a
    # new best. Unlike ask_threshold this lets it carry on alone through what
    # it can do and ask where it stops making progress. Both rules may be on.
    ask_stall: int = 0
    ask_drop: float = 0.0
    # With ask_stall or ask_drop: a predictor of near-term trouble, learned
    # online from what follows the robot's own steps (rlpd/trouble.py),
    # shares the decision. Once its record earns it the say, it makes the
    # robot ask before the stuck rule would, and drops the stuck rule's
    # request where it is confident nothing is wrong (but not once the robot
    # has set no new best for three times ask_stall steps). Where it is not
    # confident the stuck rule decides. ask_horizon: how many steps ahead
    # counts as "near-term". Needs --phase (it reads PHASE's task features).
    # ask_silent_every: in every Nth episode the predictor has no say (the
    # stuck rule decides alone), and its record is kept from those episodes
    # only: where it has a say, its warning brings the takeover that would
    # then count as the warning having been right.
    ask_predictor: bool = False
    ask_horizon: int = 40
    ask_silent_every: int = 4
    # Once the robot starts asking it keeps asking for at least this many
    # steps (or until a human takes over), so a request does not flicker with
    # the noise in its value estimate before a person can react.
    ask_hold: int = 20
    # With asking and --phase: when the robot starts a request, the earlier
    # takeover that began nearest to this state, if within ask_repeat_radius
    # (in widths of the robot's own record, Phase.standing_width, in PHASE's
    # task features), showed it what to do here and it is stuck again, so
    # that takeover's actions are cloned harder: their cloning weight rises by
    # ask_repeat_boost, to at most ASK_REPEAT_CAP. 0 is off. The radius is
    # the median distance from a request to the takeover that answered it in
    # a live Can session (6.4 widths; 2 widths never matched there).
    ask_repeat_boost: float = 0.0
    ask_repeat_radius: float = 6.0
    # Each request for help costs the robot this much: it is taken off the
    # reward of its own step that led to the request (the step before it
    # began to ask), so it learns to avoid needing help. 0: off. This is
    # RLIF's signal, with the task reward kept and the robot choosing when.
    ask_penalty: float = 0.0
    # With ask_threshold: in every ask_probe_every-th episode the robot does
    # not ask at all, so it keeps getting unaided attempts that can raise its
    # record even with a human who answers every request (who would otherwise
    # do the whole task for good). 0: never.
    ask_probe_every: int = 0
    max_steps: int = 300_000  # environment steps
    # Random-action steps before updates begin. 200 is the only "training
    # starts" value Q-OIL gives (its VLA table); with demos in every batch a
    # long random warm-up is not needed, and a short one keeps synthetic-human
    # takeovers of random flailing out of the BC buffer. This repo used 5,000
    # before. Not 0: the first updates would sample an empty online buffer.
    start_training: int = 200
    pretrain_steps: int = 0  # demo-only updates before online training
    eval_interval: int = 5_000
    eval_episodes: int = 10
    log_interval: int = 1_000
    log_dir: str = "runs"
    run_name: str = ""  # optional label at the start of the run folder's name, e.g. qoil_b0.25
    save_video: bool = False  # save one evaluation episode per evaluation as an mp4
    # Save the agent every checkpoint_interval steps, to checkpoints/step_<step>.pt.
    checkpoint_model: bool = False
    # Save the online transitions added since the previous save every
    # checkpoint_interval steps, to buffer/step_<step>.pt.
    checkpoint_buffer: bool = False
    # Independent of eval_interval: saving is cheap, while an evaluation of
    # failing episodes takes about as long as 1,500 training steps.
    checkpoint_interval: int = 5_000
    # Continue the run in this folder from its last checkpoint and saved
    # buffer (needs both, as saved by --checkpoint_model --checkpoint_buffer),
    # logging into the same folder from the checkpoint's step on. The episode
    # in progress, and steps after the checkpoint, are redone; PHASE's D_good
    # and shaping support are rebuilt by replaying its bookkeeping over the
    # buffer. Not bit-identical to an uninterrupted run (random streams differ).
    resume_from: Optional[str] = None
    cuda_graph: bool = True  # replay updates as a CUDA graph (GPU only)
    # TF32 matrix multiplies on the GPU: updates about 25% faster, with
    # matmul inputs rounded to 10 mantissa bits instead of float32's 23. This
    # changes a run's exact numbers, not the algorithm; --no-tf32 for full
    # float32 (e.g. to compare against the JAX version).
    tf32: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    tqdm: bool = True


def parse_config() -> typing.Tuple[TrainConfig, AgentConfig, HumanConfig, PhaseConfig]:
    parser = argparse.ArgumentParser(description=__doc__)
    for cls in (TrainConfig, AgentConfig, HumanConfig, PhaseConfig):
        hints = typing.get_type_hints(cls)
        for field in dataclasses.fields(cls):
            kind = hints[field.name]
            # Optional[int] -> int; Tuple[int, ...] -> int.
            inner = [a for a in typing.get_args(kind) if a not in (type(None), Ellipsis)]
            flag = f"--{field.name}"
            if kind is bool:
                parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
            elif typing.get_origin(kind) is tuple:
                parser.add_argument(flag, nargs="+", type=inner[0], default=field.default)
            else:
                parser.add_argument(flag, type=inner[0] if inner else kind, default=field.default)
    args = vars(parser.parse_args())

    def build(cls):
        values = {f.name: args[f.name] for f in dataclasses.fields(cls)}
        # nargs="+" gives lists; the configs hold tuples.
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})

    return build(TrainConfig), build(AgentConfig), build(HumanConfig), build(PhaseConfig)


def log_scalars(writer: SummaryWriter, prefix: str, metrics: Mapping, step: int):
    for name, value in metrics.items():
        writer.add_scalar(f"{prefix}/{name}", float(value), step)


ASK_REPEAT_CAP = 4.0  # the highest cloning weight --ask_repeat_boost gives a human action


def make_env(
    env_args: dict, config: TrainConfig, render_mode: typing.Optional[str] = None
) -> gym.Env:
    """The task env used for training and evaluation."""
    # RecordEpisodeStatistics adds each finished episode's return, length and
    # duration to info["episode"].
    return gym.wrappers.RecordEpisodeStatistics(
        RobomimicEnv(
            env_args,
            config.horizon,
            config.success_reward,
            render_mode=render_mode,
            rotation=config.rotation,
            fixed_start_seed=config.seed if config.fixed_start else None,
            give_up_penalty=config.give_up_penalty,
            rotation_actions=config.rotation_actions,
        ),
        buffer_length=1,
    )


def evaluate(
    agent: RLPDAgent,
    env: gym.Env,
    num_episodes: int,
    video_path: typing.Optional[str] = None,
    deterministic: bool = True,
) -> dict:
    """Runs the policy (its mean action, or sampled actions with
    deterministic=False) and returns its mean return, length and success
    rate; with video_path, also saves the first episode as an mp4."""
    returns, lengths, successes, frames = [], [], [], []
    for episode in range(num_episodes):
        record = video_path is not None and episode == 0
        observation, _ = env.reset()
        if hasattr(agent, "reset"):
            agent.reset()  # recurrent policies (rlpd/operator.py) start each episode fresh
        if record:
            frames.append(env.render())
        done = False
        while not done:
            action = agent.act(observation, deterministic=deterministic)
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if record:
                frames.append(env.render())
        returns.append(info["episode"]["r"])
        lengths.append(info["episode"]["l"])
        successes.append(info["is_success"])

    if frames:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        imageio.mimwrite(video_path, frames, fps=20)
    return {"return": np.mean(returns), "length": np.mean(lengths), "success": np.mean(successes)}


def demo_regions(
    human_config: HumanConfig, dataset_path: str, config: TrainConfig, discount: float, device: torch.device
) -> typing.List[typing.Callable[[np.ndarray], float]]:
    """For gate=region: per corrector, the distance from an observation to
    that human's demos, in spacings between different demos' states. It is
    PHASE's distance to D_good, with D_good holding only those demos and
    epsilon one spacing. A corrector's demos are those under its
    region_filters mask (all of that operator's), or without masks the demos
    the run itself uses."""
    filters = human_config.region_filters or (None,) * len(human_config.corrector)
    if len(filters) != len(human_config.corrector):
        raise ValueError(f"--region_filters has {len(filters)} masks for {len(human_config.corrector)} correctors")

    def region(mask: typing.Optional[str]) -> typing.Callable[[np.ndarray], float]:
        num_demos = config.num_demos if mask is None else None
        demos = load_demo_buffer(dataset_path, config.success_reward, device, num_demos, filter_key=mask)
        batch = demos.split(demos.rows[: len(demos)])
        new_demo = torch.ones_like(batch.masks, dtype=torch.bool)
        new_demo[1:] = (batch.masks[:-1] == 0) | (batch.next_observations[:-1] != batch.observations[1:]).any(dim=-1)
        phase = Phase(
            PhaseConfig(phase=True, epsilon_reference="cross_demo", epsilon_multiple=1.0),
            task=config.dataset.split("/")[0], demo_observations=batch.observations, capacity=1,
            discount=discount, demo_ids=new_demo.cumsum(0),
        )

        @torch.no_grad()
        def distance(observation: np.ndarray) -> float:
            obs = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
            return phase.good_distance(obs).item()

        return distance

    regions = {mask: region(mask) for mask in set(filters)}
    return [regions[mask] for mask in filters]


class InverseDynamicsData:
    """Rows for bc_weighting="idm", as buffer rows whose next_observation is
    the state k = horizon steps later (interventions = 1 marks a filled row):
    - windows: (s_t, a_t, s_{t+k}) from k consecutive steps of the robot (or
      of a demo), within one episode, which train the inverse-dynamics model;
    - goals: each human step (s_t, a_t) with where the human was k steps
      later, or at the handback if that comes first; BC clones the model's
      action for reaching it (or a_t, for the control).
    """

    def __init__(self, horizon: int, obs_dim: int, action_dim: int, capacity: int, device: torch.device):
        self.horizon = horizon
        self.windows = TransitionBuffer(obs_dim, action_dim, capacity, device)
        self.goals = TransitionBuffer(obs_dim, action_dim, capacity, device)
        self._robot = collections.deque(maxlen=horizon)  # (s, a) of the current robot run
        self._human = []  # (s, a) of the current takeover
        self._human_states = []  # its s_0..s_K

    def add_demos(self, observations, actions, next_observations, demo_ids):
        """Windows from demos: k consecutive transitions of one demo."""
        k = self.horizon
        for start in range(len(observations) - k + 1):
            if demo_ids[start] == demo_ids[start + k - 1]:
                self.windows.add(observations[start], actions[start], 0.0, 1.0,
                                 next_observations[start + k - 1], intervention=True)

    def step(self, observation, action, next_observation, intervened: bool):
        if intervened:
            self._robot.clear()
            if not self._human_states:
                self._human_states.append(observation)
            self._human.append((observation, action))
            self._human_states.append(next_observation)
            return
        self.end_takeover()
        self._robot.append((observation, action))
        if len(self._robot) == self.horizon:
            first_observation, first_action = self._robot[0]
            self.windows.add(first_observation, first_action, 0.0, 1.0, next_observation, intervention=True)

    def end_takeover(self):
        """Writes the finished takeover's goal rows (a no-op without one)."""
        last = len(self._human_states) - 1
        for t, (observation, action) in enumerate(self._human):
            goal = self._human_states[min(t + self.horizon, last)]
            self.goals.add(observation, action, 0.0, 1.0, goal, intervention=True)
        self._human.clear()
        self._human_states.clear()

    def end_episode(self):
        self.end_takeover()
        self._robot.clear()


def main():
    config, agent_config, human_config, phase_config = parse_config()
    assert 0.0 <= config.offline_ratio < 1.0
    learns_from_interventions = (
        agent_config.bonus != 0
        or agent_config.bc_weight != 0
        or agent_config.optimistic_critic
        or phase_config.phase
        or agent_config.actor_human_state_fraction > 0
    )
    if agent_config.critic_return_floor > 0 and phase_config.phase and (
        phase_config.shaping_scale != 0 or phase_config.leave_cost > 0
    ):
        # The floor is the return of the task reward; a shaped or charged critic's values are not comparable.
        raise ValueError("--critic_return_floor needs --shaping_scale=0 and --leave_cost=0")
    if config.ask_threshold > 0 and not phase_config.phase:
        raise ValueError("--ask_threshold needs --phase (the robot's record of where it succeeds on its own)")
    if config.ask_patience < 1 or config.ask_probe_every < 0:
        raise ValueError("--ask_patience must be at least 1 and --ask_probe_every at least 0")
    if config.ask_stall < 0 or config.ask_drop < 0 or config.ask_penalty < 0 or config.ask_hold < 0:
        raise ValueError("--ask_stall, --ask_drop, --ask_penalty and --ask_hold must not be negative")
    asks_when_stuck = config.ask_stall > 0 or config.ask_drop > 0
    asks = config.ask_threshold > 0 or asks_when_stuck or config.progress_gate or bool(config.ask_schedule)
    if config.ask_predictor and not (asks_when_stuck and phase_config.phase and config.ask_horizon >= 1):
        raise ValueError("--ask_predictor needs --ask_stall or --ask_drop, --phase, and --ask_horizon >= 1")
    if config.ask_predictor and config.ask_silent_every < 1:
        raise ValueError("--ask_silent_every must be at least 1 (1: the predictor never has a say)")
    if not config.rotation_actions and human_config.live_level:
        raise ValueError("--live_level writes rotation entries: it needs them (no --no-rotation_actions)")
    if not 0 <= config.bc_demo_fraction < 1:
        raise ValueError("--bc_demo_fraction must be in [0, 1)")
    if config.bc_demo_fraction > 0 and (phase_config.phase or agent_config.bc_weight <= 0):
        raise ValueError("--bc_demo_fraction mixes demos into the intervention buffer's cloning batch: it needs "
                         "--bc_weight > 0 and no --phase")
    if config.ask_schedule and (config.ask_threshold > 0 or asks_when_stuck or config.progress_gate):
        raise ValueError("--ask_schedule replays another session's requests: it excludes the other ways of asking")
    if config.bc_demo_sessions and config.bc_demo_fraction <= 0:
        raise ValueError("--bc_demo_sessions replaces the demos of --bc_demo_fraction's share: set it above 0")
    if config.takeover_to_end and not config.progress_gate:
        raise ValueError("--takeover_to_end is part of Reward-DAgger's protocol: use it with --progress_gate")
    if config.rlif_penalty < 0:
        raise ValueError("--rlif_penalty must be >= 0")
    if config.rlif_penalty > 0 and (config.success_reward != 0 or config.give_up_penalty > 0):
        raise ValueError("--rlif_penalty replaces the task reward: it needs --success_reward=0 and no --give_up_penalty")
    if config.ask_repeat_boost < 0 or config.ask_repeat_radius <= 0:
        raise ValueError("--ask_repeat_boost must be >= 0 and --ask_repeat_radius > 0")
    if config.ask_repeat_boost > 0 and not (asks and phase_config.phase):
        raise ValueError("--ask_repeat_boost needs asking (--ask_stall, --ask_drop or --ask_threshold) and --phase")
    if config.ask_penalty > 0 and not asks:
        raise ValueError("--ask_penalty needs a rule for asking (--ask_threshold, --ask_stall or --ask_drop)")
    live = human_config.gate == "live"  # a person at the keyboard, no corrector
    if live:
        # A person's steps cannot be redone: a live run always saves them.
        config = dataclasses.replace(config, checkpoint_model=True, checkpoint_buffer=True)
    if learns_from_interventions and not human_config.corrector and not live:
        # Without interventions these would silently train plain RLPD.
        raise ValueError("--bonus, --bc_weight, --optimistic_critic, --phase and "
                         "--actor_human_state_fraction need --corrector")
    if (agent_config.bc_weighting == "progress" or agent_config.bc_progress) and not phase_config.phase:
        # Progress is measured against PHASE's shaping support.
        raise ValueError("--bc_weighting=progress and --bc_progress need --phase")
    if agent_config.bc_weighting == "idm" and (agent_config.bc_weight <= 0 or phase_config.phase):
        # Its BC rows come from its own buffer of human steps, not PHASE's labels.
        raise ValueError("--bc_weighting=idm needs --bc_weight > 0 and no --phase")
    if agent_config.bc_eligibility == "labels" and not phase_config.phase:
        # Without PHASE no row is BC-labeled, so nothing would be cloned.
        raise ValueError("--bc_eligibility=labels needs --phase")
    if agent_config.meta_shaping and not (phase_config.phase and phase_config.shaping_scale == 1.0):
        # The learned scale multiplies PHASE's potential, so without PHASE
        # there is nothing to shape, and another --shaping_scale would
        # silently rescale its range and starting value.
        raise ValueError("--meta_shaping needs --phase and --shaping_scale=1")
    oracle = bool(phase_config.oracle_correctors) or phase_config.oracle_advantage
    if oracle:
        # They remove BC labels, so without label-driven BC they would silently do nothing.
        if not phase_config.phase or not (
            agent_config.bc_weighting == "label" or agent_config.bc_eligibility == "labels"
        ):
            raise ValueError("--oracle_correctors and --oracle_advantage filter PHASE's BC labels: they need "
                             "--phase and BC that follows the labels (--bc_weighting=label or --bc_eligibility=labels)")
        if any(not 0 <= i < len(human_config.corrector) for i in phase_config.oracle_correctors):
            raise ValueError(f"--oracle_correctors {phase_config.oracle_correctors} index past the "
                             f"{len(human_config.corrector)} correctors")
        if phase_config.oracle_advantage and not human_config.progress_reference:
            raise ValueError("--oracle_advantage needs --progress_reference (the critic that judges the actions)")
    if phase_config.phase and config.demos_as_interventions:
        # PHASE's feature scales, epsilon and D_good start from the demos,
        # which are never cloned.
        raise ValueError("--phase needs --no-demos_as_interventions")
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high" if config.tf32 else "highest")
    device = torch.device(config.device)
    use_cuda_graph = config.cuda_graph and device.type == "cuda"

    resume = None
    if config.resume_from:
        if not (config.checkpoint_model and config.checkpoint_buffer) or config.pretrain_steps:
            raise ValueError("--resume_from needs --checkpoint_model --checkpoint_buffer and no pretraining")
        run_dir = config.resume_from
        checkpoints = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "step_*.pt")))
        if not checkpoints:
            raise ValueError(f"{run_dir} has no checkpoint to resume from")
        resume = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
    else:
        name_parts = [
            config.run_name,
            config.dataset.replace("/", "_"),
            f"s{config.seed}",
            time.strftime("%Y%m%d-%H%M%S"),
        ]
        run_dir = os.path.join(config.log_dir, "_".join(part for part in name_parts if part))
        # Raises if the folder exists (the same settings started in the same
        # second), so two runs never write into one folder.
        os.makedirs(run_dir)
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    buffer_dir = os.path.join(run_dir, "buffer")
    if config.checkpoint_model:
        os.makedirs(checkpoint_dir, exist_ok=resume is not None)
    if config.checkpoint_buffer:
        os.makedirs(buffer_dir, exist_ok=resume is not None)
    # On resume, TensorBoard drops what the old run logged after the checkpoint.
    writer = SummaryWriter(run_dir, purge_step=resume["step"] + 1 if resume else None)
    full_config = {
        **dataclasses.asdict(config),
        **dataclasses.asdict(agent_config),
        **dataclasses.asdict(human_config),
        **dataclasses.asdict(phase_config),
    }
    with open(os.path.join(run_dir, "config.json" if resume is None else "config_resumed.json"), "w") as f:
        json.dump(full_config, f, indent=2)
    # Indented so TensorBoard's text tab shows it as a code block.
    writer.add_text("config", "    " + json.dumps(full_config, indent=2).replace("\n", "\n    "))
    video_dir = os.path.join(run_dir, "videos") if config.save_video else None

    dataset_path = download_dataset(config.dataset)
    env_args = read_env_args(dataset_path)
    # A live intervener watches the training env itself.
    env = make_env(env_args, config, render_mode="rgb_array" if live else None)
    observation = seed_env(env, config.seed)
    eval_env = make_env(env_args, config, render_mode="rgb_array" if config.save_video else None)
    seed_env(eval_env, config.seed + 42)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    # The loop below runs max_steps + 1 steps, so every transition fits.
    # Takeover-level weighting needs each human row's takeover (its first and
    # handback states and its length, filled in when it ends).
    outcome_rule = agent_config.bc_weighting == "takeover_outcome"
    track_takeovers = agent_config.allocator_inputs == "takeover" or (
        outcome_rule and bool({"progress", "standing"} & set(agent_config.takeover_outcome_signals))
    )
    # Self-imitation, the outcome rule and success-only cloning need each
    # row's collected return (filled in when its episode ends); the takeover
    # columns follow the return column. The demo buffer gets the same row width.
    track_returns = (
        agent_config.sil != "off" or agent_config.allocator_objective == "outcome" or outcome_rule or track_takeovers
        or agent_config.bc_weighting == "success" or agent_config.critic_return_floor > 0
    )
    online = TransitionBuffer(
        obs_dim, action_dim, config.max_steps + 1, device, with_returns=track_returns, with_takeovers=track_takeovers
    )
    episode_rows, episode_rewards, episode_masks = [], [], []

    human = reference_q = reference_batch_q = None
    if human_config.corrector:
        correctors = [load_corrector(path, device) for path in human_config.corrector]
        # Without rotation actions a corrector trained on the 7-number action
        # still acts: its actions are cut to the env's four.
        corrector_action_dims = (action_dim,) if config.rotation_actions else (action_dim, 7)
        for path, corrector in zip(human_config.corrector, correctors):
            if corrector.obs_dim != obs_dim or corrector.action_dim not in corrector_action_dims:
                raise ValueError(f"{path} was trained on a different task")
        value = None
        live_oracle = agent_config.bc_weighting == "reference_advantage"
        if live_oracle and not human_config.progress_reference:
            raise ValueError("--bc_weighting=reference_advantage needs --progress_reference (the critic that judges)")
        if not config.rotation_actions and (phase_config.oracle_advantage or live_oracle):
            raise ValueError("the oracle controls judge the learner's actions with a 7-number critic: "
                             "they need the rotation entries (no --no-rotation_actions)")
        if human_config.gate in ("progress", "value") or phase_config.oracle_advantage or live_oracle:
            reference = RLPDAgent.from_checkpoint(human_config.progress_reference, device)
            if human_config.gate in ("progress", "value"):
                value = critic_value(reference)
            if phase_config.oracle_advantage:
                reference_q = critic_q(reference)
            if live_oracle:
                # The reference critic's ensemble-mean Q for a batch, on the
                # device; called inside the update (graph-safe).
                reference_batch_q = lambda observations, actions: reference.critic(observations, actions).mean(dim=0)
        regions = None
        if human_config.gate == "region":
            regions = demo_regions(human_config, dataset_path, config, agent_config.discount, device)
        human = SyntheticHuman(
            human_config, correctors, np.random.default_rng(config.seed), value, regions, env.unwrapped.abandon_episode
        )
        human.reset()
    elif live:
        gauge_distance = None
        if human_config.live_gauge:
            if not phase_config.phase or len(human_config.live_gauge) != 2 or not (
                0 < human_config.live_gauge[0] < human_config.live_gauge[1]
            ):
                raise ValueError("--live_gauge needs --phase and two distances, the nearer first")

            def gauge_distance(observation: np.ndarray) -> float:
                # In cross-demo spacings whatever epsilon is; D_good grows with the robot's successes.
                state = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
                return float(phase.good_distance(state)[0]) * phase.epsilon / phase.cross_demo_spacing

        human = LiveHuman(
            env.unwrapped, TkScreen(), human_config.live_level, human_config.live_idle_handback,
            distance=gauge_distance, gauge=tuple(human_config.live_gauge) or (1.0, 3.0),
            robot_gated=human_config.live_robot_gated,
        )
        human.reset()
        # Ctrl-C ends the run like closing the window does: saved, at the next step.
        signal.signal(signal.SIGINT, lambda *_: human.stop())
    demos_per_minibatch = int(config.batch_size * config.offline_ratio)
    online_per_minibatch = config.batch_size - demos_per_minibatch
    focus_per_minibatch = int(config.batch_size * config.intervention_ratio)
    if not 0 <= focus_per_minibatch < online_per_minibatch or config.intervention_lead < 0 or config.intervention_recent < 0:
        raise ValueError("--intervention_ratio must leave room in the batch's online share; "
                         "--intervention_lead and --intervention_recent must not be negative")
    if focus_per_minibatch > 0 and not phase_config.phase:
        raise ValueError("--intervention_ratio needs --phase (it tracks takeovers)")
    # The online rows around interventions, for --intervention_ratio.
    focus = RowIndex(config.max_steps + 1, device) if focus_per_minibatch > 0 else None
    use_demos = (demos_per_minibatch > 0 or config.pretrain_steps > 0 or phase_config.phase or config.progress_gate
                 or config.bc_demo_fraction > 0)
    demo_action_entries = None if config.rotation_actions else POSITION_AND_GRIPPER
    if config.demos_as_interventions and not use_demos:
        raise ValueError("--demos_as_interventions needs demos in the batches (--offline_ratio > 0)")
    demos = None
    if use_demos:
        demos = load_demo_buffer(
            dataset_path, config.success_reward, device, config.num_demos,
            as_interventions=config.demos_as_interventions, with_returns=track_returns,
            with_takeovers=track_takeovers, action_entries=demo_action_entries,
        )
    phase = None
    if phase_config.phase:
        demo_batch = demos.split(demos.rows[: len(demos)])
        # A demo starts after a terminal step or wherever a transition does
        # not continue the previous one (load_demo_buffer keeps demo order).
        new_demo = torch.ones_like(demo_batch.masks, dtype=torch.bool)
        new_demo[1:] = (demo_batch.masks[:-1] == 0) | (
            demo_batch.next_observations[:-1] != demo_batch.observations[1:]
        ).any(dim=-1)
        phase = Phase(
            phase_config,
            task=config.dataset.split("/")[0],
            demo_observations=demo_batch.observations,
            # At most one state per environment step joins D_good or the support.
            capacity=config.max_steps + 1,
            discount=agent_config.discount,
            demo_ids=new_demo.cumsum(0),
            rng=np.random.default_rng(config.seed),
        )
        log_scalars(
            writer,
            "phase",
            {
                "epsilon": phase.epsilon,
                "demo_spacing": phase.demo_spacing,
                "cross_demo_spacing": phase.cross_demo_spacing,
            },
            0,
        )
    progress = agent_config.bc_weighting == "progress" or agent_config.bc_progress
    allocator_closeness = agent_config.allocator_dgood_input or agent_config.allocator_progress_input
    if allocator_closeness and not phase_config.phase:
        raise ValueError("--allocator_dgood_input and --allocator_progress_input need --phase "
                         "(they measure closeness to PHASE's D_good)")
    closeness = (
        dict(closeness=phase.closeness, good_closeness=phase.good_closeness, demo_rows=demos_per_minibatch)
        if progress or allocator_closeness else {}
    )
    # PHASE's distance to D_good: for the shaping bands and for the
    # allocator's direct D_good input.
    outcome_progress = outcome_rule and "progress" in agent_config.takeover_outcome_signals
    outcome_standing = outcome_rule and "standing" in agent_config.takeover_outcome_signals
    if (outcome_progress or outcome_standing) and not phase_config.phase:
        raise ValueError("--bc_weighting=takeover_outcome's progress and standing signals need --phase (they "
                         "read PHASE's sets of states)")
    by_need = agent_config.bc_weighting == "need"
    if by_need and not phase_config.phase:
        raise ValueError("--bc_weighting=need needs --phase (the robot's record of where it succeeds on its own)")
    standings = phase.standings if outcome_standing or by_need else None
    if agent_config.recall_weight > 0 and not phase_config.phase:
        raise ValueError("--recall_weight needs --phase (the robot's record of where it has failed)")
    recent_failures = phase.recent_failures if agent_config.recall_weight > 0 else None
    region = (
        phase.good_distance
        if agent_config.shaping_scale_bins or agent_config.allocator_dgood_input or outcome_progress else None
    )
    if agent_config.meta_shaping:
        # The agent forms F from PHASE's potential and its learned scale.
        agent = RLPDAgent(obs_dim, action_dim, agent_config, device, potential=phase.potential, region=region,
                          **closeness)
    else:
        agent = RLPDAgent(
            obs_dim, action_dim, agent_config, device, shaping=phase.shaping if phase else None, region=region,
            standings=standings, recent_failures=recent_failures, reference_q=reference_batch_q, **closeness
        )
    # Q-OIL's D_int: the intervention transitions, sampled for the BC term.
    # PHASE and advantage-weighted BC instead clone rows of the actor's own
    # minibatch: PHASE's labeled ones, or every intervention, weighted.
    weighs_by_advantage = agent_config.bc_weighting in (
        "advantage", "meta", "progress", "takeover_outcome", "success", "reference_advantage", "need", "recall"
    )
    interventions = None
    if agent_config.bc_weight > 0 and phase is None and not weighs_by_advantage and agent_config.bc_weighting != "idm":
        if config.demos_as_interventions:
            interventions = load_demo_buffer(
                dataset_path, config.success_reward, device, config.num_demos,
                as_interventions=True, extra_capacity=config.max_steps + 1, action_entries=demo_action_entries,
            )
        else:
            interventions = TransitionBuffer(obs_dim, action_dim, config.max_steps + 1, device)

    # Human-controlled transitions, whose states the actor also trains on.
    human_states = None
    if agent_config.actor_human_state_fraction > 0:
        human_states = TransitionBuffer(obs_dim, action_dim, config.max_steps + 1, device)
    idm_data = None
    if agent_config.bc_weighting == "idm":
        demo_count = len(demos) if demos is not None else 0
        idm_data = InverseDynamicsData(
            agent_config.idm_horizon, obs_dim, action_dim, demo_count + config.max_steps + 1, device
        )
        if demos is not None:
            demo_batch = demos.split(demos.rows[: len(demos)])
            new_demo = torch.ones_like(demo_batch.masks, dtype=torch.bool)
            new_demo[1:] = (demo_batch.masks[:-1] == 0) | (
                demo_batch.next_observations[:-1] != demo_batch.observations[1:]
            ).any(dim=-1)
            idm_data.add_demos(*(t.cpu().numpy() for t in (
                demo_batch.observations, demo_batch.actions, demo_batch.next_observations, new_demo.cumsum(0)
            )))

    bc_demo_rows = int(round(config.batch_size * config.bc_demo_fraction))
    bc_demo_buffer = None
    if config.bc_demo_sessions:
        # Earlier sessions' human steps, cut to the base row layout (state, action, reward, mask, intervention,
        # next state, bc), which every saved buffer starts with.
        width = 2 * obs_dim + action_dim + 4
        rows = []
        for session in config.bc_demo_sessions:
            files = sorted(glob.glob(os.path.join(session, "buffer", "step_*.pt")))
            if not files:
                raise ValueError(f"{session} has no saved steps (buffer/step_*.pt)")
            saved = torch.cat([torch.load(f, map_location="cpu") for f in files])
            if saved.shape[1] < width:
                raise ValueError(f"{session}'s steps have {saved.shape[1]} columns, fewer than this task's {width}")
            rows.append(saved[saved[:, obs_dim + action_dim + 2] > 0, :width])
        rows = torch.cat(rows)
        bc_demo_buffer = TransitionBuffer(obs_dim, action_dim, len(rows), device)
        o, a = obs_dim, action_dim
        bc_demo_buffer.add_many(rows[:, :o].numpy(), rows[:, o:o + a].numpy(), rows[:, o + a].numpy(), rows[:, o + a + 1].numpy(),
                                rows[:, o + a + 3:2 * o + a + 3].numpy(), interventions=True, bc=True)
        print(f"cloning share of demos: {len(rows)} human steps from {len(config.bc_demo_sessions)} earlier session(s)")

    def sample_batches(num_demos: int, num_online: int, num_minibatches: int):
        """Minibatches for the critic; the batch for the BC term (None
        without BC): Q-OIL's intervention transitions, for PHASE the last
        minibatch, which the actor trains on, or for "idm" human-step goal rows;
        and, when used, human states for the actor and k-step windows for
        the inverse-dynamics model."""
        num_focus = focus_per_minibatch if num_online > 0 else 0  # none while pretraining on demos
        batch = sample_mixed(demos, online, num_demos, num_online - num_focus, num_minibatches,
                             focus, num_focus, config.intervention_recent)
        bc_batch = None
        if idm_data is not None:
            bc_batch = idm_data.goals.split(idm_data.goals.sample_rows((config.batch_size,)))
        elif interventions is not None:
            rows = interventions.sample_rows((config.batch_size - bc_demo_rows,))
            if bc_demo_rows:
                # Demo steps marked as cloned human steps, cut to the intervention buffer's layout.
                demo_source = bc_demo_buffer if bc_demo_buffer is not None else demos
                demo_rows = demo_source.sample_rows((bc_demo_rows,))[:, : rows.shape[1]].clone()
                demo_rows[:, interventions.obs_dim + interventions.action_dim + 2] = 1.0  # intervention
                demo_rows[:, 2 * interventions.obs_dim + interventions.action_dim + 3] = 1.0  # bc
                rows = torch.cat([demo_rows, rows])
            bc_batch = interventions.split(rows)
        elif phase is not None or weighs_by_advantage:
            bc_batch = Batch(*(field[-1] for field in batch))
        human_batch = None
        if human_states is not None:
            human_batch = human_states.split(human_states.sample_rows((config.batch_size,)))
        idm_batch = None
        if idm_data is not None:
            idm_batch = idm_data.windows.split(idm_data.windows.sample_rows((config.batch_size,)))
        return batch, bc_batch, human_batch, idm_batch

    def make_update(num_demos: int, num_online: int):
        def step():
            return agent.update(*sample_batches(num_demos, num_online, config.utd_ratio))

        return capture_cuda_graph(step) if use_cuda_graph else step

    def actor_gradient_norms():
        # Run outside the CUDA graph, on a fresh batch like the actor's.
        batch, bc_batch, _, _ = sample_batches(demos_per_minibatch, online_per_minibatch, 1)
        return agent.actor_gradient_norms(batch.observations[0], bc_batch)

    if config.pretrain_steps > 0:
        pretrain_update = make_update(config.batch_size, 0)
        for i in tqdm.tqdm(range(config.pretrain_steps), smoothing=0.1, disable=not config.tqdm):
            update_info = pretrain_update()
            if i % config.log_interval == 0:
                log_scalars(writer, "offline-training", update_info, i)
            if i % config.eval_interval == 0:
                eval_metrics = evaluate(agent, eval_env, config.eval_episodes)
                log_scalars(writer, "offline-evaluation", eval_metrics, i)

    # Built at the first update, once the buffer has data: recording a CUDA
    # graph runs real updates. Rebuilt when PHASE's support outgrows the rows
    # its potential scans, which the recording fixes.
    online_update = None
    recorded_support_rows = None
    buffer_rows_saved = 0
    episode_intervention_steps = total_intervention_steps = 0
    low_steps = episode_asked_steps = episode_requests = episodes_ended = 0  # for the robot's requests for help
    own_progress = StallTest(config.ask_stall, config.ask_drop, config.ask_patience)
    own_value = critic_value(agent) if asks_when_stuck else None
    progress_model = progress_gate = None
    if config.progress_gate:
        demo_batch = demos.split(demos.rows[: len(demos)])
        progress_model = fit_progress_model(config.dataset.split("/")[0], demo_batch.observations,
                                            demo_batch.next_observations, demo_batch.masks, seed=config.seed)
        progress_gate = SpearmanGate(config.progress_gate_short, config.progress_gate_tau_short, config.progress_gate_drop,
                                     config.progress_gate_long, config.progress_gate_tau_long)
    # With --takeover_to_end: whether a person has taken this episode over, the steps the arm then held still
    # while they let go, and the last gripper command (which a held step keeps).
    episode_handed_over, episode_held_steps, last_gripper = False, 0, -1.0
    # With --ask_schedule: the reference session's request at each step, and whether the person has answered the
    # reference request now showing.
    ask_schedule, schedule_answered = None, False
    if config.ask_schedule:
        path = config.ask_schedule if config.ask_schedule.endswith(".npy") else os.path.join(config.ask_schedule, "asks.npy")
        reference = np.load(path)
        ask_schedule = np.zeros(config.max_steps + 1, dtype=bool)
        steps = reference[:, 0].astype(int)
        keep = (steps >= 0) & (steps <= config.max_steps)
        ask_schedule[steps[keep]] = reference[keep, 2] > 0
    was_asking, was_human, last_robot_row = False, True, None  # was_human: the stall test starts afresh
    episode_takeovers = episode_uninvited = 0  # takeovers begun this episode, and those the robot had not asked for
    ask_hold_left = 0  # steps the current request still stays up (--ask_hold)
    blame_row = None  # this episode's latest robot-controlled row: where a give-up during a takeover is charged
    predictor = None
    if config.ask_predictor:
        feature_dim = phase.features(torch.zeros((1, obs_dim), device=device)).shape[1]
        predictor = TroublePredictor(feature_dim, config.max_steps + 1, device, horizon=config.ask_horizon, seed=config.seed)
    episode_warned = episode_vetoed = 0  # requests the predictor raised early, and stuck-rule requests it dropped
    silent = config.ask_silent_every == 1  # this episode the predictor has no say, and is judged
    # Per step, for comparing the rules afterwards: step, stuck rule fired, asked, predictor's score, human in control.
    ask_log = []
    human_had_control = False
    probing = config.ask_probe_every == 1  # this episode the robot does not ask
    takeover_weight = 0.0  # how much of a failure the current episode's last takeover has been counted as
    # Human steps so far by each corrector, logged when there are several.
    corrector_steps = np.zeros(max(1, len(human_config.corrector)), dtype=np.int64)  # one live person
    # Per action dimension, how many intervention actions so far are within
    # bc_action_eps of +-1, where BC clamps them (see Actor.log_prob).
    clamped_intervention_actions = np.zeros(action_dim)
    clamp_limit = np.float32(1.0 - agent_config.bc_action_eps)
    # Shown at the end of the progress bar: the latest evaluation's success
    # rate and the success rate of the last 20 training episodes.
    progress_stats = {}
    recent_successes = collections.deque(maxlen=20)
    # PHASE's and the takeover columns' bookkeeping. An intervention (or
    # takeover) is a maximal run of human-controlled steps; its states
    # s_0..s_K and buffer rows are kept until it ends.
    tracks_interventions = phase_config.phase or track_takeovers
    intervention_states, intervention_rows = [], []
    # With ask_repeat_boost: each finished takeover's first state (PHASE's features) and its rows.
    takeover_starts, takeover_rows = [], []
    episode_boosted = 0  # this episode's requests that raised an earlier takeover's cloning weight
    # With an oracle control: for each of its human actions, whether the
    # oracle lets BC use it (decided when the action is taken).
    intervention_cloneable = []
    # Robot-controlled states this episode since the last intervention (they
    # join D_good if the episode succeeds), their buffer rows, and the stretch
    # that led to the episode's latest takeover.
    robot_states, robot_rows, led_to_takeover = [], [], []
    label_counts = collections.Counter()
    cases = ("on_route", "split", "no_return")

    def finish_intervention(step: int, succeeded: bool = False):
        """succeeded: the takeover ended with the task's success."""
        if track_takeovers:
            online.set_takeover(intervention_rows, intervention_states[0], intervention_states[-1])
        if phase is not None:
            label_intervention(step, succeeded)
        if config.ask_repeat_boost > 0:
            first = torch.as_tensor(intervention_states[0], dtype=torch.float32, device=device)[None]
            takeover_starts.append(phase.features(first)[0])
            takeover_rows.append(list(intervention_rows))
        intervention_states.clear()
        intervention_rows.clear()

    def label_intervention(step: int, succeeded: bool):
        label = phase.label(
            np.stack(intervention_states), np.array(intervention_cloneable) if oracle else None, succeeded
        )
        intervention_cloneable.clear()
        online.set_bc([row for row, cloned in zip(intervention_rows, label.bc) if cloned])
        num_actions = len(intervention_rows)
        label_counts[label.case] += 1
        label_counts["bc_steps"] += int(label.bc.sum())
        label_counts["steps"] += num_actions
        total = sum(label_counts[case] for case in cases)
        # Cumulative label mix (pilot P1), and this intervention's details.
        metrics = {f"{case}_fraction": label_counts[case] / total for case in cases}
        metrics.update(
            interventions=total,
            bc_step_fraction=label_counts["bc_steps"] / label_counts["steps"],
            takeover_potential=label.takeover_potential,
            good_size=len(phase.good),
            support_size=len(phase.support),
        )
        metrics["shaped_states"] = len(label.centers)
        if label.case == "split":
            metrics["switch_fraction"] = label.switch / num_actions
        log_scalars(writer, "phase", metrics, step)

    first_step = 0
    if resume is not None:
        if interventions is not None or human_states is not None or idm_data is not None or focus is not None:
            raise ValueError("--resume_from does not restore Q-OIL's, the human-state or the IDM buffers, "
                             "or --intervention_ratio's list of steps")
        first_step = resume["step"] + 1
        agent.restore_training_state(resume, updates_so_far=max(0, first_step - config.start_training))
        parts = sorted(glob.glob(os.path.join(buffer_dir, "step_*.pt")))
        rows = torch.cat([torch.load(p, map_location="cpu") for p in parts]) if parts else online.rows[:0].cpu()
        if rows.shape[1] != online.rows.shape[1]:
            raise ValueError(f"saved buffer rows have {rows.shape[1]} columns, this run's buffer {online.rows.shape[1]}")
        online.rows[: len(rows)] = rows.to(online.rows.device)
        online._num_added = len(rows)
        online._size.fill_(len(rows))
        buffer_rows_saved = len(rows)
        if phase is not None:
            replay_phase(phase, online.split(rows), config.horizon)
        # A fresh episode, with fresh random streams (not the original run's).
        torch.manual_seed(config.seed + first_step)
        observation = seed_env(env, config.seed + first_step)
        if human is not None:
            human.reset()
        rebuilt = f", D_good {len(phase.good)}, support {len(phase.support)}" if phase is not None else ""
        print(f"resumed {run_dir} at step {first_step} with {len(rows)} buffer rows{rebuilt}", flush=True)
    progress = tqdm.tqdm(range(first_step, config.max_steps + 1), smoothing=0.1, disable=not config.tqdm)
    def save_checkpoint(step: int, rows_end: int):
        """Saves the agent, and the online buffer's rows up to rows_end that
        no earlier save holds, under the step's name."""
        nonlocal buffer_rows_saved
        if config.checkpoint_model:
            torch.save({"step": step, **agent.checkpoint()}, os.path.join(checkpoint_dir, f"step_{step:07d}.pt"))
        if ask_log:
            np.save(os.path.join(run_dir, "asks.npy"), np.asarray(ask_log, dtype=np.float32))
        if config.checkpoint_buffer:
            # Only the rows added since the previous save: full copies at
            # every save would grow quadratically on disk. The online buffer
            # holds one row per step and never wraps, so concatenating the
            # files in step order rebuilds it.
            path = os.path.join(buffer_dir, f"step_{step:07d}.pt")
            rows = online.rows[buffer_rows_saved:rows_end].cpu()
            if os.path.exists(path):  # a live run's last save, at a step already saved
                rows = torch.cat([torch.load(path, map_location="cpu"), rows])
            torch.save(rows, path)
            buffer_rows_saved = rows_end

    last_step = first_step + config.pretrain_steps - 1  # the last step taken
    for i in progress:
        step = i + config.pretrain_steps
        if live and human.stopped:
            break
        last_step = step
        asked = None
        if asks and not episode_handed_over:
            asked = False
            if config.ask_threshold > 0:
                state = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
                low = float(phase.standing(state, recent=True)[0]) < config.ask_threshold
                low_steps = low_steps + 1 if low else 0
                asked = low_steps >= config.ask_patience
            stuck, trouble_score = False, float("nan")
            if asks_when_stuck:
                score = own_value(observation)
                if was_human:
                    own_progress.reset(score)  # a new episode, or control has just come back
                want = stuck = own_progress.step(score)
                if predictor is not None and not was_human:
                    state = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
                    trouble_score = predictor.step(phase.features(state)[0], stuck, judged=silent)
                    veto_allowed = stuck and own_progress.since_best < 3 * max(config.ask_stall, 1)
                    if not silent and predictor.warns(trouble_score):
                        episode_warned += not stuck
                        want = True
                    elif not silent and veto_allowed and predictor.clears(trouble_score):
                        episode_vetoed += 1
                        want = False
                asked = want or asked
            if progress_gate is not None:
                with torch.no_grad():
                    task_progress = float(progress_model(torch.as_tensor(observation, dtype=torch.float32, device=device)[None])[0])
                if was_human:
                    progress_gate.reset()  # a new episode, or control has just come back
                asked = progress_gate.step(task_progress) or asked
            if ask_schedule is not None:
                scheduled = bool(ask_schedule[i]) if i < len(ask_schedule) else False
                schedule_answered = schedule_answered and scheduled
                asked = scheduled and not schedule_answered
            if asked and not was_asking and ask_schedule is None:
                ask_hold_left = config.ask_hold
            asked = (asked or ask_hold_left > 0) and not probing
            ask_hold_left = max(ask_hold_left - 1, 0)
            episode_asked_steps += asked
            if asked and not was_asking:
                episode_requests += 1
                if config.ask_repeat_boost > 0 and takeover_starts:
                    here = phase.features(torch.as_tensor(observation, dtype=torch.float32, device=device)[None])
                    distances = torch.cdist(here, torch.stack(takeover_starts))[0] / phase.standing_width
                    nearest = int(distances.argmin())
                    if distances[nearest] <= config.ask_repeat_radius:
                        online.raise_bc(takeover_rows[nearest], config.ask_repeat_boost, ASK_REPEAT_CAP)
                        episode_boosted += 1
                if config.ask_penalty > 0 and last_robot_row is not None:
                    online.add_reward(last_robot_row, -config.ask_penalty)
                    if track_returns:
                        episode_rewards[-1] -= config.ask_penalty
            was_asking = asked
        if episode_handed_over:
            asked = True  # the robot has handed this episode over: the person may act at any step
        human_action = human.act(observation, asked=asked) if human is not None else None
        intervened = human_action is not None
        if intervened and config.takeover_to_end:
            episode_handed_over = True
        if asks:
            ask_log.append((i, stuck, bool(asked), trouble_score, intervened))
        if intervened and not human_had_control:
            episode_takeovers += 1
            if config.rlif_penalty > 0 and last_robot_row is not None:
                # RLIF: the robot's action that led to the takeover.
                online.add_reward(last_robot_row, -config.rlif_penalty)
                if track_returns:
                    episode_rewards[-1] -= config.rlif_penalty
            episode_uninvited += not asked
            if predictor is not None:
                predictor.takeover()
        was_human = human_had_control = intervened
        if intervened:
            ask_hold_left = 0  # answered
            schedule_answered = schedule_answered or bool(asked)
        if intervened:
            # A keyboard's or corrector's 7-number action, cut to the env's four when it has no rotation entries.
            action = human_action if config.rotation_actions or len(human_action) == action_dim else without_rotation(human_action)
            if oracle:
                cloneable = (
                    not phase_config.oracle_correctors or human.active_corrector in phase_config.oracle_correctors
                )
                if cloneable and phase_config.oracle_advantage:
                    # Against the learner as it is at this step.
                    own_action = agent.act(observation, deterministic=True)
                    cloneable = reference_q(observation, action) > reference_q(observation, own_action)
                intervention_cloneable.append(cloneable)
        elif episode_handed_over:
            # The person let go after taking the episode over: the arm holds still, the gripper as it was.
            action = np.zeros(action_dim, dtype=np.float32)
            action[-1] = last_gripper
            episode_held_steps += 1
        elif i < config.start_training:
            action = env.action_space.sample()
            if config.gripper_intended:
                action[-1] = 1.0 if action[-1] >= 0 else -1.0
        else:
            action = agent.act(observation, intended_gripper=config.gripper_intended)

        # Launched before env.step, which runs on the CPU while the GPU
        # updates (the update is asynchronous; the next agent.act waits for
        # it). It therefore trains on transitions up to the previous step.
        # Running them in turn instead made each step about 27% slower.
        if i >= config.start_training:
            # The graphed update scans fixed prefixes of PHASE's sets (the
            # shaping support, and D_good for banded shaping scales), so it is
            # recorded again whenever one of them grows past its prefix.
            support_rows = (
                (phase.support.active, phase.good.active, phase.own_good.active, phase.own_bad.active)
                if phase is not None else None
            )
            if online_update is None or support_rows != recorded_support_rows:
                if online_update is not None and use_cuda_graph:
                    # The old graph's memory is freed when it is replaced; let
                    # its last (asynchronous) replay finish first. A Colab run
                    # hit an illegal memory access around such a re-recording.
                    torch.cuda.synchronize()
                    online_update = None
                online_update = make_update(demos_per_minibatch, online_per_minibatch)
                recorded_support_rows = support_rows
            update_info = online_update()
            if predictor is not None:
                predictor.update()

        last_gripper = float(action[-1])
        next_observation, reward, terminated, truncated, info = env.step(action)
        moved_penalty = 0.0
        if intervened and info["gave_up"] and config.give_up_penalty > 0:
            # Given up while the human was in control: the penalty is the robot's, for its last own
            # step before that takeover. Left on this step it would teach the critic that the
            # human's action was bad while the cloning term copies it.
            moved_penalty, reward = config.give_up_penalty, 0.0
        if config.rlif_penalty > 0 and info["gave_up"] and not intervened:
            reward -= config.rlif_penalty  # RLIF: given up on while the robot acted (during a takeover the takeover was charged)
        ended_by_supervisor = config.give_up_terminal and info["gave_up"]
        # Only true terminations stop bootstrapping; time-limit truncations do not.
        mask = 0.0 if terminated or (ended_by_supervisor and not intervened) else 1.0
        transition = (observation, action, reward, mask, next_observation)
        row = online.add(*transition, intervention=intervened)
        last_robot_row = None if intervened else row  # the step a request at the next state would be blamed on
        if track_returns:
            episode_rows.append(row)
            episode_rewards.append(reward)
            episode_masks.append(transition[3])
        if moved_penalty and blame_row is not None:
            online.add_reward(blame_row, -moved_penalty)
            if track_returns:
                episode_rewards[episode_rows.index(blame_row)] -= moved_penalty
        if ended_by_supervisor and intervened and blame_row is not None:
            online.set_terminal(blame_row)
            if track_returns:
                episode_masks[episode_rows.index(blame_row)] = 0.0
        if not intervened:
            blame_row = row
        if intervened and interventions is not None:
            interventions.add(*transition, intervention=True, bc=True)
        if intervened and human_states is not None:
            human_states.add(*transition, intervention=True)
        if idm_data is not None:
            idm_data.step(observation, action, next_observation, intervened)
        if tracks_interventions:
            if intervened:
                if not intervention_states:
                    intervention_states.append(observation)
                intervention_states.append(next_observation)
                intervention_rows.append(row)
                if focus is not None:
                    # This human step, and at a takeover's first step the robot's last steps before it.
                    focus.add(robot_rows[len(robot_rows) - min(len(robot_rows), config.intervention_lead):] + [row])
                if robot_states:
                    led_to_takeover = robot_states[:]
                    # The robot was stuck or the human judged it needed help from here, but
                    # nobody saw what it would have done: part of a failure.
                    takeover_weight = phase_config.standing_takeover_weight
                    if phase is not None:
                        phase.add_failed(np.array(led_to_takeover), takeover_weight)
                robot_states.clear()
                robot_rows.clear()
            else:
                if intervention_states:
                    # Handback: labeled against D_good as it stands now.
                    finish_intervention(step)
                robot_states.append(observation)
                robot_rows.append(row)
        if intervened:
            episode_intervention_steps += 1
            corrector_steps[human.active_corrector] += 1
            clamped_intervention_actions += np.abs(action) >= clamp_limit
        observation = next_observation

        if terminated or truncated:
            if track_returns:
                online.set_returns(episode_rows, discounted_returns(episode_rewards, episode_masks, agent_config.discount))
                episode_rows, episode_rewards, episode_masks = [], [], []
            if idm_data is not None:
                idm_data.end_episode()
            if tracks_interventions:
                if intervention_states:
                    finish_intervention(step, succeeded=terminated)
                if phase is not None:
                    if terminated:
                        phase.add_good(np.array(robot_states).reshape(-1, obs_dim))
                        phase.add_succeeded(next_observation)
                        if agent_config.recall_weight > 0:
                            # Its own way of succeeding from here, to recall if it gets worse.
                            online.set_bc(robot_rows)
                    else:
                        phase.add_failed(np.array(robot_states).reshape(-1, obs_dim))
                        if info["gave_up"] and len(robot_states) <= 1:
                            # Given up at the end of a takeover (the step that ends the episode may be
                            # the robot's): the robot is blamed in full for where it had led.
                            phase.add_failed(np.array(led_to_takeover).reshape(-1, obs_dim), 1.0 - takeover_weight)
                    phase.end_episode(succeeded=terminated)
                robot_states.clear()
                robot_rows.clear()
                led_to_takeover, takeover_weight = [], 0.0
            observation, _ = env.reset()
            episode = info["episode"]
            episode_metrics = {
                "return": episode["r"],
                "length": episode["l"],
                "time": episode["t"],
                "success": info["is_success"],
            }
            if human is not None:
                human.reset()
                total_intervention_steps += episode_intervention_steps
                episode_metrics.update(
                    intervention_steps=episode_intervention_steps,
                    intervention_fraction=episode_intervention_steps / episode["l"],
                    total_intervention_steps=total_intervention_steps,
                )
                if asks:
                    # Asked for help at all; share of the episode's steps spent asking; and
                    # asked without getting any (the human let it carry on, or it never needed it).
                    episode_metrics.update(
                        probe=float(probing),  # an episode in which it did not ask (its unaided success rate)
                        asked=float(episode_asked_steps > 0),
                        requests=float(episode_requests),
                        takeovers=float(episode_takeovers),
                        uninvited_takeovers=float(episode_uninvited),
                        # With --ask_repeat_boost: this episode's requests that raised an earlier takeover's weight.
                        boosted_takeovers=float(episode_boosted),
                        # With --takeover_to_end: steps the arm held still after the person took the episode over.
                        handover_held_steps=float(episode_held_steps),
                        asked_fraction=episode_asked_steps / episode["l"],
                        asked_unanswered=float(episode_asked_steps > 0 and episode_intervention_steps == 0),
                    )
                    if predictor is not None:
                        predictor.end_episode(failed=not terminated)
                        # Requests it raised before the stuck rule, stuck-rule requests it dropped, and its record.
                        episode_metrics.update(early_warnings=float(episode_warned), vetoed_requests=float(episode_vetoed),
                                               predictor_silent=float(silent),
                                               **{f"predictor_{name}": value for name, value in predictor.stats().items()})
                if len(corrector_steps) > 1:
                    for index, steps in enumerate(corrector_steps):
                        episode_metrics[f"corrector{index}_steps"] = steps
                if total_intervention_steps > 0:
                    clamped = clamped_intervention_actions / total_intervention_steps
                    episode_metrics["intervention_clamped_fraction"] = clamped.mean()
                    for dim, fraction in enumerate(clamped):
                        episode_metrics[f"intervention_clamped_fraction_dim{dim}"] = fraction
            episode_intervention_steps = 0
            low_steps = episode_asked_steps = episode_requests = 0
            was_asking, was_human, last_robot_row, blame_row = False, True, None, None
            episode_takeovers = episode_uninvited = episode_warned = episode_vetoed = episode_boosted = 0
            episode_handed_over, episode_held_steps, last_gripper = False, 0, -1.0
            human_had_control = False
            ask_hold_left = 0
            episodes_ended += 1
            probing = config.ask_probe_every > 0 and episodes_ended % config.ask_probe_every == config.ask_probe_every - 1
            silent = episodes_ended % config.ask_silent_every == config.ask_silent_every - 1
            log_scalars(writer, "training", episode_metrics, step)
            recent_successes.append(info["is_success"])
            progress_stats["train_success"] = f"{np.mean(recent_successes):.2f}"
            progress.set_postfix(progress_stats, refresh=False)

        # Logged after env.step: reading the update's values waits for it.
        if i >= config.start_training and i % config.log_interval == 0:
            log_scalars(writer, "training", update_info, step)
            log_scalars(writer, "training", actor_gradient_norms(), step)

        if i % config.eval_interval == 0:
            if live:
                # The window does not respond while the robot is tested alone.
                human.notice("Testing the robot on its own - back in a few seconds")
            video_path = None
            if video_dir is not None:
                video_path = os.path.join(video_dir, f"evaluation_{step:07d}.mp4")
            eval_metrics = evaluate(agent, eval_env, config.eval_episodes, video_path)
            log_scalars(writer, "evaluation", eval_metrics, step)
            progress_stats["eval_success"] = f"{eval_metrics['success']:.2f}"
            progress.set_postfix(progress_stats, refresh=False)
        # Files are named by the step on TensorBoard's x-axis.
        if i % config.checkpoint_interval == 0:
            # Rows of an intervention still in progress wait for the next
            # save, since PHASE writes their BC labels only when it ends.
            save_checkpoint(step, intervention_rows[0] if intervention_rows else len(online))

    if live:
        # Whatever the last interval's save does not hold, when the person
        # stops the run or it ends between intervals; a takeover in progress
        # is saved without its PHASE labels.
        save_checkpoint(last_step, len(online))
        print(f"live run saved in {run_dir}: {len(online)} steps, the last one step {last_step}", flush=True)
    writer.close()


def replay_phase(phase: Phase, batch: Batch, horizon: int):
    """Rebuilds PHASE's D_good, shaping support and record of where the robot
    succeeds from a saved buffer (rows in step order) by redoing the training
    loop's bookkeeping: each intervention is labeled when it ends, against
    D_good as it then stood, and a terminated episode adds its robot states
    after the last intervention to D_good. An episode that ended before the
    horizon without success was given up. Stored BC labels are kept as
    they are."""
    observations = batch.observations.cpu().numpy()
    next_observations = batch.next_observations.cpu().numpy()
    masks = batch.masks.cpu().numpy()
    interventions = batch.interventions.cpu().numpy() > 0
    intervention_states, robot_states, led_to_takeover, episode_start = [], [], [], 0
    for t in range(len(observations)):
        if interventions[t]:
            if not intervention_states:
                intervention_states.append(observations[t])
            intervention_states.append(next_observations[t])
            if robot_states:
                led_to_takeover = robot_states[:]
                phase.add_failed(np.stack(led_to_takeover), phase.config.standing_takeover_weight)
            robot_states.clear()
        else:
            if intervention_states:
                phase.label(np.stack(intervention_states))
                intervention_states = []
            robot_states.append(observations[t])
        terminated = masks[t] == 0
        episode_ends = terminated or t + 1 == len(observations) or (
            next_observations[t] != observations[t + 1]).any()
        if episode_ends:
            if intervention_states:
                phase.label(np.stack(intervention_states))
                intervention_states = []
            if terminated:
                phase.add_good(np.array(robot_states).reshape(-1, observations.shape[1]))
                phase.add_succeeded(next_observations[t])
            elif t + 1 < len(observations):  # the last rows may be an episode cut off, not failed
                phase.add_failed(np.array(robot_states).reshape(-1, observations.shape[1]))
                if t + 1 - episode_start < horizon and len(robot_states) <= 1:  # given up at the end of a takeover
                    phase.add_failed(np.array(led_to_takeover).reshape(-1, observations.shape[1]),
                                     1.0 - phase.config.standing_takeover_weight)
            phase.end_episode(succeeded=bool(terminated))
            robot_states, led_to_takeover, episode_start = [], [], t + 1


if __name__ == "__main__":
    main()
