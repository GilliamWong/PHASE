"""Robomimic tasks (robosuite 1.5) as Gymnasium environments.

The env is built from the env config stored in a Robomimic dataset, so online
interaction matches the setup the demonstrations were recorded in.
"""

import contextlib
import json
from typing import Mapping, Optional

import gymnasium as gym
import h5py
import numpy as np
import robosuite
from huggingface_hub import hf_hub_download
from robosuite.utils import transform_utils

# Robomimic's standard low-dimensional observation. Dataset and env
# observations are both flattened in this order by flatten_observation.
OBS_KEYS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")

# Rollout horizon Robomimic uses for Lift and Can.
DEFAULT_HORIZON = 400

_HF_REPO = "robomimic/robomimic_datasets"

# Evaluation videos: square frames from Robomimic's default viewpoint.
_RENDER_SIZE = 256
_RENDER_CAMERA = "agentview"


def download_dataset(dataset: str) -> str:
    """Downloads a low-dim Robomimic dataset, e.g. "lift/ph", and returns its path.

    Files are cached by huggingface_hub (under ~/.cache/huggingface).
    """
    task, quality = dataset.split("/")
    return hf_hub_download(
        _HF_REPO, f"v1.5/{task}/{quality}/low_dim_v15.hdf5", repo_type="dataset"
    )


def read_env_args(dataset_path: str) -> dict:
    with h5py.File(dataset_path, "r") as f:
        return json.loads(f["data"].attrs["env_args"])


def flatten_observation(obs: Mapping[str, np.ndarray]) -> np.ndarray:
    """Concatenates OBS_KEYS along the last axis (works for single steps or batches)."""
    return np.concatenate([obs[k] for k in OBS_KEYS], axis=-1).astype(np.float32)


@contextlib.contextmanager
def _use_as_global_numpy_rng(rng: np.random.RandomState):
    # robosuite's object placement samplers draw from NumPy's global RNG.
    saved = np.random.get_state()
    np.random.set_state(rng.get_state())
    try:
        yield
    finally:
        rng.set_state(np.random.get_state())
        np.random.set_state(saved)


# The entries of the 7-number pose action that remain with rotation_actions=False.
POSITION_AND_GRIPPER = (0, 1, 2, 6)


def without_rotation(action: np.ndarray) -> np.ndarray:
    """A 7-number pose action (from a keyboard or a corrector trained with
    rotation) as the four numbers a rotation_actions=False env takes."""
    return np.asarray(action)[list(POSITION_AND_GRIPPER)]


class RobomimicEnv(gym.Env):
    """A Robomimic task with a sparse success reward.

    The episode terminates on success with reward success_reward; every other
    step gives 0. Episodes are truncated after `horizon` steps, or at the step
    after abandon_episode().

    With rotation=False the gripper cannot be turned, as in Q-OIL's data
    collection: the rotation entries of every action (3 to 5 of the seven) are
    ignored, whoever acts, and replaced by the command that turns the gripper
    back to the orientation the episode started with. (Zero rotation commands
    would not hold it: the controller then follows the arm's own drift, up to
    57 degrees in 400 steps of random motion.)

    rotation_actions=False (needs rotation=False) leaves the rotation entries
    out of the action altogether: the action is the four numbers at
    POSITION_AND_GRIPPER (position, gripper), and step() fills the rest in.
    Otherwise the policy still outputs rotation entries that do nothing; its
    stored actions then carry them as noise while a keyboard's carry exact
    zeros, so a critic can tell whose step it is from them.

    With fixed_start_seed every episode starts from the same placement (the
    one that seed draws), as in Q-OIL's runs, instead of a new random one;
    envs given the same seed share it, whatever seed their resets get.

    give_up_penalty: the reward of the step at which a given-up episode ends
    (the training loop moves it to the robot's last own step when a human was
    in control at that step)
    is minus this, so the critic learns that whoever supervised judged the
    state hopeless (without it the step gives 0 and the critic keeps its own
    estimate of what would have followed).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        env_args: dict,
        horizon: int = DEFAULT_HORIZON,
        success_reward: float = 10.0,
        render_mode: Optional[str] = None,
        rotation: bool = True,
        fixed_start_seed: Optional[int] = None,
        give_up_penalty: float = 0.0,
        rotation_actions: bool = True,
    ):
        if rotation and not rotation_actions:
            raise ValueError("rotation_actions=False needs rotation=False")
        self._rotation_actions = rotation_actions
        if give_up_penalty < 0:
            raise ValueError("give_up_penalty must be non-negative")
        self._give_up_penalty = give_up_penalty
        self.render_mode = render_mode
        self._rotation = rotation
        self._fixed_start_seed = fixed_start_seed
        self._horizon = horizon
        self._success_reward = success_reward

        env_kwargs = dict(env_args["env_kwargs"])
        env_kwargs.update(
            has_renderer=False,
            has_offscreen_renderer=render_mode == "rgb_array",
            use_camera_obs=False,
            # Horizon and termination are handled here, not by robosuite.
            ignore_done=True,
        )
        self._env = robosuite.make(env_args["env_name"], **env_kwargs)

        obs_spec = self._get_obs_dict(self._env.observation_spec())
        obs_dim = flatten_observation(obs_spec).shape[-1]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        low, high = self._env.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        if not rotation and self.action_space.shape != (7,):
            raise ValueError("rotation=False needs the 7-number pose action (position, rotation, gripper)")
        if not rotation_actions:
            kept = list(POSITION_AND_GRIPPER)
            self.action_space = gym.spaces.Box(low[kept].astype(np.float32), high[kept].astype(np.float32))

        self._placement_rng = np.random.RandomState()
        self._num_steps = 0
        self._abandoned = False

    @staticmethod
    def _get_obs_dict(raw_obs: Mapping[str, np.ndarray]) -> dict:
        obs = dict(raw_obs)
        # robosuite names the object observables "object-state"; Robomimic, "object".
        obs["object"] = obs["object-state"]
        return obs

    @property
    def sim(self):
        """The MuJoCo simulation, e.g. for saving and restoring states."""
        return self._env.sim

    @property
    def gripper_closing(self) -> bool:
        """Whether the gripper's commanded opening is on the closed side of
        half open (the commands so far add up to closing)."""
        return bool(self._env.robots[0].gripper["right"].current_action[-1] > 0)

    @property
    def gripper_direction(self) -> np.ndarray:
        """The world direction the gripper points along (unit vector)."""
        return self._gripper_rotation()[:, 2]

    def _gripper_rotation(self) -> np.ndarray:
        """The gripper's orientation in the world, as a rotation matrix."""
        site = self._env.robots[0].eef_site_id["right"]
        return np.array(self._env.sim.data.site_xmat[site]).reshape(3, 3)

    def abandon_episode(self):
        """Makes the next step the episode's last: it is truncated there, as
        if it had run out of time (a live intervener giving up on it)."""
        self._abandoned = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._placement_rng = np.random.RandomState(seed)
        if self._fixed_start_seed is not None:
            self._placement_rng = np.random.RandomState(self._fixed_start_seed)
        self._free_render_context()
        with _use_as_global_numpy_rng(self._placement_rng):
            raw_obs = self._env.reset()
        self._num_steps = 0
        self._abandoned = False
        self._start_rotation = self._gripper_rotation()
        return flatten_observation(self._get_obs_dict(raw_obs)), {}

    def step(self, action):
        if not self._rotation_actions:
            if np.shape(action) != (len(POSITION_AND_GRIPPER),):
                raise ValueError(f"this env takes {len(POSITION_AND_GRIPPER)}-number actions (position, gripper); "
                                 "pass a 7-number one through without_rotation()")
            full = np.zeros(7)
            full[list(POSITION_AND_GRIPPER)] = action
            action = full
        if not self._rotation:
            # The world-frame rotation (axis times angle) back to the start,
            # which is what the controller's rotation entries command.
            back = transform_utils.quat2axisangle(
                transform_utils.mat2quat(self._start_rotation @ self._gripper_rotation().T)
            )
            action = np.array(action)
            action[3:6] = np.clip(back, -1.0, 1.0)
        raw_obs, _, _, info = self._env.step(action)
        self._num_steps += 1
        success = bool(self._env._check_success())
        # gave_up: a supervisor ended the episode here without success.
        info = dict(info, is_success=success, gave_up=self._abandoned and not success)
        reward = self._success_reward if success else -self._give_up_penalty if self._abandoned else 0.0
        truncated = (self._num_steps >= self._horizon or self._abandoned) and not success
        obs = flatten_observation(self._get_obs_dict(raw_obs))
        return obs, reward, success, truncated, info

    def render(self):
        return self.render_camera(_RENDER_CAMERA, _RENDER_SIZE)

    def render_camera(self, camera: str, size: int) -> np.ndarray:
        """A size x size image from one of the simulation's cameras."""
        # MuJoCo's offscreen buffer is upside down.
        return self._env.sim.render(width=size, height=size, camera_name=camera)[::-1]

    def _free_render_context(self):
        """Frees the simulation's rendering buffers before a reset replaces
        it. robosuite leaves that to the old simulation's garbage collection,
        which runs at some later moment, when the next simulation's OpenGL
        context is the current one: the buffers freed are then that one's
        (they are numbered alike), and its frames are black until the reset
        after. Freed here, under their own context, the later call finds
        nothing left to free."""
        context = getattr(self._env.sim, "_render_context_offscreen", None)
        if context is not None and self._env.hard_reset:
            context.gl_ctx.make_current()
            context.con.free()

    def close(self):
        self._env.close()


def seed_env(env: gym.Env, seed: int) -> np.ndarray:
    """Seeds the env's dynamics and its spaces' samplers; returns the first obs."""
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    observation, _ = env.reset(seed=seed)
    return observation
