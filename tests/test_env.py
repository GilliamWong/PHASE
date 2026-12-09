"""Checks that the online env reproduces the Robomimic demos' observations."""

import h5py
import numpy as np
import pytest

from rlpd.env import OBS_KEYS, RobomimicEnv, flatten_observation, read_env_args


def cached_dataset(name):
    """Path to an already-downloaded Robomimic dataset; skips the test otherwise."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    task, quality = name.split("/")
    try:
        return hf_hub_download(
            "robomimic/robomimic_datasets",
            f"v1.5/{task}/{quality}/low_dim_v15.hdf5",
            repo_type="dataset",
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip(f"{name} not downloaded; run training once to fetch it")


@pytest.mark.parametrize("name", ["lift/ph", "can/ph"])
def test_env_observations_match_demo_observations(name):
    # Catches online observations that differ from the demos' (key order,
    # robosuite's "object-state" naming), restoring each recorded state into
    # the demo's own model as Robomimic does.
    path = cached_dataset(name)
    env = RobomimicEnv(read_env_args(path))
    with h5py.File(path) as f:
        demo = f["data/demo_0"]
        states = demo["states"][:]
        demo_obs = flatten_observation({k: demo["obs"][k][:] for k in OBS_KEYS})
        model_xml = demo.attrs["model_file"]

    robosuite_env = env.unwrapped._env
    robosuite_env.reset_from_xml_string(model_xml)
    # Visit every state in order: some robosuite observables reuse values cached
    # by the previous update, as they did when the demos were recorded.
    for t in range(len(states)):
        env.sim.set_state_from_flattened(states[t])
        env.sim.forward()
        raw = robosuite_env._get_observations(force_update=True)
        online = flatten_observation(env._get_obs_dict(raw))
        np.testing.assert_allclose(online, demo_obs[t], atol=1e-5)


def test_seeded_resets_are_reproducible():
    # Catches object placement drawing from NumPy's unseeded global RNG.
    env_args = read_env_args(cached_dataset("lift/ph"))
    env_a, env_b = RobomimicEnv(env_args), RobomimicEnv(env_args)

    obs_a, _ = env_a.reset(seed=3)
    np.random.seed(123)  # unrelated global RNG use must not change placements
    obs_b, _ = env_b.reset(seed=3)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert not np.allclose(env_a.reset()[0], obs_a)  # later resets still vary


def test_fixed_start_gives_every_episode_and_every_env_the_same_placement():
    # Catches later episodes drawing new placements, the evaluation env
    # (seeded differently) getting another placement than training, or every
    # fixed-start seed giving the same one.
    env_args = read_env_args(cached_dataset("lift/ph"))
    train, evaluation = RobomimicEnv(env_args, fixed_start_seed=5), RobomimicEnv(env_args, fixed_start_seed=5)
    first, _ = train.reset(seed=1)
    train.step(train.action_space.sample())
    np.testing.assert_array_equal(train.reset()[0], first)
    np.testing.assert_array_equal(evaluation.reset(seed=99)[0], first)
    assert not np.allclose(RobomimicEnv(env_args, fixed_start_seed=6).reset()[0], first)


def test_abandoned_episode_ends_at_the_next_step_and_reset_clears_it():
    # Catches a given-up episode running on to the horizon, or the next
    # episode ending at its first step as well.
    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")))
    env.reset(seed=0)
    still = np.zeros(7, dtype=np.float32)
    *_, truncated, info = env.step(still)
    assert not truncated and not info["gave_up"]
    env.abandon_episode()
    _, reward, terminated, truncated, info = env.step(still)
    assert truncated and not terminated and reward == 0 and not info["is_success"] and info["gave_up"]
    env.reset()
    *_, truncated, info = env.step(still)
    assert not truncated and not info["gave_up"]


def test_give_up_penalty_is_the_reward_of_the_step_that_ends_a_given_up_episode():
    # Catches the penalty on ordinary steps, on a later episode, or missing.
    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")), give_up_penalty=3.0)
    env.reset(seed=0)
    still = np.zeros(7, dtype=np.float32)
    assert env.step(still)[1] == 0
    env.abandon_episode()
    _, reward, terminated, truncated, _ = env.step(still)
    assert reward == -3.0 and truncated and not terminated
    env.reset()
    assert env.step(still)[1] == 0


def test_gripper_state_follows_the_commands_and_the_arm():
    # Catches the gripper's side read from the wrong finger or sign (a live
    # takeover would open a closed gripper), and the pointing direction read
    # from the wrong axis.
    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")))
    env.reset(seed=0)
    assert not env.gripper_closing  # half open at reset counts as open
    assert env.gripper_direction[2] < -0.95  # pointing down at the table
    close, open_, tilt = (np.array([0, 0, 0, *turn, grip], dtype=np.float32)
                          for turn, grip in (((0, 0, 0), 1), ((0, 0, 0), -1), ((0, 1, 0), 1)))
    env.step(close)
    assert env.gripper_closing
    env.step(open_)
    env.step(open_)
    assert not env.gripper_closing
    for _ in range(20):
        env.step(tilt)
    assert env.gripper_direction[2] > -0.5  # turned well away from straight down


def test_without_rotation_the_gripper_keeps_its_orientation_but_still_moves():
    # Catches rotation commands still turning the gripper, the orientation
    # drifting as the arm moves (zeroed rotation commands let it), or the
    # whole action being dropped, when the env is built with rotation off.
    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")), rotation=False)
    observation, _ = env.reset(seed=0)
    start = env.gripper_direction
    turn_and_rise = np.array([0, 0, 1, 1, 1, 1, -1], dtype=np.float32)
    for _ in range(30):
        moved, *_ = env.step(turn_and_rise)
    assert np.degrees(np.arccos(np.clip(start @ env.gripper_direction, -1, 1))) < 3
    eef_height = 10 + 2  # the object's 10 numbers, then the gripper's x, y, z
    assert moved[eef_height] > observation[eef_height] + 0.05
    np.testing.assert_array_equal(turn_and_rise, [0, 0, 1, 1, 1, 1, -1])  # the caller's action is not edited


def test_rendering_survives_an_old_simulation_being_freed():
    # Catches black frames for the rest of an episode once Python frees an
    # earlier simulation's OpenGL context (which happened as soon as the
    # learner was built: a live intervener saw nothing for the first episode).
    import gc

    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")), render_mode="rgb_array")
    env.reset(seed=0)
    env.reset()  # the first simulation is now garbage
    assert env.render_camera("agentview", 32).mean() > 50
    gc.collect()
    assert env.render_camera("agentview", 32).mean() > 50


def test_without_rotation_actions_the_env_takes_position_and_gripper_only():
    # Catches the four numbers landing in the wrong entries (the gripper read
    # as a rotation, say), a 7-number action slipping through, or the
    # orientation no longer being held.
    from rlpd.env import POSITION_AND_GRIPPER, without_rotation

    env = RobomimicEnv(read_env_args(cached_dataset("lift/ph")), rotation=False, rotation_actions=False)
    assert env.action_space.shape == (4,)
    observation, _ = env.reset(seed=0)
    start = env.gripper_direction
    rise_and_close = np.array([0, 0, 1, 1], dtype=np.float32)
    for _ in range(30):
        moved, *_ = env.step(rise_and_close)
    eef_height = 10 + 2
    assert moved[eef_height] > observation[eef_height] + 0.05
    assert env.gripper_closing
    assert np.degrees(np.arccos(np.clip(start @ env.gripper_direction, -1, 1))) < 3
    with pytest.raises(ValueError):
        env.step(np.zeros(7))
    np.testing.assert_array_equal(without_rotation(np.arange(7.0)), [0, 1, 2, 6])
    assert POSITION_AND_GRIPPER == (0, 1, 2, 6)
    with pytest.raises(ValueError):
        RobomimicEnv(read_env_args(cached_dataset("lift/ph")), rotation=True, rotation_actions=False)
