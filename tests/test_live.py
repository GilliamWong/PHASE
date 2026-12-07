"""Checks the live intervener's key mapping and takeover logic with a scripted
screen (the Tk window itself is not opened)."""

import types

import gymnasium as gym
import numpy as np

from rlpd.live import FAST, SLOW, LiveHuman, key_action, screen_axes

# A camera in front of the table looking back at the robot and a little down,
# like Robomimic's agentview: its right is world +y, it looks along -x.
AGENTVIEW = np.array([[0.0, 0.5, 0.866], [1.0, 0.0, 0.0], [0.0, 0.866, -0.5]])


def test_screen_axes_are_the_cameras_horizontal_right_and_away():
    # Catches left/right or toward/away swapped (the person would steer
    # mirrored), or a tilted camera leaking into the vertical axis.
    right, away = screen_axes(AGENTVIEW)
    np.testing.assert_allclose(right, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(away, [-1.0, 0.0, 0.0], atol=1e-6)


def test_key_action_moves_along_the_screen_and_sets_the_gripper():
    # Catches a key bound to the wrong axis or sign, Shift ignored, opposite
    # keys not cancelling, or the gripper command on the wrong entry.
    right, away = screen_axes(AGENTVIEW)
    np.testing.assert_allclose(key_action({"d"}, right, away, False, 7), [0, SLOW, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(key_action({"w", "shift"}, right, away, True, 7), [-FAST, 0, 0, 0, 0, 0, 1])
    # No key turns the gripper: the rotation entries stay 0.
    np.testing.assert_allclose(key_action({"r", "q", "e"}, right, away, False, 7), [0, 0, SLOW, 0, 0, 0, -1])
    np.testing.assert_allclose(key_action({"a", "d", "f"}, right, away, False, 7), [0, 0, -SLOW, 0, 0, 0, -1])


class ScriptedScreen:
    """Each poll returns the next (held, pressed) pair of the script."""

    def __init__(self, script):
        self._script = list(script)
        self.closed = False
        self.statuses = []

    def poll(self):
        held, pressed = self._script.pop(0)
        return set(held), list(pressed)

    def show(self, frames, status):
        self.statuses.append(status)


def _env(last_action=None):
    model = types.SimpleNamespace(
        ncam=2, camera_id2name=lambda i: ["agentview", "sideview"][i],
        camera_name2id=lambda name: ["agentview", "sideview"].index(name),
    )
    sim = types.SimpleNamespace(
        model=model, data=types.SimpleNamespace(cam_xmat=np.stack([AGENTVIEW.reshape(9)] * 2)),
        render=lambda width, height, camera_name: np.zeros((height, width, 3), np.uint8),
    )
    return types.SimpleNamespace(sim=sim, action_space=gym.spaces.Box(-1, 1, (7,), np.float32), last_action=last_action)


def _human(script, env=None, **kwargs):
    human = LiveHuman(env or _env(), ScriptedScreen(script), sleep=lambda seconds: None, **kwargs)
    human.reset()
    return human


def test_person_takes_over_with_a_move_key_and_hands_back_with_enter():
    # Catches the robot keeping control while keys are held, control lost when
    # the keys are released (a pause mid-takeover must stay the person's), or
    # Enter not handing back.
    script = [((), ()), (("d",), ("d",)), ((), ()), (("d",), ()), ((), ("return",)), ((), ())]
    human = _human(script)
    actions = [human.act(np.zeros(3)) for _ in script]
    assert [a is not None for a in actions] == [False, True, True, True, False, False]
    np.testing.assert_allclose(actions[1][:3], [0, SLOW, 0])
    np.testing.assert_allclose(actions[2][:3], [0, 0, 0])  # in control, holding still


def test_takeover_keeps_the_robots_gripper_until_space_toggles_it():
    # Catches a takeover that opens the gripper on an object the robot is
    # holding, or Space not toggling.
    holding = np.array([0, 0, 0, 0, 0, 0, 1.0])
    script = [(("r",), ("r",)), (("r",), ("space",)), (("r",), ("space",))]
    human = _human(script, _env(last_action=holding))
    grippers = [human.act(np.zeros(3))[-1] for _ in script]
    assert grippers == [1.0, -1.0, 1.0]
    # Space alone also takes over, and its first press already toggles.
    human = _human([((), ("space",))], _env(last_action=holding))
    assert human.act(np.zeros(3))[-1] == -1.0


def test_steps_run_in_real_time_for_the_person_and_faster_for_the_robot():
    # Catches the person's steps running at the robot's playback speed (too
    # fast to steer) or the speed keys being ignored.
    now, sleeps = [0.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    script = [((), ()), ((), ()), ((), ("4",)), ((), ()), (("d",), ("d",)), (("d",), ())]
    human = LiveHuman(_env(), ScriptedScreen(script), sleep=sleep, clock=lambda: now[0])
    human.reset()
    for _ in script:
        human.act(np.zeros(3))
    # No wait before the first step; x2 by default, x4 after the key; 20 Hz once in control.
    np.testing.assert_allclose(sleeps, [1 / 40, 1 / 80, 1 / 80, 1 / 20, 1 / 20])


def test_closing_the_window_leaves_the_robot_alone():
    # Catches a closed window crashing the run or freezing the last command.
    human = _human([(("d",), ("d",))])
    assert human.act(np.zeros(3)) is not None
    human._screen.closed = True
    assert human.act(np.zeros(3)) is None
