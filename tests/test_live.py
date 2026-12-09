"""Checks the live intervener's key mapping and takeover logic with a scripted
screen (the Tk window itself is not opened)."""

import types

import gymnasium as gym
import numpy as np

from rlpd.live import (FAST, GAUGE_COLORS, GAUGE_HEIGHT, GRIPPER_WAIT_STEPS, MAIN_CAMERA, MAIN_FOVY, MAIN_PULL_BACK, MAIN_RAISE, SLOW, WRIST_CAMERA, LiveHuman, key_action,
                       draw_gauge, level_rotation, quarter_turns, screen_axes)

# A camera in front of the table looking back at the robot and a little down,
# like Robomimic's agentview: its right is world +y, it looks along -x.
AGENTVIEW = np.array([[0.0, 0.5, 0.866], [1.0, 0.0, 0.0], [0.0, 0.866, -0.5]])
# A camera looking straight down whose image right is world -y and image up
# world +x, as the Panda's wrist camera is at reset: upside down next to AGENTVIEW.
WRIST = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
DOWN = np.array([0.0, 0.0, -1.0])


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


def _rotate(vector, rotation):
    """vector turned by the rotation vector (Rodrigues' formula)."""
    angle = np.linalg.norm(rotation)
    if angle == 0:
        return vector
    axis = rotation / angle
    return (vector * np.cos(angle) + np.cross(axis, vector) * np.sin(angle)
            + axis * (axis @ vector) * (1 - np.cos(angle)))


def test_level_rotation_turns_the_gripper_straight_down():
    # Catches the rotation's sign or axis being wrong (the gripper would tip
    # further over), a gripper already level being turned, or one pointing
    # straight up (no unique axis) being left there.
    for direction in ([1.0, 0.0, 0.0], [0.0, -0.6, 0.8], [0.3, 0.4, -0.866], [0.0, 0.0, 1.0]):
        direction = np.array(direction) / np.linalg.norm(direction)
        np.testing.assert_allclose(_rotate(direction, level_rotation(direction)), DOWN, atol=1e-3)
    np.testing.assert_allclose(level_rotation(DOWN), 0.0)
    # The shortest way: a quarter turn for a gripper pointing sideways.
    np.testing.assert_allclose(np.linalg.norm(level_rotation(np.array([0.0, 1.0, 0.0]))), np.pi / 2)


def test_quarter_turns_bring_the_main_views_right_to_the_right():
    # Catches the wrist view left as mounted (upside down next to the main
    # view, so the person steers mirrored on it) or turned the wrong way.
    right, _ = screen_axes(AGENTVIEW)
    assert quarter_turns(WRIST, right) == 2
    assert quarter_turns(AGENTVIEW, right) == 0
    # A camera whose image up is the main view's right: one clockwise quarter turn.
    up_is_right = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert quarter_turns(up_is_right, right) == 1


class ScriptedScreen:
    """Each poll returns the next (held, pressed) pair of the script."""

    def __init__(self, script):
        self._script = list(script)
        self.closed = False
        self.frames, self.alerts = [], []

    def poll(self):
        held, pressed = self._script.pop(0)
        return set(held), list(pressed)

    def show(self, frames, status, alert, badge=None):
        self.frames, self.status, self.badge = frames, status, badge
        self.alerts.append(alert)


class FakeEnv:
    """The parts of RobomimicEnv the live human uses."""

    def __init__(self, gripper_closing=False, gripper_direction=DOWN):
        cameras = [MAIN_CAMERA, WRIST_CAMERA]
        self.forwards = 0
        self.sim = types.SimpleNamespace(
            model=types.SimpleNamespace(camera_name2id=cameras.index, cam_pos=np.array([[0.5, 0.0, 1.35], [0.0, 0.0, 1.0]]),
                                        cam_fovy=np.array([45.0, 75.0])),
            data=types.SimpleNamespace(cam_xmat=np.stack([AGENTVIEW.reshape(9), WRIST.reshape(9)])),
            forward=self._forward,
        )
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        self.gripper_closing = gripper_closing
        self.gripper_direction = gripper_direction
        self.abandoned = 0

    @staticmethod
    def render_camera(camera, size):
        # The wrist image has a mark at the middle of its left edge.
        frame = np.zeros((size, size, 3), np.uint8)
        if camera == WRIST_CAMERA:
            frame[size // 2, 0] = 255
        return frame

    def _forward(self):
        self.forwards += 1

    def abandon_episode(self):
        self.abandoned += 1


def _human(script, env=None, **kwargs):
    human = LiveHuman(env or FakeEnv(), ScriptedScreen(script), sleep=lambda seconds: None, **kwargs)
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
    # Letting go hands back by itself: in control for the 4 steps after the last key, then not.
    released = _human([(("d",), ("d",))] + [((), ())] * 6)
    assert [released.act(np.zeros(3)) is not None for _ in range(7)] == [True] * 5 + [False] * 2
    np.testing.assert_allclose(actions[1][:3], [0, SLOW, 0])
    np.testing.assert_allclose(actions[2], [0, 0, 0, 0, 0, 0, -1])  # in control, holding still


def test_takeover_keeps_the_grippers_side_until_space_toggles_it():
    # Catches a takeover that opens the gripper on an object the robot is
    # holding (or closes an open one), or Space not toggling.
    script = [(("r",), ("r",)), (("r",), ("space",)), (("r",), ("space",))]
    grippers = lambda env: [human.act(np.zeros(3))[-1] for human in [_human(script, env)] for _ in script]
    assert grippers(FakeEnv(gripper_closing=True)) == [1.0, -1.0, 1.0]
    assert grippers(FakeEnv(gripper_closing=False)) == [-1.0, 1.0, -1.0]
    # Space alone also takes over, and its first press already toggles.
    human = _human([((), ("space",))], FakeEnv(gripper_closing=True))
    assert human.act(np.zeros(3))[-1] == -1.0


def test_control_returns_to_the_robot_after_a_second_without_keys():
    # Catches a person who forgets Enter staying in control (every idle step
    # recorded as theirs), a hand-back while they still steer or work the
    # gripper (a Space press buys the fingers time to close), a movement key
    # after Space keeping that longer wait, or the option to hand back at
    # Enter only being ignored.
    idle = [((), ())]
    wait = GRIPPER_WAIT_STEPS + 3
    script = [(("d",), ("d",))] + idle * 3 + [((), ("space",))] + idle * (wait + 1) + [(("d",), ("d",))] + idle * 4
    human = _human(script, idle_handback_steps=3)
    controlled = [human.act(np.zeros(3)) is not None for _ in script]
    #            key, 3 idle steps  Space and its wait      handed back   key, 3 idle, handed back
    assert controlled == [True] * 4 + [True] * (1 + wait) + [False] + [True] * 4 + [False]
    # The status bar stands out while they control (each frame is drawn before its step's keys are read).
    assert human._screen.alerts == [False] + controlled[:-1]
    enter_only = _human([(("d",), ("d",))] + idle * 50, idle_handback_steps=0)
    assert all(enter_only.act(np.zeros(3)) is not None for _ in range(51))


def test_gauge_shows_the_distance_and_advises_when_to_step_in_and_let_go():
    # Catches a bar that does not grow with the distance or keeps one colour,
    # advice to step in while near (or to let go while far), the gauge drawn
    # with no distance given, or the person's keys being overridden by it.
    frame = np.zeros((64, 100, 3), np.uint8)
    near, far = draw_gauge(frame, 0.5, 1.0, 3.0), draw_gauge(frame, 9.0, 1.0, 3.0)
    assert tuple(near[0, 0]) == GAUGE_COLORS[0] and tuple(far[0, 99]) == GAUGE_COLORS[2]
    assert tuple(near[0, 60]) == (40, 40, 40) and (near[GAUGE_HEIGHT:] == 0).all() and (frame == 0).all()
    assert tuple(draw_gauge(frame, 2.0, 1.0, 3.0)[0, 0]) == GAUGE_COLORS[1]

    distances = iter([5.0, 5.0, 5.0, 0.5])
    script = [((), ()), (("d",), ("d",)), (("d",), ()), ((), ())]
    human = _human(script, distance=lambda observation: next(distances), gauge=(1.0, 3.0))
    statuses, controlled = [], []
    for _ in script:
        controlled.append(human.act(np.zeros(3)) is not None)
        statuses.append(human._screen.status)
    assert controlled == [False, True, True, True]  # far away it only advises; the keys decide
    # Each frame is drawn before its step's keys are read, so the takeover shows from the third.
    assert "5.0 from good states - STEP IN" in statuses[0] and "STEP IN" in statuses[1]
    assert "5.0 from good states" in statuses[2] and "STEP IN" not in statuses[2] and "let go" not in statuses[2]
    assert "0.5 from good states - back: let go" in statuses[3]
    assert tuple(human._screen.frames[0][0, 0]) == GAUGE_COLORS[0]
    plain = _human([((), ())])
    plain.act(np.zeros(3))
    assert "good states" not in plain._screen.status and (plain._screen.frames[0][0] == 0).all()


def test_a_request_for_help_is_shown_and_leaves_the_decision_to_the_person():
    # Catches a request that is not shown, one that takes control or hands it
    # back by itself, the request staying up once the person rescues, or a
    # request lengthening the status line (which resized the window).
    script = [((), ()), ((), ()), (("d",), ("d",)), (("d",), ())]
    human = _human(script)
    statuses, badges, controlled = [], [], []
    for asked in (False, True, True, True):
        controlled.append(human.act(np.zeros(3), asked=asked) is not None)
        statuses.append(human._screen.status)
        badges.append(human._screen.badge)
    assert controlled == [False, False, True, True]
    assert badges == [None, "Help me!", "Help me!", None]  # each picture is drawn before that step's keys are read
    assert statuses[1] == statuses[0] and "YOU" in statuses[3]
    assert human._screen.alerts == [False, False, False, True]


def test_main_view_is_raised_pulled_back_and_widened_once_per_simulation():
    # Catches the arm staying out of the picture (camera as the task defines
    # it), the camera creeping further away at every frame, or a new episode's
    # simulation being left unframed.
    env = FakeEnv()
    human = _human([((), ())] * 3, env)
    human.act(np.zeros(3))
    human.act(np.zeros(3))
    expected = np.array([0.5, 0.0, 1.35]) + MAIN_RAISE * AGENTVIEW[:, 1] + MAIN_PULL_BACK * AGENTVIEW[:, 2]
    np.testing.assert_allclose(env.sim.model.cam_pos[0], expected)
    assert env.sim.model.cam_fovy[0] == MAIN_FOVY and env.forwards == 1
    np.testing.assert_allclose(env.sim.model.cam_pos[1], [0.0, 0.0, 1.0])  # the wrist camera is left alone
    env.sim = FakeEnv().sim  # a reset builds a new simulation
    human.act(np.zeros(3))
    np.testing.assert_allclose(env.sim.model.cam_pos[0], expected)


def test_person_turns_a_tilted_gripper_only_when_levelling_is_on():
    # Catches rotation commands recorded as the person's when they gave none
    # (the default), levelling not happening when asked for, or commands past
    # the action range.
    sideways = FakeEnv(gripper_direction=np.array([1.0, 0.0, 0.0]))
    action = _human([(("r",), ("r",))], sideways).act(np.zeros(3))
    np.testing.assert_allclose(action, [0, 0, SLOW, 0, 0, 0, -1])
    action = _human([(("r",), ("r",))], sideways, level=True).act(np.zeros(3))
    np.testing.assert_allclose(action[3:6], [0.0, 1.0, 0.0])  # a quarter turn about +y, clipped to 1
    np.testing.assert_allclose(action[2], SLOW)


def test_left_hand_keys_hand_back_and_give_up_like_enter_and_backspace():
    # Catches the keys by the left hand not working (with only the far-away
    # ones a person waited out the timer every time instead).
    env = FakeEnv()
    human = _human([(("d",), ("d",)), (("d",), ("e",)), (("d",), ("d",)), (("d",), ("t",))], env)
    controlled = [human.act(np.zeros(3)) is not None for _ in range(4)]
    assert controlled == [True, False, True, True] and env.abandoned == 1


def test_backspace_gives_up_on_the_episode_without_handing_back():
    # Catches the give-up key not ending the episode, or handing the last
    # step back to the robot (the takeover would look returned, not failed).
    env = FakeEnv()
    human = _human([(("d",), ("d",)), (("d",), ("backspace",)), ((), ("backspace",))], env)
    assert human.act(np.zeros(3)) is not None and env.abandoned == 0
    assert human.act(np.zeros(3)) is not None and env.abandoned == 1
    human.reset()  # the next episode: the robot's, and it can be given up too
    assert human.act(np.zeros(3)) is None and env.abandoned == 2


def test_wrist_view_is_shown_turned_to_match_the_main_view():
    # Catches the wrist image drawn as mounted: its left edge must be drawn
    # on the right, since its right is the main view's left.
    human = _human([((), ())], frame_size=8)
    human.act(np.zeros(3))
    main, wrist = human._screen.frames
    assert main.shape == wrist.shape == (8, 8, 3)
    assert wrist[:, -1].any() and not wrist[:, 0].any()


def test_steps_run_in_real_time_for_the_person_and_faster_for_the_robot():
    # Catches the person's steps running at the robot's playback speed (too
    # fast to steer) or the speed keys being ignored.
    now, sleeps = [0.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    script = [((), ()), ((), ()), ((), ("4",)), ((), ()), (("d",), ("d",)), (("d",), ())]
    human = LiveHuman(FakeEnv(), ScriptedScreen(script), sleep=sleep, clock=lambda: now[0])
    human.reset()
    for _ in script:
        human.act(np.zeros(3))
    # No wait before the first step; real time by default, x4 after the key; 20 Hz once in control.
    np.testing.assert_allclose(sleeps, [1 / 20, 1 / 80, 1 / 80, 1 / 20, 1 / 20])


def test_notice_replaces_the_status_line_for_one_frame():
    # Catches the window showing a stale "robot" status through a long
    # evaluation (it looked hung), or the notice sticking afterwards.
    human = _human([((), ()), ((), ())])
    human.notice("Testing the robot on its own")
    assert human._screen.status == "Testing the robot on its own"
    human.act(np.zeros(3))
    assert human._screen.status.startswith("robot")


def test_closing_the_window_or_stop_ends_the_persons_part():
    # Catches a closed window crashing the run, freezing the last command, or
    # not telling the training loop to stop.
    human = _human([(("d",), ("d",))])
    assert human.act(np.zeros(3)) is not None and not human.stopped
    human._screen.closed = True
    assert human.stopped and human.act(np.zeros(3)) is None
    human = _human([])
    human.stop()
    assert human.stopped and human.act(np.zeros(3)) is None


def test_keyboard_action_has_position_and_gripper_only_for_a_four_number_env():
    # Catches the gripper landing in a position entry, or a 7-number action,
    # when the env has no rotation entries (--no-rotation_actions).
    action = key_action({"w", "r"}, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), True, 4)
    assert action.shape == (4,)
    np.testing.assert_allclose(action, [0, SLOW, SLOW, 1.0])
    assert key_action(set(), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), False, 4)[-1] == -1.0


def test_robot_gated_person_takes_over_only_while_the_robot_asks():
    # Catches keys taking over while the robot has not asked (Reward-DAgger is
    # robot-gated), keys not taking over while it asks, or giving up being
    # blocked without a request.
    script = [(("d",), ("d",)), (("d",), ()), (("d",), ()), ((), ("t",))]
    human = _human(script, robot_gated=True)
    asked = [False, False, True, False]
    controlled = [human.act(np.zeros(3), asked=a) is not None for a in asked]
    assert controlled == [False, False, True, True]  # once in control, the person keeps it
    gave_up = _human([((), ("t",))], robot_gated=True)
    gave_up.act(np.zeros(3), asked=False)
    assert gave_up._env.abandoned
