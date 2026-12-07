"""A person at the keyboard as the intervener (--gate=live).

LiveHuman has SyntheticHuman's interface (reset() at each episode start,
act() at each step), so the training loop treats the two alike. It shows the
robot in a window and lets the person take over, steer the arm and hand back:

    W / S       away from / toward the main camera      R / F        up / down
    A / D       left / right on the main view           Shift        faster (hold)
    Space       close / open the gripper                P            pause
    Enter       hand control back to the robot          Backspace    give up on this episode
    1 - 4       how fast the robot's own steps play (x real time)

The window shows the main view and the wrist camera's, which looks down the
gripper at what it points at (turned so that left, right and away are as on
the main view).

Pressing any movement key or Space takes over. Movement keys are mapped
through the main camera's pose, so "left" is left on the screen whatever the
task's camera. The gripper stays on the side (closing or opening) the robot
left it on until Space. While the person controls, steps run in real time
(the controller's 20 Hz); while the robot does, at the chosen multiple of it.

The person does not turn the gripper: the rotation entries of their actions
are 0, and an episode in which the robot has turned it away is one to give up
on. With level=True (--live_level) it is instead turned back to point
straight down while they control (level_rotation), and those rotation
commands are recorded as their actions like the rest.

Backspace gives up on an episode that cannot be saved: it ends at this step,
as a failure. Closing the window ends the run (the training loop checks
`stopped`, and saves).

The window (TkScreen) is kept apart from the decisions (LiveHuman), which are
tested with a scripted screen.
"""

import time
from typing import List, Optional, Protocol, Set, Tuple

import numpy as np

CONTROL_HZ = 20.0  # robosuite's control rate for the Robomimic tasks
MOVE_KEYS = {"w", "s", "a", "d", "r", "f"}
SLOW, FAST = 0.5, 1.0  # action magnitude without / with Shift, in [-1, 1]
MAIN_CAMERA, WRIST_CAMERA = "agentview", "robot0_eye_in_hand"
DOWN = np.array([0.0, 0.0, -1.0])


class Screen(Protocol):
    def poll(self) -> Tuple[Set[str], List[str]]:
        """The keys held now, and the keys pressed since the last poll."""
        ...

    def show(self, frames: List[np.ndarray], status: str) -> None:
        """Draws the camera frames side by side with a status line."""
        ...

    @property
    def closed(self) -> bool:
        """True once the person has closed the window."""
        ...


def screen_axes(camera_rotation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """From a camera's world rotation matrix (columns: its right, up and
    backward directions, MuJoCo's convention), the horizontal world directions
    that look "right" and "away" on its image, as unit vectors."""
    right = camera_rotation[:, 0] * np.array([1.0, 1.0, 0.0])
    away = -camera_rotation[:, 2] * np.array([1.0, 1.0, 0.0])
    return right / np.linalg.norm(right), away / np.linalg.norm(away)


def quarter_turns(camera_rotation: np.ndarray, right: np.ndarray) -> int:
    """How many clockwise quarter turns of a camera's image bring the world
    direction `right` nearest to pointing right on it."""
    angle = np.arctan2(right @ camera_rotation[:, 1], right @ camera_rotation[:, 0])
    return int(np.rint(angle / (np.pi / 2))) % 4


def key_action(held: Set[str], right: np.ndarray, away: np.ndarray, gripper_closed: bool, action_dim: int) -> np.ndarray:
    """The arm command for the keys held: a position delta along the screen's
    directions (and world up), no rotation, and the gripper (last entry: +1
    closed, -1 open). Opposite keys cancel."""
    speed = FAST if "shift" in held else SLOW
    move = (
        (("d" in held) - ("a" in held)) * right
        + (("w" in held) - ("s" in held)) * away
        + (("r" in held) - ("f" in held)) * np.array([0.0, 0.0, 1.0])
    )
    action = np.zeros(action_dim, dtype=np.float32)
    action[:3] = speed * move
    action[-1] = 1.0 if gripper_closed else -1.0
    return np.clip(action, -1.0, 1.0)


def level_rotation(direction: np.ndarray) -> np.ndarray:
    """The rotation (axis times angle in radians, world frame) that turns a
    gripper pointing along `direction` to point straight down by the shortest
    way. Given as the action's rotation entries, it levels the gripper over a
    second or two (measured in the simulator from a 100-degree tilt)."""
    axis = np.cross(direction, DOWN)
    sine, cosine = np.linalg.norm(axis), float(direction @ DOWN)
    if sine < 1e-6:  # already down, or straight up (then any horizontal axis)
        return np.zeros(3) if cosine > 0 else np.array([np.pi, 0.0, 0.0])
    return axis / sine * np.arctan2(sine, cosine)


class LiveHuman:
    """Call reset() at the start of every episode and act() at every step."""

    def __init__(self, env, screen: Screen, level: bool = False, frame_size: int = 384,
                 sleep=time.sleep, clock=time.perf_counter):
        """env is the RobomimicEnv being trained on (built with
        render_mode="rgb_array"), already reset."""
        self._env = env
        self._screen = screen
        self._level = level
        self._frame_size = frame_size
        self._sleep, self._clock = sleep, clock
        self.active_corrector = 0  # one person; the training loop's logs index by it
        self._action_dim = env.action_space.shape[0]
        # The wrist camera is mounted at some turn about its view; its image
        # is shown turned so that the main view's right is its right.
        right, _ = screen_axes(self._camera_rotation(MAIN_CAMERA))
        self._wrist_turns = quarter_turns(self._camera_rotation(WRIST_CAMERA), right)
        self._controlling = False
        self._gripper_closed = False
        self._paused = False
        self._stopped = False
        self._watch_speed = 2.0
        self._last_step = None
        self._episodes = self._takeovers = self._given_up = 0

    @property
    def stopped(self) -> bool:
        """True once the person has closed the window or stop() was called:
        the run should end."""
        return self._stopped or self._screen.closed

    def stop(self):
        self._stopped = True

    def reset(self):
        self._controlling = False
        self._episodes += 1

    def act(self, observation: np.ndarray) -> Optional[np.ndarray]:
        """The person's action if they control this step, else None."""
        if self.stopped:
            return None
        held, pressed = self._draw_and_poll()
        while self._paused and not self.stopped:
            self._sleep(0.02)
            held, pressed = self._draw_and_poll()
        if "backspace" in pressed:
            # This step is the episode's last. Whoever controls it still does:
            # a takeover given up on ends with the failed episode, not handed back.
            self._env.abandon_episode()
            self._given_up += 1
        if "return" in pressed:
            self._controlling = False
        elif not self._controlling and (held & MOVE_KEYS or "space" in pressed):
            self._controlling = True
            self._takeovers += 1
            self._gripper_closed = self._env.gripper_closing
        for key in pressed:
            if key in ("1", "2", "3", "4"):
                self._watch_speed = float(key)
            elif key == "space" and self._controlling:
                self._gripper_closed = not self._gripper_closed
        self._pace(CONTROL_HZ if self._controlling else CONTROL_HZ * self._watch_speed)
        if not self._controlling:
            return None
        right, away = screen_axes(self._camera_rotation(MAIN_CAMERA))
        action = key_action(held, right, away, self._gripper_closed, self._action_dim)
        if self._level:
            action[3:6] = np.clip(level_rotation(self._env.gripper_direction), -1.0, 1.0)
        return action

    def _draw_and_poll(self) -> Tuple[Set[str], List[str]]:
        size = self._frame_size
        # MuJoCo's offscreen buffer is upside down.
        main = self._env.sim.render(width=size, height=size, camera_name=MAIN_CAMERA)[::-1]
        wrist = np.rot90(self._env.sim.render(width=size, height=size, camera_name=WRIST_CAMERA)[::-1], -self._wrist_turns)
        who = "YOU (Enter hands back)" if self._controlling else "robot (move keys or Space take over)"
        status = (f"{who}   episode {self._episodes}   takeovers {self._takeovers}   given up {self._given_up}   "
                  f"robot speed x{self._watch_speed:g}{'   PAUSED (P)' if self._paused else ''}")
        self._screen.show([main, wrist], status)
        held, pressed = self._screen.poll()
        if "p" in pressed:
            self._paused = not self._paused
        return held, pressed

    def _camera_rotation(self, camera: str) -> np.ndarray:
        sim = self._env.sim
        return np.array(sim.data.cam_xmat[sim.model.camera_name2id(camera)]).reshape(3, 3)

    def _pace(self, hz: float):
        now = self._clock()
        if self._last_step is not None:
            wait = 1.0 / hz - (now - self._last_step)
            if wait > 0:
                self._sleep(wait)
        self._last_step = self._clock()


class TkScreen:
    """A Tk window: the camera frames, a status line, and the keys held while
    it has the focus (so typing elsewhere does not move the robot)."""

    def __init__(self, title: str = "PHASE live intervention"):
        import tkinter

        self._tk = tkinter
        self._root = tkinter.Tk()
        self._root.title(title)
        self._image_label = tkinter.Label(self._root)
        self._image_label.pack()
        self._status = tkinter.StringVar()
        tkinter.Label(self._root, textvariable=self._status, font=("Consolas", 11), anchor="w").pack(fill="x")
        tkinter.Label(self._root, font=("Consolas", 9), anchor="w", justify="left", text=(
            "W/S away/toward  A/D left/right  R/F up/down  Space gripper  Shift fast\n"
            "Enter hand back  Backspace give up on the episode  P pause  1-4 robot speed\n"
            "Left: main view. Right: looking down the gripper. Close the window to stop and save."
            "  (click this window first)")).pack(fill="x")
        self._held: Set[str] = set()
        self._pressed: List[str] = []
        self._photo = None
        self.closed = False
        self._root.bind("<KeyPress>", self._on_press)
        self._root.bind("<KeyRelease>", self._on_release)
        self._root.bind("<FocusOut>", lambda event: self._held.clear())
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _name(event) -> str:
        key = event.keysym.lower()
        return "shift" if key.startswith("shift") else key

    def _on_press(self, event):
        key = self._name(event)
        if key not in self._held:  # the OS repeats a held key's press
            self._pressed.append(key)
        self._held.add(key)

    def _on_release(self, event):
        self._held.discard(self._name(event))

    def _on_close(self):
        self.closed = True
        self._root.destroy()

    def poll(self) -> Tuple[Set[str], List[str]]:
        if not self.closed:
            self._root.update()
        pressed, self._pressed = self._pressed, []
        return set(self._held), pressed

    def show(self, frames: List[np.ndarray], status: str) -> None:
        if self.closed:
            return
        image = np.ascontiguousarray(np.concatenate(frames, axis=1))
        height, width = image.shape[:2]
        header = f"P6 {width} {height} 255 ".encode()
        self._photo = self._tk.PhotoImage(data=header + image.tobytes(), format="PPM")
        self._image_label.configure(image=self._photo)
        self._status.set(status)
