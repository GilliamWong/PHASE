"""A person at the keyboard as the intervener (--gate=live).

LiveHuman has SyntheticHuman's interface (reset() at each episode start,
act() at each step), so the training loop treats the two alike. It shows the
robot in a window and lets the person take over, steer the arm and hand back:

    W / S       away from / toward the main camera      R / F    up / down
    A / D       left / right on the main view           Shift    faster (hold)
    Space       close / open the gripper                P        pause
    Enter       hand control back to the robot
    1 - 4       how fast the robot's own steps play (x real time)

The person moves the gripper but does not turn it (the rotation entries of
their actions stay 0): Lift and Can are done with it pointing down, and fewer
keys are easier to steer with.

Pressing any movement key or Space takes over. Movement keys are mapped
through the main camera's pose, so "left" is left on the screen whatever the
task's camera. While the person controls, steps run in real time (the
controller's 20 Hz); while the robot does, at the chosen multiple of it.

The window (TkScreen) is kept apart from the decisions (LiveHuman), which are
tested with a scripted screen.
"""

import time
from typing import List, Optional, Protocol, Set, Tuple

import numpy as np

CONTROL_HZ = 20.0  # robosuite's control rate for the Robomimic tasks
MOVE_KEYS = {"w", "s", "a", "d", "r", "f"}
SLOW, FAST = 0.5, 1.0  # action magnitude without / with Shift, in [-1, 1]


class Screen(Protocol):
    def poll(self) -> Tuple[Set[str], List[str]]:
        """The keys held now, and the keys pressed since the last poll."""

    def show(self, frames: List[np.ndarray], status: str) -> None:
        """Draws the camera frames side by side with a status line."""

    @property
    def closed(self) -> bool:
        """True once the person has closed the window."""


def screen_axes(camera_rotation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """From a camera's world rotation matrix (columns: its right, up and
    backward directions, MuJoCo's convention), the horizontal world directions
    that look "right" and "away" on its image, as unit vectors."""
    right = camera_rotation[:, 0] * np.array([1.0, 1.0, 0.0])
    away = -camera_rotation[:, 2] * np.array([1.0, 1.0, 0.0])
    return right / np.linalg.norm(right), away / np.linalg.norm(away)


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


class LiveHuman:
    """Call reset() at the start of every episode and act() at every step."""

    def __init__(self, env, screen: Screen, frame_size: int = 384, sleep=time.sleep, clock=time.perf_counter):
        """env is the RobomimicEnv being trained on (built with
        render_mode="rgb_array")."""
        self._env = env
        self._screen = screen
        # The main view, and a second angle to judge depth by: from the side
        # where the task has that camera (Lift), else from the gripper (Can).
        names = [env.sim.model.camera_id2name(i) for i in range(env.sim.model.ncam)]
        self._cameras = ("agentview", "sideview" if "sideview" in names else "robot0_eye_in_hand")
        self._frame_size = frame_size
        self._sleep, self._clock = sleep, clock
        self.active_corrector = 0  # one person; the training loop's logs index by it
        self._action_dim = env.action_space.shape[0]
        self._controlling = False
        self._gripper_closed = False
        self._paused = False
        self._watch_speed = 2.0
        self._last_step = None
        self._episodes = self._takeovers = 0

    def reset(self):
        self._controlling = False
        self._gripper_closed = False
        self._episodes += 1

    def act(self, observation: np.ndarray) -> Optional[np.ndarray]:
        """The person's action if they control this step, else None."""
        if self._screen.closed:
            return None  # window closed: the run goes on without interventions
        held, pressed = self._draw_and_poll()
        while self._paused and not self._screen.closed:
            self._sleep(0.02)
            held, pressed = self._draw_and_poll()
        if "return" in pressed:
            self._controlling = False
        elif not self._controlling and (held & MOVE_KEYS or "space" in pressed):
            self._controlling = True
            self._takeovers += 1
            # The gripper stays as the robot last commanded it.
            last = self._env.last_action
            self._gripper_closed = last is not None and last[-1] > 0
        for key in pressed:
            if key in ("1", "2", "3", "4"):
                self._watch_speed = float(key)
            elif key == "space" and self._controlling:
                self._gripper_closed = not self._gripper_closed
        self._pace(CONTROL_HZ if self._controlling else CONTROL_HZ * self._watch_speed)
        if not self._controlling:
            return None
        right, away = screen_axes(self._camera_rotation(self._cameras[0]))
        return key_action(held, right, away, self._gripper_closed, self._action_dim)

    def _draw_and_poll(self) -> Tuple[Set[str], List[str]]:
        frames = [
            self._env.sim.render(width=self._frame_size, height=self._frame_size, camera_name=camera)[::-1]
            for camera in self._cameras
        ]
        who = "YOU (Enter hands back)" if self._controlling else "robot (move keys or Space take over)"
        status = (f"{who}   episode {self._episodes}   takeovers {self._takeovers}   "
                  f"robot speed x{self._watch_speed:g}{'   PAUSED (P)' if self._paused else ''}")
        self._screen.show(frames, status)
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
            "Enter hand back  P pause  1-4 robot speed  (click this window first)")).pack(fill="x")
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
