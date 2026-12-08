"""A person at the keyboard as the intervener (--gate=live).

LiveHuman has SyntheticHuman's interface (reset() at each episode start,
act() at each step), so the training loop treats the two alike. It shows the
robot in a window and lets the person take over, steer the arm and hand back:

    W / S       away from / toward the main camera      R / F        up / down
    A / D       left / right on the main view           Shift        faster (hold)
    Space       close / open the gripper                P            pause
    E / Enter   hand control back to the robot          T / Backspace   give up on this episode
    1 - 4       how fast the robot's own steps play: x0.5, x1, x2, x4 of real time

The window shows the main view (the task's agentview camera, raised, pulled
back and widened so the arm stays in the picture) and the wrist camera's,
which looks down the gripper at what it points at (turned so that left, right
and away are as on the main view). The status line turns red while the person
controls.

Pressing any movement key or Space takes over. Control goes back to the robot
at E or Enter, or by itself as soon as the person lets go: once no movement
key has been held and Space not pressed for idle_handback_steps steps (4,
i.e. 0.2 s, by default: long enough to change keys without losing control).
Space buys GRIPPER_WAIT_STEPS more: a person lets go of the movement keys to
work the gripper, and the fingers need the time to close before they move on
(without it the robot took control back in the middle of a grasp).
That is how a SpaceMouse hands back, with no input, and every step a person
stays in control is recorded as an action of theirs (in a first 40,000-step
session with a one-second wait and only the far-away Enter, every hand-back
was by the wait, and the waiting was a quarter of the recorded steps). Movement keys are mapped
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
from typing import Callable, List, Optional, Protocol, Set, Tuple

import numpy as np

CONTROL_HZ = 20.0  # robosuite's control rate for the Robomimic tasks
MOVE_KEYS = {"w", "s", "a", "d", "r", "f"}
HAND_BACK_KEYS, GIVE_UP_KEYS = {"e", "return"}, {"t", "backspace"}  # one of each by the left hand
SLOW, FAST = 0.5, 1.0  # action magnitude without / with Shift, in [-1, 1]
MAIN_CAMERA, WRIST_CAMERA = "agentview", "robot0_eye_in_hand"
# The main view as shown: the camera's vertical field of view (degrees), and
# how far it is moved along its own up and backward directions (meters). As
# the tasks define it, the arm is mostly above the picture.
MAIN_FOVY, MAIN_RAISE, MAIN_PULL_BACK = 60.0, 0.25, 0.3
WATCH_SPEEDS = {"1": 0.5, "2": 1.0, "3": 2.0, "4": 4.0}  # of real time, for the robot's steps
GRIPPER_WAIT_STEPS = 16  # further steps (0.8 s) a Space press keeps control without keys
GAUGE_HEIGHT = 16  # rows of the main view the distance gauge covers
HELP_BADGE = "Help me!"  # shown while the robot asks for help
READY_BADGE = "I've got it!"  # shown while the person controls and the robot signals it can carry on
BADGE_COLORS = {HELP_BADGE: "#d32f2f", READY_BADGE: "#2e7d32"}  # red, green
GAUGE_COLORS = ((46, 160, 67), (227, 160, 8), (211, 47, 47))  # near the good states, in between, far
DOWN = np.array([0.0, 0.0, -1.0])


class Screen(Protocol):
    def poll(self) -> Tuple[Set[str], List[str]]:
        """The keys held now, and the keys pressed since the last poll."""
        ...

    def show(self, frames: List[np.ndarray], status: str, alert: bool, badge: Optional[str] = None) -> None:
        """Draws the camera frames side by side with a status line, which
        stands out while alert (the person controls). badge: HELP_BADGE or
        READY_BADGE, shown in a small box at the top right, or None."""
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


def draw_gauge(frame: np.ndarray, distance: float, near: float, far: float) -> np.ndarray:
    """A copy of frame with a bar along its top edge whose length is the
    robot's distance from the good states (the full width is twice `far`):
    green up to `near`, amber up to `far`, red beyond, a white tick at each."""
    frame = frame.copy()
    width = frame.shape[1]
    scale = width / (2 * far)
    frame[:GAUGE_HEIGHT] = 40
    frame[:GAUGE_HEIGHT, : int(round(min(distance * scale, width)))] = GAUGE_COLORS[(distance > near) + (distance > far)]
    for mark in (near, far):
        frame[:GAUGE_HEIGHT, int(mark * scale)] = 255
    return frame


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

    def __init__(self, env, screen: Screen, level: bool = False, idle_handback_steps: int = 4,
                 frame_size: int = 384, sleep=time.sleep, clock=time.perf_counter,
                 distance: Optional[Callable[[np.ndarray], float]] = None, gauge: Tuple[float, float] = (1.0, 3.0)):
        """env is the RobomimicEnv being trained on (built with
        render_mode="rgb_array"), already reset. idle_handback_steps: 0 hands
        back at Enter only. distance, if given, maps an observation to the
        robot's distance from the good states; it is then shown as a gauge
        (see draw_gauge; gauge is its near and far marks) with advice in the
        status line: step in beyond far, let go once within near. The person
        still decides."""
        self._env = env
        self._distance, self._gauge, self._distance_now = distance, gauge, None
        self._asked = self._ready = False
        self._screen = screen
        self._level = level
        self._idle_handback_steps = idle_handback_steps
        self._idle_steps = 0
        self._framed_sim = None  # the simulation whose main camera has been moved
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
        self._watch_speed = 1.0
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

    def notice(self, text: str):
        """Shows text as the status line, before the training loop does
        something long during which the window is not redrawn."""
        if not self.stopped:
            self._draw_and_poll(notice=text)
            self._last_step = None  # no catching up on the time away

    def act(self, observation: np.ndarray, asked: Optional[bool] = None,
            ready: Optional[bool] = None) -> Optional[np.ndarray]:
        """The person's action if they control this step, else None. asked:
        the robot is asking for help at this state, which a small box on the
        picture then says; the person answers by taking over, by leaving it, or by
        failing the episode. ready: the robot signals that it can carry on
        from this state, which a green box says while the person controls;
        whether to let go is theirs to decide."""
        if self.stopped:
            return None
        self._asked, self._ready = bool(asked), bool(ready)
        if self._distance is not None:
            self._distance_now = self._distance(observation)
        held, pressed = self._draw_and_poll()
        while self._paused and not self.stopped:
            self._sleep(0.02)
            held, pressed = self._draw_and_poll()
        if GIVE_UP_KEYS.intersection(pressed):
            # This step is the episode's last. Whoever controls it still does:
            # a takeover given up on ends with the failed episode, not handed back.
            self._env.abandon_episode()
            self._given_up += 1
        if HAND_BACK_KEYS.intersection(pressed):
            self._controlling = False
        elif not self._controlling and (held & MOVE_KEYS or "space" in pressed):
            self._controlling = True
            self._takeovers += 1
            self._gripper_closed = self._env.gripper_closing
        for key in pressed:
            if key in WATCH_SPEEDS:
                self._watch_speed = WATCH_SPEEDS[key]
            elif key == "space" and self._controlling:
                self._gripper_closed = not self._gripper_closed
        if "space" in pressed:
            self._idle_steps = -GRIPPER_WAIT_STEPS
        elif held & MOVE_KEYS:
            self._idle_steps = 0
        else:
            self._idle_steps += 1
        if self._controlling and 0 < self._idle_handback_steps < self._idle_steps:
            self._controlling = False
        self._pace(CONTROL_HZ if self._controlling else CONTROL_HZ * self._watch_speed)
        if not self._controlling:
            return None
        right, away = screen_axes(self._camera_rotation(MAIN_CAMERA))
        action = key_action(held, right, away, self._gripper_closed, self._action_dim)
        if self._level:
            action[3:6] = np.clip(level_rotation(self._env.gripper_direction), -1.0, 1.0)
        return action

    def _draw_and_poll(self, notice: Optional[str] = None) -> Tuple[Set[str], List[str]]:
        size = self._frame_size
        self._frame_main_view()
        main = self._env.render_camera(MAIN_CAMERA, size)
        wrist = np.rot90(self._env.render_camera(WRIST_CAMERA, size), -self._wrist_turns)
        if not self._controlling:
            who = "robot (move keys or Space take over)"
        elif self._idle_handback_steps:
            left = (self._idle_handback_steps - self._idle_steps) / CONTROL_HZ
            who = f"YOU (hands back in {max(left, 0):.1f} s without keys, or E)"
        else:
            who = "YOU (E hands back)"
        if self._distance_now is not None:
            near, far = self._gauge
            main = draw_gauge(main, self._distance_now, near, far)
            advice = (" - STEP IN" if not self._controlling and self._distance_now > far
                      else " - back: let go" if self._controlling and self._distance_now <= near else "")
            who += f"   {self._distance_now:.1f} from good states{advice}"
        status = (f"{who}   episode {self._episodes}   takeovers {self._takeovers}   given up {self._given_up}   "
                  f"robot speed x{self._watch_speed:g}{'   PAUSED (P)' if self._paused else ''}")
        badge = (HELP_BADGE if self._asked and not self._controlling
                 else READY_BADGE if self._ready and self._controlling else None)
        self._screen.show([main, wrist], notice or status, alert=self._controlling, badge=badge)
        held, pressed = self._screen.poll()
        if "p" in pressed:
            self._paused = not self._paused
        return held, pressed

    def _frame_main_view(self):
        """Moves and widens the main camera of the current simulation (each
        reset builds a new one). Its direction is kept, so the movement keys'
        screen directions are unchanged."""
        sim = self._env.sim
        if sim is self._framed_sim:
            return
        camera = sim.model.camera_name2id(MAIN_CAMERA)
        rotation = self._camera_rotation(MAIN_CAMERA)
        sim.model.cam_pos[camera] += MAIN_RAISE * rotation[:, 1] + MAIN_PULL_BACK * rotation[:, 2]
        sim.model.cam_fovy[camera] = MAIN_FOVY
        sim.forward()
        self._framed_sim = sim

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
        self._title = title
        self._root = None  # opened at the first frame: a window made earlier hangs through the run's setup
        self._held: Set[str] = set()
        self._pressed: List[str] = []
        self._photo = None
        self.closed = False

    def _open(self):
        import tkinter

        self._tk = tkinter
        self._root = tkinter.Tk()
        self._root.title(self._title)
        self._image_label = tkinter.Label(self._root)
        self._image_label.pack()
        self._status = tkinter.StringVar()
        self._status_label = tkinter.Label(self._root, textvariable=self._status, font=("Consolas", 12, "bold"), anchor="w")
        self._status_label.pack(fill="x")
        self._plain_background = self._status_label.cget("background")
        self._badge_label = tkinter.Label(self._root, font=("Consolas", 14, "bold"), background="#d32f2f",
                                          foreground="white", padx=8, pady=3)
        tkinter.Label(self._root, font=("Consolas", 9), anchor="w", justify="left", text=(
            "W/S away/toward  A/D left/right  R/F up/down  Space gripper  Shift fast\n"
            "Let go to hand back (or E)  T give up on the episode  P pause  1-4 robot speed (x0.5 x1 x2 x4)\n"
            "Left: main view. Right: looking down the gripper. Close the window to stop and save."
            "  (click this window first)")).pack(fill="x")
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
        if not self.closed and self._root is not None:
            self._root.update()
        pressed, self._pressed = self._pressed, []
        return set(self._held), pressed

    def show(self, frames: List[np.ndarray], status: str, alert: bool, badge: Optional[str] = None) -> None:
        if self.closed:
            return
        if self._root is None:
            self._open()
        image = np.ascontiguousarray(np.concatenate(frames, axis=1))
        height, width = image.shape[:2]
        header = f"P6 {width} {height} 255 ".encode()
        self._photo = self._tk.PhotoImage(data=header + image.tobytes(), format="PPM")
        self._image_label.configure(image=self._photo)
        self._status.set(status)
        self._status_label.configure(background="#d32f2f" if alert else self._plain_background,
                                     foreground="white" if alert else "black")
        if badge:
            # Over the top right corner of the pictures, so the window keeps its size.
            self._badge_label.configure(text=badge, background=BADGE_COLORS[badge])
            self._badge_label.place(relx=1.0, x=-8, y=8, anchor="ne")
        else:
            self._badge_label.place_forget()
