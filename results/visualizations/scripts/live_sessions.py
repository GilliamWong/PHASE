"""The six live Can sessions of 2026-12-08 (three people, each with one no-asking and one asking session), read
with numpy only, and the definitions the figures share. Run every script from the repository root.

Saved step layout (one row per step): obs (23) | action (4) | reward | mask | human in control | next obs (23) | bc.
Can observation: 7:10 can world position (9 is height), 10:14 can quaternion (x, y, z, w), 14:17 gripper (hand)
world position, 21:23 finger positions. Positions are in metres; 20 steps are 1 second.
"""
import glob
import json
import os
import zipfile
from dataclasses import dataclass
from typing import Optional

import numpy as np

OBS = 23
STEPS = 30000  # each session's length; the buffer holds one more row (step 30,000), which is left out
HORIZON = 400  # steps per episode at most
OUT = "results/visualizations"
DATA = OUT + "/data"
FIGURES = OUT + "/figures"

# drop_true.py's definitions (results/william_run_results/analysis/scripts): the can is lifted when it is more
# than 4 cm above its start height; it is held when lifted and the hand is within the session's usual lifted
# hand-to-can distance plus 2 cm.
LIFT_M = 0.04
HELD_SLACK_M = 0.02
TIPPED_DEG = 45.0  # the can lies over: its axis more than 45 degrees off vertical while it is not lifted

# Episode outcomes.
SUCCESS, ENDED_WITH_T, TIME_LIMIT, UNFINISHED = "success", "ended with T", "time limit", "unfinished at 30k"


@dataclass(frozen=True)
class SessionSpec:
    person: str
    asking: bool
    folder: str  # holds config.json, buffer/, asks.npy (asking only)
    checkpoints: str  # all 16 checkpoints, one per 2,000 steps
    ran_first: bool

    @property
    def mode(self) -> str:
        return "asking" if self.asking else "no asking"

    @property
    def name(self) -> str:
        return os.path.basename(self.folder)


def _spec(person: str, asking: bool, name: str, ran_first: bool, checkpoint_root: Optional[str] = None) -> SessionSpec:
    folder = f"results/{person.lower()}_run_results/sessions/{name}"
    return SessionSpec(person, asking, folder, f"{checkpoint_root or os.path.dirname(folder)}/{name}/checkpoints", ran_first)


# William's folder in git keeps only the last checkpoint; all of them are on D:.
SESSIONS = (
    _spec("William", False, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-163112", True, "D:/599J_runs"),
    _spec("William", True, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-170527", False, "D:/599J_runs"),
    _spec("David", False, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-192827", False),
    _spec("David", True, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-185310", True),
    _spec("Ben", False, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-204406", False),
    _spec("Ben", True, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-201157", True),
)
PEOPLE = ("William", "David", "Ben")


def critic_value_path(spec: SessionSpec) -> str:
    """Where critic_values.py saves the robot's own critic value of each step."""
    return f"{DATA}/critic_values/{spec.name}.npy"


def read_buffer(folder: str) -> np.ndarray:
    """All saved rows of a session, in step order, read from the torch zip files without torch."""
    parts, width = [], None
    for path in sorted(glob.glob(folder + "/buffer/step_*.pt")):
        with zipfile.ZipFile(path) as z:
            member = next(i.filename for i in z.infolist() if i.filename.endswith("data/0"))
            flat = np.frombuffer(z.read(member), dtype="<f4")
        width = width or len(flat)  # the first file holds a single row
        parts.append(flat.reshape(-1, width))
    if not parts:
        raise FileNotFoundError(f"no buffer files in {folder}/buffer")
    return np.concatenate(parts)


class Session:
    """One session's first STEPS steps, with its episodes, takeovers and (asking) requests."""

    def __init__(self, spec: SessionSpec):
        self.spec = spec
        config = json.load(open(spec.folder + "/config.json"))
        if config.get("rotation_actions", True) or config["dataset"] != "can/mh":
            raise ValueError(f"{spec.folder}: expected a Can session with 4-number actions")
        if bool(config.get("ask_stall") or config.get("ask_drop")) != spec.asking:
            raise ValueError(f"{spec.folder}: its config does not match mode '{spec.mode}'")
        self.config = config
        a = 4
        rows = read_buffer(spec.folder)[:STEPS]
        if len(rows) < STEPS:
            raise ValueError(f"{spec.folder}: {len(rows)} saved steps, expected {STEPS}")
        n = len(rows)
        self.obs, self.act = rows[:, :OBS], rows[:, OBS:OBS + a]
        self.reward, self.human = rows[:, OBS + a], rows[:, OBS + a + 2] > 0
        self.nxt = rows[:, OBS + a + 3:2 * OBS + a + 3]

        # Episodes: a new one starts where the previous row's next state is not this row's state.
        self.new_ep = np.ones(n, bool)
        self.new_ep[1:] = np.abs(self.nxt[:-1] - self.obs[1:]).max(1) > 1e-6
        self.ep = np.cumsum(self.new_ep) - 1
        self.first = np.flatnonzero(self.new_ep)
        self.length = np.bincount(self.ep)
        self.end = self.first + self.length - 1
        num_eps = len(self.first)
        success = np.zeros(num_eps, bool)
        success[self.ep[self.reward > 0]] = True
        self.outcome = np.where(success, SUCCESS, np.where(self.length >= HORIZON, TIME_LIMIT, ENDED_WITH_T)).astype(object)
        if not success[-1]:
            self.outcome[-1] = UNFINISHED  # the session stopped during it
        self.step_in_ep = np.arange(n) - self.first[self.ep]

        # Takeovers: maximal runs of human-controlled steps (as in pair_analysis_np.py).
        self.takeover_start = np.flatnonzero(self.human & ~np.r_[False, self.human[:-1]])
        self.takeover_end = np.flatnonzero(self.human & ~np.r_[self.human[1:], False])

        # Requests (asking): the logged rule state and whether "Help me!" was showing at each step.
        self.asked = self.stuck = None
        if spec.asking:
            log = np.load(spec.folder + "/asks.npy")[:n]
            if not np.array_equal(log[:, 0], np.arange(n)) or not np.array_equal(log[:, 4] > 0, self.human):
                raise ValueError(f"{spec.folder}: asks.npy does not line up with the saved steps")
            self.stuck, self.asked = log[:, 1] > 0, log[:, 2] > 0

        path = critic_value_path(spec)
        self.value = np.load(path)[:n] if os.path.exists(path) else None

        # Positions.
        self.can = self.obs[:, 7:10]
        self.hand = self.obs[:, 14:17]
        self.can_start = self.obs[0, 7:10]  # the same every episode (--fixed_start)
        # The observation's own can-from-hand vector (0:3), as drop_true.py uses; it reads 0 at an episode's first
        # step, where the world positions' difference stands in. (The two differ by up to ~10 cm at some other
        # steps, so they are not interchangeable for the drop counts.)
        self.hand_to_can = np.where(self.new_ep, np.linalg.norm(self.can - self.hand, axis=1),
                                    np.linalg.norm(self.obs[:, 0:3], axis=1))
        self.lifted = self.can[:, 2] > self.can_start[2] + LIFT_M
        self.usual_held_distance = float(np.median(self.hand_to_can[self.lifted]))
        self.held = self.lifted & (self.hand_to_can < self.usual_held_distance + HELD_SLACK_M)
        self.finger_gap = self.obs[:, 21] - self.obs[:, 22]
        q = self.obs[:, 10:14]  # x, y, z, w: tilt is the angle between the can's axis and vertical
        self.can_tilt_deg = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1, 1)))
        self.can_lying = (self.can_tilt_deg > TIPPED_DEG) & ~self.lifted

    @property
    def request_start(self) -> np.ndarray:
        """Steps at which a request appeared (asking sessions)."""
        return np.flatnonzero(self.asked & ~np.r_[False, self.asked[:-1]])

    def real_drops(self) -> np.ndarray:
        """Steps at which the robot really dropped the can (drop_true.py's definition): it held the lifted can,
        and within 8 steps the can is more than 6 cm farther from the hand than usual; the put-down that ends a
        successful episode does not count. The step returned is the last held step."""
        to_end = self.end[self.ep] - np.arange(len(self.ep))
        success = self.outcome[self.ep] == SUCCESS
        drops, i, n = [], 0, len(self.ep)
        while i < n - 1:
            if self.held[i] and not self.human[i] and not (success[i] and to_end[i] < 15):
                j = min(i + 8, self.end[self.ep[i]])
                if self.hand_to_can[j] > self.usual_held_distance + 0.06 and not self.held[i + 1:j + 1].all():
                    k = i
                    while k < j and self.held[k + 1]:
                        k += 1
                    drops.append(k)
                    i = j + 1
                    continue
            i += 1
        return np.array(sorted(set(drops)), dtype=int)


def load_all(need_values: bool = False) -> list:
    sessions = [Session(spec) for spec in SESSIONS]
    missing = [s.spec.name for s in sessions if s.value is None]
    if need_values and missing:
        raise FileNotFoundError(f"no critic values for {missing}: run results/visualizations/scripts/critic_values.py first")
    return sessions


def put_down_point(sessions: list) -> tuple:
    """Where the can comes to rest in successful episodes, pooled over sessions: the median point, and all the
    resting points (the can's next state at each successful episode's last step)."""
    rest = np.concatenate([s.nxt[s.end[s.outcome == SUCCESS], 7:10] for s in sessions])
    return np.median(rest, axis=0), rest
