"""The live sessions of 2026-12-08, read with numpy only, and the definitions the figures share: the six Can sessions
(three people, each with one no-asking and one asking session) and Ben's four Lift sessions (no asking, asking, RLIF,
Reward-DAgger-style). Run every script from the repository root.

Saved step layout (one row per step): obs | action (4) | reward | mask | human in control | next obs | bc.
Can observation (23): 0:3 can relative to the hand (reads 0 right after a reset), 7:10 can world position (9 is
height), 10:14 can quaternion (x, y, z, w), 14:17 gripper (hand) world position, 21:23 finger positions.
Lift observation (19; rlpd/env.py OBS_KEYS, rlpd/phase.py lift_features): 0:3 cube world position, 3:7 cube
quaternion, 7:10 cube relative to the hand, 10:13 hand position, 17:19 finger positions. (render_scenes.py checks the
object and hand entries against the simulator's body and gripper-site positions.) Positions are in metres; 20 steps
are 1 second.
"""
import glob
import json
import os
import subprocess
import zipfile
from dataclasses import dataclass
from typing import Optional

import numpy as np

OBS = 23  # Can's observation size (the Can-only scripts use it)
STEPS = 30000  # a Can session's length; the buffer holds one more row (step 30,000), which is left out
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
SUCCESS, ENDED_WITH_T, TIME_LIMIT, UNFINISHED = "success", "ended with T", "time limit", "unfinished at the end"

# Methods. Reward-DAgger-style: the robot asks when a demo-trained progress model's rank correlation drops; once the
# person takes over, the episode is theirs to the end (--takeover_to_end). RLIF: no requests; a takeover penalises
# the robot's step before it.
NO_ASKING, ASKING, RLIF, REWARD_DAGGER = "no asking", "asking", "RLIF", "Reward-DAgger-style"


@dataclass(frozen=True)
class Layout:
    """Where a task's quantities are in its flattened observation."""
    obs: int
    steps: int  # session length
    object: slice  # the object's world position (the can, or Lift's cube)
    object_quat: slice
    relative: slice  # the object relative to the hand
    hand: slice
    fingers: slice


LAYOUTS = {
    "can": Layout(23, 30000, slice(7, 10), slice(10, 14), slice(0, 3), slice(14, 17), slice(21, 23)),
    "lift": Layout(19, 10000, slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13), slice(17, 19)),
}


@dataclass(frozen=True)
class SessionSpec:
    person: str
    method: str
    folder: str  # holds config.json, buffer/, asks.npy (asking and Reward-DAgger-style only)
    checkpoints: str  # all checkpoints, one per 2,000 steps
    order: int  # 1 for the person's first session of the task, 2 for the second, ...
    task: str = "can"

    @property
    def asking(self) -> bool:
        return self.method == ASKING

    @property
    def mode(self) -> str:
        return self.method

    @property
    def ran_first(self) -> bool:
        return self.order == 1

    @property
    def has_requests(self) -> bool:
        return self.method in (ASKING, REWARD_DAGGER)

    @property
    def name(self) -> str:
        return os.path.basename(self.folder)


def _spec(person: str, method: str, name: str, order: int, checkpoint_root: Optional[str] = None,
          task: str = "can") -> SessionSpec:
    folder = f"results/{person.lower()}_run_results/{'sessions' if task == 'can' else 'lift_sessions'}/{name}"
    return SessionSpec(person, method, folder, f"{checkpoint_root or os.path.dirname(folder)}/{name}/checkpoints", order, task)


# William's folder in git keeps only the last checkpoint; all of them are on D:.
SESSIONS = (
    _spec("William", NO_ASKING, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-163112", 1, "D:/599J_runs"),
    _spec("William", ASKING, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-170527", 2, "D:/599J_runs"),
    _spec("David", NO_ASKING, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-192827", 2),
    _spec("David", ASKING, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-185310", 1),
    _spec("Ben", NO_ASKING, "live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-204406", 2),
    _spec("Ben", ASKING, "live_norot_fixed_can_stuck_v2_can_mh_s42_20261208-201157", 1),
)
PEOPLE = ("William", "David", "Ben")
# Ben's Lift sessions, 10,000 steps each, in the order he ran them.
LIFT_SESSIONS = (
    _spec("Ben", ASKING, "live_norot_fixed_lift_stuck_v2_lift_ph_s42_20261208-212356", 1, task="lift"),
    _spec("Ben", NO_ASKING, "live_norot_fixed_lift_bcall_v2_lift_ph_s42_20261208-213439", 2, task="lift"),
    _spec("Ben", RLIF, "live_norot_fixed_lift_rlif_v2_lift_ph_s42_20261208-221724", 3, task="lift"),
    _spec("Ben", REWARD_DAGGER, "live_norot_fixed_lift_rewarddagger_v2_lift_ph_s42_20261208-222730", 4, task="lift"),
)


def finished_lift_sessions(person: str) -> tuple:
    """A person's Lift sessions under results/<person>_run_results/lift_sessions that have all 10,000 steps saved, in
    the order they were started (William's are still being recorded: unfinished ones are left out)."""
    specs = []
    for folder in sorted(glob.glob(f"results/{person.lower()}_run_results/lift_sessions/live_*"), key=lambda f: f[-15:]):
        saved = sum(1 for _ in glob.glob(folder + "/buffer/step_*.pt"))
        if saved < 6:  # one file for the first step, then one per 2,000 steps
            continue
        method = _method_of(json.load(open(folder + "/config.json")))
        specs.append(_spec(person, method, os.path.basename(folder), len(specs) + 1, task="lift"))
    return tuple(specs)


def live_session_running() -> bool:
    """Is a live keyboard session (rlpd.train with gate=live) running on this machine?"""
    command = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { $_.CommandLine -match "
               "'rlpd\\.train' -and $_.CommandLine -match 'gate=live' } | Measure-Object | ForEach-Object { $_.Count }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, check=True)
    return int(out.stdout.strip() or 0) > 0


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


def _method_of(config: dict) -> str:
    if config.get("progress_gate"):
        return REWARD_DAGGER
    if config.get("rlif_penalty"):
        return RLIF
    return ASKING if config.get("ask_stall") or config.get("ask_drop") else NO_ASKING


class Session:
    """One session's first steps (30,000 for Can, 10,000 for Lift), with its episodes, takeovers and requests.

    The Can-named attributes (can, can_start, hand_to_can, ...) hold the task's object: Lift's cube in a Lift session.
    """

    def __init__(self, spec: SessionSpec):
        self.spec = spec
        layout = self.layout = LAYOUTS[spec.task]
        config = json.load(open(spec.folder + "/config.json"))
        if config.get("rotation_actions", True) or config["dataset"].split("/")[0] != spec.task:
            raise ValueError(f"{spec.folder}: expected a {spec.task} session with 4-number actions")
        if _method_of(config) != spec.method:
            raise ValueError(f"{spec.folder}: its config is '{_method_of(config)}', not '{spec.method}'")
        self.config = config
        o, a, steps = layout.obs, 4, layout.steps
        rows = read_buffer(spec.folder)[:steps]
        if len(rows) < steps:
            raise ValueError(f"{spec.folder}: {len(rows)} saved steps, expected {steps}")
        n = len(rows)
        self.obs, self.act = rows[:, :o], rows[:, o:o + a]
        self.reward, self.human = rows[:, o + a], rows[:, o + a + 2] > 0
        terminal = rows[:, o + a + 1] == 0  # only a success terminates an episode (give_up_terminal is off)
        if config.get("give_up_terminal") or (config["success_reward"] > 0 and not np.array_equal(terminal, self.reward > 0)):
            raise ValueError(f"{spec.folder}: terminal steps are not exactly the successes")
        self.nxt = rows[:, o + a + 3:2 * o + a + 3]

        # Episodes: a new one starts where the previous row's next state is not this row's state.
        self.new_ep = np.ones(n, bool)
        self.new_ep[1:] = np.abs(self.nxt[:-1] - self.obs[1:]).max(1) > 1e-6
        self.ep = np.cumsum(self.new_ep) - 1
        self.first = np.flatnonzero(self.new_ep)
        self.length = np.bincount(self.ep)
        self.end = self.first + self.length - 1
        num_eps = len(self.first)
        success = np.zeros(num_eps, bool)
        success[self.ep[terminal]] = True
        self.outcome = np.where(success, SUCCESS, np.where(self.length >= HORIZON, TIME_LIMIT, ENDED_WITH_T)).astype(object)
        if not success[-1]:
            self.outcome[-1] = UNFINISHED  # the session stopped during it
        self.step_in_ep = np.arange(n) - self.first[self.ep]

        # Takeovers: maximal runs of human-controlled steps (as in pair_analysis_np.py).
        self.takeover_start = np.flatnonzero(self.human & ~np.r_[False, self.human[:-1]])
        self.takeover_end = np.flatnonzero(self.human & ~np.r_[self.human[1:], False])

        # Reward-DAgger-style: once the person has taken an episode over it is theirs to its end; steps in which the
        # arm then held still are stored as the robot's (live_efficiency.py counts them as the person's).
        after_takeover = np.zeros(n, bool)  # a step after the episode's first takeover began
        if config.get("takeover_to_end"):
            last_human = np.maximum.accumulate(np.where(self.human, np.arange(n), -1))
            after_takeover[1:] = last_human[:-1] >= self.first[self.ep[1:]]
        self.handed_over = after_takeover & ~self.human

        # Requests: the logged rule state and whether "Help me!" was showing at each step (as the person saw it when
        # choosing to act, so it can be on at a takeover's first step).
        self.asked = self.stuck = None
        if spec.has_requests:
            log = np.load(spec.folder + "/asks.npy")[:n]
            if not np.array_equal(log[:, 0], np.arange(n)) or not np.array_equal(log[:, 4] > 0, self.human):
                raise ValueError(f"{spec.folder}: asks.npy does not line up with the saved steps")
            # After a handover the log marks every step as asked (the person may act at any step): not a request.
            self.stuck, self.asked = log[:, 1] > 0, (log[:, 2] > 0) & ~after_takeover

        path = critic_value_path(spec)
        self.value = np.load(path)[:n] if os.path.exists(path) else None

        # Positions.
        self.can = self.obs[:, layout.object]
        self.hand = self.obs[:, layout.hand]
        self.can_start = self.obs[0, layout.object]  # the same every episode (--fixed_start)
        # The observation's own object-from-hand vector, as drop_true.py uses; Can's reads 0 at an episode's first
        # step, where the world positions' difference stands in. (The two differ by up to ~10 cm at some other
        # steps, so they are not interchangeable for the drop counts.)
        self.hand_to_can = np.where(self.new_ep, np.linalg.norm(self.can - self.hand, axis=1),
                                    np.linalg.norm(self.obs[:, layout.relative], axis=1))
        self.lifted = self.can[:, 2] > self.can_start[2] + LIFT_M
        # (Lift's cube can count as lifted only briefly or never: success ends the episode as it rises.)
        self.usual_held_distance = float(np.median(self.hand_to_can[self.lifted])) if self.lifted.any() else np.nan
        self.held = self.lifted & (self.hand_to_can < self.usual_held_distance + HELD_SLACK_M)
        self.finger_gap = self.obs[:, layout.fingers.start] - self.obs[:, layout.fingers.start + 1]
        q = self.obs[:, layout.object_quat]  # x, y, z, w: tilt is the angle between the can's axis and vertical
        self.can_tilt_deg = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1, 1)))
        self.can_lying = (self.can_tilt_deg > TIPPED_DEG) & ~self.lifted

    @property
    def person_owned(self) -> np.ndarray:
        """Steps that were the person's: in control, or (Reward-DAgger-style) after they took the episode over."""
        return self.human | self.handed_over

    @property
    def request_start(self) -> np.ndarray:
        """Steps at which a request appeared (sessions with requests)."""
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


def load_lift() -> list:
    return [Session(spec) for spec in LIFT_SESSIONS]


def put_down_point(sessions: list) -> tuple:
    """Where the can comes to rest in successful episodes, pooled over sessions: the median point, and all the
    resting points (the can's next state at each successful episode's last step)."""
    rest = np.concatenate([s.nxt[s.end[s.outcome == SUCCESS], 7:10] for s in sessions])
    return np.median(rest, axis=0), rest
