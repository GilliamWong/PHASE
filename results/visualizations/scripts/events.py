"""Takeovers and requests of a session, each with its place, task phase and kind. One source for every figure;
tables.py saves them as CSV files.

All "before the takeover" windows stay inside the takeover's episode. Step t is the takeover's first step; obs[t]
is the state the person saw when they took over.
"""
import numpy as np

from asking_rule import replay
from live_sessions import ENDED_WITH_T, SUCCESS, TIME_LIMIT, Session

# Task phases, from the state at one step (exclusive, checked in this order):
#   placing   the can is within PLACE_M (sideways) of the put-down point: over the bin or in it
#   carrying  the can is held (lifted more than 4 cm and the hand within the usual holding distance + 2 cm)
#   grasping  the can is not held and the hand is within GRASP_M of the can's centre
#   reaching  the can is not held and the hand is farther away
PHASES = ("reaching", "grasping", "carrying", "placing")
PLACE_M, GRASP_M = 0.10, 0.05

# Takeover kinds (a takeover can have several; "none detected" when it has none):
KINDS = ("stalled", "regression", "can dropped", "can knocked or tipped", "hand moving away", "carry not progressing",
         "early in the episode", "resumed after handing back", "none detected")
EARLY_STEPS = 40  # early in the episode: the takeover started in the episode's first 40 steps (2 s)
RESUME_STEPS = 20  # resumed: it started within 20 steps (1 s) after the person's previous takeover in the episode ended
RULE_WINDOW = 20  # stalled / regression: the replayed asking rule fired in the last 20 steps (1 s) before t
DROP_WINDOW = 40  # can dropped: a real drop by the robot (drop_true.py) in the 40 steps (2 s) before t
KNOCK_WINDOW, KNOCK_M = 40, 0.03  # can knocked or tipped (see below)
AWAY_WINDOW, AWAY_M = 10, 0.02  # hand moving away: hand-to-can distance grew 2 cm or more over the last 10 steps
CARRY_WINDOW, CARRY_M = 20, 0.02  # carry not progressing: held the can for 20 steps, came less than 2 cm closer

# A request's answer: what came within ANSWER_WINDOW steps (2 s) of its first step.
ANSWER_WINDOW = 40
ANSWERS = ("takeover", "ended with T", "left alone")


def task_phase(s: Session, goal: np.ndarray) -> np.ndarray:
    to_goal = np.linalg.norm(s.can[:, :2] - goal[:2], axis=1)
    phase = np.where(s.hand_to_can <= GRASP_M, 1, 0)
    phase = np.where(s.held, 2, phase)
    return np.where(to_goal <= PLACE_M, 3, phase)


def _window(s: Session, t: int, steps: int) -> slice:
    """The `steps` steps before t, inside t's episode."""
    return slice(max(s.first[s.ep[t]], t - steps), t)


def takeovers(s: Session, goal: np.ndarray) -> dict:
    """One entry per takeover, as arrays."""
    rule = replay(s.value, s.human, s.new_ep)
    drops = np.zeros(len(s.ep), bool)
    drops[s.real_drops()] = True
    phase = task_phase(s, goal)
    to_goal = np.linalg.norm(s.can[:, :2] - goal[:2], axis=1)
    starts = s.takeover_start
    kinds = {k: np.zeros(len(starts), bool) for k in KINDS}
    for i, t in enumerate(starts):
        kinds["early in the episode"][i] = s.step_in_ep[t] < EARLY_STEPS
        if s.new_ep[t]:
            continue  # the person moved before the robot had acted: nothing else to judge
        kinds["resumed after handing back"][i] = s.human[_window(s, t, RESUME_STEPS)].any()
        w = _window(s, t, RULE_WINDOW)
        kinds["stalled"][i] = rule.stalled[w].any()
        kinds["regression"][i] = rule.regressed[w].any()
        kinds["can dropped"][i] = drops[_window(s, t, DROP_WINDOW)].any()
        # Knocked or tipped: the can lies over (live_sessions.Session.can_lying), or it slid 3 cm or more sideways in
        # the last 40 steps while nobody held it (a drop does not count here).
        w = _window(s, t, KNOCK_WINDOW)
        slid = (not s.held[w.start:t + 1].any()) and np.linalg.norm(s.can[t, :2] - s.can[w.start, :2]) >= KNOCK_M
        kinds["can knocked or tipped"][i] = s.can_lying[t] or (slid and not kinds["can dropped"][i])
        w = _window(s, t, AWAY_WINDOW)
        kinds["hand moving away"][i] = (not s.held[t]) and s.hand_to_can[t] - s.hand_to_can[w.start] >= AWAY_M
        w = _window(s, t, CARRY_WINDOW)
        kinds["carry not progressing"][i] = (t - w.start == CARRY_WINDOW and s.held[w.start:t + 1].all() and phase[t] == 2
                                             and to_goal[w.start] - to_goal[t] < CARRY_M)
    found = np.zeros(len(starts), bool)
    for k in KINDS[:-1]:
        found |= kinds[k]
    kinds["none detected"] = ~found

    out = dict(
        step=starts, end=s.takeover_end, length=s.takeover_end - starts + 1, episode=s.ep[starts],
        step_in_episode=s.step_in_ep[starts], outcome=s.outcome[s.ep[starts]], phase=np.array(PHASES)[phase[starts]],
        hand=s.hand[starts], can=s.can[starts], value=s.value[starts], **{f"kind: {k}": v for k, v in kinds.items()},
    )
    if s.spec.asking:
        # What the person saw: a request showing when they took over, and when the latest request had started.
        out["request showing"] = s.asked[starts]
        request_starts = s.request_start
        lead = np.full(len(starts), -1)
        for i, t in enumerate(starts):
            earlier = request_starts[(request_starts <= t) & (request_starts >= s.first[s.ep[t]])]
            if len(earlier):
                lead[i] = t - earlier[-1]
        out["steps since request start"] = lead  # -1: no request earlier in the episode
    return out


def requests(s: Session, goal: np.ndarray) -> dict:
    """One entry per request (asking sessions), with how it was answered and how its episode went on."""
    phase = task_phase(s, goal)
    starts = s.request_start
    ends = np.flatnonzero(s.asked & ~np.r_[s.asked[1:], False])
    answer, then = [], []
    takeover_lead = np.full(len(starts), -1)
    for i, r in enumerate(starts):
        e = s.ep[r]
        stop = min(r + ANSWER_WINDOW, s.end[e])
        later = s.takeover_start[(s.takeover_start >= r) & (s.takeover_start <= s.end[e])]
        if len(later):
            takeover_lead[i] = later[0] - r
        if len(later) and later[0] <= stop:
            answer.append("takeover")
        elif s.outcome[e] == ENDED_WITH_T and s.end[e] <= stop:
            answer.append("ended with T")
        else:
            answer.append("left alone")
        # What followed, for calibration: answered within 40 steps (above), else how the episode ended.
        if answer[-1] != "left alone":
            then.append(answer[-1])
        elif s.outcome[e] in (ENDED_WITH_T, TIME_LIMIT):
            then.append("episode failed later")
        elif s.outcome[e] == SUCCESS and not len(later):
            then.append("success, nobody touched")
        elif s.outcome[e] == SUCCESS:
            then.append("success after a later takeover")
        else:
            then.append("session ended")
    return dict(
        step=starts, end=ends, length=ends - starts + 1, episode=s.ep[starts], step_in_episode=s.step_in_ep[starts],
        outcome=s.outcome[s.ep[starts]], phase=np.array(PHASES)[phase[starts]], hand=s.hand[starts], can=s.can[starts],
        answer=np.array(answer), then=np.array(then), steps_to_next_takeover=takeover_lead,
    )
