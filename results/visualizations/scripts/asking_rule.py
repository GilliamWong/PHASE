"""The asking rule, replayed with numpy on a session's critic values, step by step as rlpd/train.py runs it.

The robot judges its own progress by its critic's value of the state (critic_values.py). rlpd/human.py StallTest:
best is the highest value since the test was reset (at an episode's start, and when control comes back from the
person). It is stuck when the value has set no new best for STALL steps ("stalled"), or has been more than DROP
below best for PATIENCE steps in a row ("regression"). rlpd/train.py: when it becomes stuck a request goes up and
stays up for at least HOLD steps, until the person takes over or the episode ends.
"""
from dataclasses import dataclass

import numpy as np

STALL, DROP, PATIENCE, HOLD = 30, 0.5, 3, 20  # the sessions' --ask_stall, --ask_drop, --ask_patience, --ask_hold


@dataclass
class RuleTrace:
    best: np.ndarray  # best value since the last reset, after this step
    since_best: np.ndarray  # steps since best was set
    stalled: np.ndarray  # since_best >= STALL
    regressed: np.ndarray  # more than DROP below best for PATIENCE steps in a row
    asked: np.ndarray  # a request is showing at this step (what the person saw when choosing to act)


def replay(value: np.ndarray, human: np.ndarray, new_ep: np.ndarray) -> RuleTrace:
    n = len(value)
    best, since_best = np.zeros(n), np.zeros(n, int)
    stalled, regressed, asked = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    b, since, below = -np.inf, 0, 0
    was_human, was_asking, hold_left = True, False, 0
    for t in range(n):
        if new_ep[t]:
            was_human, was_asking, hold_left = True, False, 0
        score = value[t]
        if was_human:  # StallTest.reset(score)
            b, since, below = score, 0, 0
        if score > b:  # StallTest.step(score)
            b, since = score, 0
        else:
            since += 1
        below = below + 1 if score < b - DROP else 0
        stalled[t], regressed[t] = since >= STALL, below >= PATIENCE
        stuck = stalled[t] or regressed[t]
        if stuck and not was_asking:
            hold_left = HOLD
        asked[t] = stuck or hold_left > 0
        hold_left = max(hold_left - 1, 0)
        was_asking = asked[t]
        was_human = human[t]
        if human[t]:
            hold_left = 0  # answered
        best[t], since_best[t] = b, since
    return RuleTrace(best, since_best, stalled, regressed, asked)
