"""The comparison table for live sessions, from their training logs only (safe to run while a session is open).

  python live_efficiency.py [RUNS_DIR] [NAME_PATTERN]

One row per session that ran at least MIN_STEPS. Measures, fixed on 2026-12-08 before the new sessions:
  primary    human steps in the first 30,000 steps, and episode success over steps 20,000-30,000
             (a method is ahead only if it needs fewer human steps without lower success);
  secondary  the same two numbers per 10,000 steps; success of episodes the person never touched in the last 10,000;
             human steps until the last 20 episodes first reach 80% success (descriptive: early on it is
             inflated by episodes the person mostly controlled).
  Reward-DAgger-style sessions count the steps the arm held still after a takeover as human steps (the person
  still had the episode). "episodes helped": the share of episodes with any human step (Reward-DAgger's measure).
  added 2026-12-08 13:30 at the user's request, before any new session had finished:
             number of takeovers in the first 30,000 steps; the step (and human steps so far) of the first
             success without any takeover; mean length in seconds (20 steps = 1 s) of successful episodes
             without a takeover in steps 20,000-30,000; the critic's value of the robot's own actions per
             10,000 steps (a success is worth 10). Episodes without a takeover are the ones the person chose
             not to touch, so their success rate flatters the robot; the unbiased figure is a rollout of the
             final policy with no person (final_eval.py, run between sessions).
"""
import glob
import json
import os
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

runs_dir = sys.argv[1] if len(sys.argv) > 1 else "D:/599J_runs"
pattern = sys.argv[2] if len(sys.argv) > 2 else "live_norot_fixed_can_*"
MIN_STEPS, TOTAL, WINDOW = 28000, 30000, 20

rows, more = [], []
for run in sorted(glob.glob(os.path.join(runs_dir, pattern)), key=lambda r: r[-15:]):
    config = json.load(open(run + "/config.json"))
    acc = EventAccumulator(run, size_guidance={"scalars": 0}); acc.Reload()
    if "training/success" not in acc.Tags()["scalars"]:
        continue
    g = lambda t: np.array([x.value for x in acc.Scalars("training/" + t)])
    e = acc.Scalars("training/success")
    s, wall = np.array([x.step for x in e]), np.array([x.wall_time for x in e])
    if s.max() < MIN_STEPS:
        continue
    ok, f, L = g("success"), g("intervention_fraction"), g("length")
    human = f * L
    tags = acc.Tags()["scalars"]
    if "training/handover_held_steps" in tags:
        # Reward-DAgger-style (--takeover_to_end): once a person takes an episode over, steps the arm held still
        # while they let go are stored as the robot's but are the person's time: counted as human steps here.
        held = g("handover_held_steps")
        if len(held) == len(human):
            human = human + held
    k = s <= TOTAL
    thirds = [(s > a) & (s <= a + 10000) for a in (0, 10000, 20000)]
    trail = np.array([ok[max(0, i - WINDOW + 1):i + 1].mean() if i >= WINDOW - 1 else np.nan for i in range(len(ok))])
    hit = np.flatnonzero((trail >= 0.8) & k)
    alone = thirds[2] & (f == 0)
    extras = [name for name, on in (("penalty", config.get("give_up_penalty", 0)), ("terminal", config.get("give_up_terminal")), ("box", config.get("release_gain", 0)),
                                    ("log-lik", config.get("bc_loss") == "log_prob"), ("outcome rule", config.get("bc_weighting") == "takeover_outcome"),
                                    ("own successes", config.get("recall_weight", 0)), ("repeat boost", config.get("ask_repeat_boost", 0)),
                                    ("constant cloning", config.get("bc_per_cloned_row")), ("4-number action", config.get("rotation_actions") is False),
                                    ("intended gripper", config.get("gripper_intended"))) if on]
    if config.get("rlif_penalty"):
        arm = "RLIF"
    elif config.get("progress_gate"):
        arm = "Reward-DAgger-style"
    elif config.get("ask_schedule"):
        arm = "random asking (requests replayed from another session)"
    else:
        arm = ("asking" if config.get("ask_stall") or config.get("ask_drop") else "no asking") + (" + " + ", ".join(extras) if extras else "")
    pace = np.diff(s) / np.maximum(np.diff(wall), 1e-6)
    takeovers = "-"
    if "phase/interventions" in tags:  # a running count of takeovers
        iv = acc.Scalars("phase/interventions")
        counted = [x.value for x in iv if x.step <= TOTAL]
        takeovers = str(int(counted[-1])) if counted else "0"
    unaided_ok = np.flatnonzero((f == 0) & (ok > 0) & k)
    first_unaided = f"step {int(s[unaided_ok[0]])} ({human[:unaided_ok[0] + 1].sum() / 1000:.1f}k human)" if len(unaided_ok) else "none"
    late_ok = alone & (ok > 0)
    seconds = f"{L[late_ok].mean() / 20:.1f}s" if late_ok.any() else "-"
    q = "-"
    if "training/actor_q" in tags:
        aq = acc.Scalars("training/actor_q"); qs, qv = np.array([x.step for x in aq]), np.array([x.value for x in aq])
        q = " ".join(f"{qv[(qs > a) & (qs <= a + 10000)].mean():.1f}" if ((qs > a) & (qs <= a + 10000)).any() else "-" for a in (0, 10000, 20000))
    helped = f"{np.mean(human[k] > 0):.0%}"  # share of episodes with any human step: Reward-DAgger's effort measure
    more.append((run[-15:], arm, takeovers, first_unaided, seconds, q, helped))
    rows.append((run[-15:], arm, int(human[k].sum()), ok[thirds[2]].mean(), [int(human[t].sum()) for t in thirds], [ok[t].mean() for t in thirds],
                 f"{int(ok[alone].sum())}/{int(alone.sum())}", f"{human[:hit[0] + 1].sum() / 1000:.1f}k at {s[hit[0]] / 1000:.0f}k" if len(hit) else "-",
                 int(((ok == 0) & (L < config.get("horizon", 400)) & k).sum()), np.median(pace[k[1:]])))
print(f"{'started':15s} {'method':80s} {'human steps':>11s} {'success 20-30k':>14s} | human steps per 10k | success per 10k | untouched ok, 20-30k | to 80% | ended by you | steps/s")
for r in rows:
    print(f"{r[0]:15s} {r[1]:80s} {r[2]:>11d} {r[3]:>14.0%} | {r[4][0]:>5d} {r[4][1]:>5d} {r[4][2]:>5d}   | {r[5][0]:.0%} {r[5][1]:.0%} {r[5][2]:.0%}     | {r[6]:>9s}            | {r[7]:>11s} | {r[8]:>3d} | {r[9]:.0f}")
print()
print(f"{'started':15s} {'method':80s} {'takeovers':>9s} | episodes helped | first success with no takeover | untouched successes 20-30k: mean time | value of the robot's own actions per 10k")
for m in more:
    print(f"{m[0]:15s} {m[1]:80s} {m[2]:>9s} | {m[6]:>15s} | {m[3]:30s} | {m[4]:>8s}                              | {m[5]}")
