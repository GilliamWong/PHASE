"""Checks a saved live session against what the method is meant to do.  python live_audit.py RUN

Reads only the saved steps (buffer), the settings, the request log and the training log; no simulator.
"""
import glob
import json
import sys

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = sys.argv[1]
config = json.load(open(run + "/config.json"))
ck = torch.load(sorted(glob.glob(run + "/checkpoints/step_*.pt"))[0], map_location="cpu")
o, a = ck["obs_dim"], ck["action_dim"]
rows = torch.cat([torch.load(f, map_location="cpu") for f in sorted(glob.glob(run + "/buffer/step_*.pt"))]).numpy()
n = len(rows)
obs, act, reward, mask = rows[:, :o], rows[:, o:o + a], rows[:, o + a], rows[:, o + a + 1]
human, nxt, bc = rows[:, o + a + 2] > 0, rows[:, o + a + 3:2 * o + a + 3], rows[:, 2 * o + a + 3] > 0
new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); length = np.bincount(ep)
last = np.ones(n, bool); last[:-1] = new_ep[1:]
success = np.zeros(ep.max() + 1, bool); success[ep[reward > 0]] = True


def check(name, ok, detail):
    print(f"  [{'ok' if ok else 'CHECK'}] {name}: {detail}")


print(f"{run.rstrip('/').split('/')[-1]}: {n} steps, {ep.max() + 1} episodes, {int(human.sum())} human steps")
print("  settings:", {k: config.get(k) for k in ("dataset", "rotation", "fixed_start", "bc_weight", "bc_loss", "label_rule", "shaping_scale", "utd_ratio", "offline_ratio",
                                              "ask_stall", "ask_drop", "ask_hold", "give_up_penalty", "give_up_terminal", "max_steps", "seed")})
# 1. Every episode starts from the same state (--fixed_start).
spread = np.abs(obs[first] - obs[first[0]]).max()
check("fixed start", spread < 1e-3, f"largest difference between any two episodes' first states {spread:.2e}")
# 2. The gripper never turns (--no-rotation): its orientation (entries 17-20, a quaternion) stays where the episode began.
quat = obs[:, 17:21]
turn = np.degrees(2 * np.arccos(np.abs((quat * quat[first[ep]]).sum(1)).clip(0, 1)))
check("no rotation", np.percentile(turn, 99) < 10, f"gripper turn away from its starting orientation: median {np.median(turn):.1f} deg, 99th percentile {np.percentile(turn, 99):.1f}, max {turn.max():.1f} "
      f"(robot steps max {turn[~human].max():.1f}, human steps max {turn[human].max() if human.any() else 0:.1f})")
# 3. Human actions are keyboard actions: no rotation, gripper at +-1, arm entries from a small set.
h = act[human]
if a == 7:  # a four-number action (--no-rotation_actions) has no rotation entries
    check("human actions carry no rotation", np.abs(h[:, 3:6]).max() < 1e-6, f"largest rotation entry on a human step {np.abs(h[:, 3:6]).max():.2e}")
else:
    print(f"       action is {a} numbers (position, gripper): no rotation entries; robot gripper values {sorted(set(np.round(act[~human, -1], 3).tolist()))[:4]}")
check("human gripper command is +-1", bool(np.isin(np.round(h[:, -1], 6), (-1.0, 1.0)).all()), f"values {sorted(set(np.round(h[:, -1], 3).tolist()))}")
check("human arm commands are key presses", len(np.unique(np.round(h[:, :3], 3))) <= 12, f"distinct values {sorted(set(np.round(h[:, :3], 3).flatten().tolist()))[:12]}")
# 4. Cloning: every human step is marked for cloning and no robot step is.
check("clone everything", bool(bc[human].all()) and not bc[~human].any(), f"human steps marked {bc[human].mean():.1%}, robot steps marked {bc[~human].mean():.1%}")
# 5. Rewards and endings.
check("reward only at success", set(np.unique(reward).tolist()) <= {0.0, config["success_reward"]}, f"reward values {sorted(set(reward.tolist()))}")
term = mask == 0
check("only successes are terminations", bool((reward[term] > 0).all()) and bool((mask[reward > 0] == 0).all()) or bool(config.get("give_up_terminal")),
      f"terminal steps {int(term.sum())}, successes {int((reward > 0).sum())}, terminal steps without reward {int((term & (reward == 0)).sum())}")
gave = last & ~success[ep] & (length[ep] < config["horizon"]) & (np.arange(n) < n - 1)
limit = last & ~success[ep] & (length[ep] >= config["horizon"])
print(f"       episodes: {int(success.sum())} succeeded, {int(gave.sum())} ended by the person, {int(limit.sum())} ran to the {config['horizon']}-step limit, 1 unfinished at the end")
# 6. The training log's human steps agree with the saved steps.
acc = EventAccumulator(run, size_guidance={"scalars": 0}); acc.Reload(); tags = acc.Tags()["scalars"]
g = lambda t: np.array([x.value for x in acc.Scalars("training/" + t)])
logged = float((g("intervention_fraction") * g("length")).sum())
done = int(human[: first[-1]].sum()) if not last[-1] or True else int(human.sum())
check("logged human steps match the saved steps", abs(logged - human[ep < len(g("length"))].sum()) <= 2, f"training log {logged:.0f}, saved steps in finished episodes {int(human[ep < len(g('length'))].sum())}")
check("logged episode outcomes match", int(g("success").sum()) == int(success[: len(g("success"))].sum()), f"training log {int(g('success').sum())} successes, saved steps {int(success[: len(g('success'))].sum())}")
# 7. Asking (if on): the request log.
files = glob.glob(run + "/asks.npy")
if config.get("ask_stall") or config.get("ask_drop"):
    if not files:
        print("       asking is on but this code version saved no request log")
    else:
        log = np.load(files[0]); m = min(len(log), n)
        asked, ctrl = log[:m, 2] > 0, log[:m, 4] > 0
        check("request log matches the saved steps", bool((ctrl == human[:m]).all()), f"steps where the two disagree about who was in control: {int((ctrl != human[:m]).sum())}")
        starts = np.flatnonzero(asked & ~np.r_[False, asked[:-1]])
        ends = np.flatnonzero(asked & ~np.r_[asked[1:], False])
        held = ends - starts + 1
        cut = np.array([ctrl[e] or ctrl[min(e + 1, m - 1)] or last[e] for e in ends])  # ended by a takeover or the episode's end
        short = (held < config.get("ask_hold", 20)) & ~cut
        check("a request stays up at least ask_hold steps unless answered", int(short.sum()) == 0, f"{len(starts)} requests, median length {int(np.median(held))}, shorter than {config.get('ask_hold')} without a takeover or episode end: {int(short.sum())}")
        check("no request while the person controls", int((asked & ctrl & np.r_[False, ctrl[:-1]]).sum()) == 0, f"steps asking during a takeover (after its first step): {int((asked & ctrl & np.r_[False, ctrl[:-1]]).sum())}")
# 8. Pace: how fast the session ran.
t = acc.Scalars("training/success"); wall = np.array([x.wall_time for x in t]); st = np.array([x.step for x in t])
rate = np.diff(st) / np.maximum(np.diff(wall), 1e-6)
print(f"       pace: median {np.median(rate):.1f} steps per second between episode ends (20 is real time); session wall time {(wall[-1] - wall[0]) / 60:.0f} min")
