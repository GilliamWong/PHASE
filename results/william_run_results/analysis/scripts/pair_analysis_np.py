"""Compares two live sessions (typically no asking and asking): how quickly the robot completes the task, how long
takeovers are, where they start, and how much they repeat. numpy only (safe while a live session is open).

  python pair_analysis_np.py SESSION_A SESSION_B [LABEL_A LABEL_B]

SESSION_*: a session folder (with config.json and buffer/). Time: 20 steps = 1 second.
A takeover's place: the hand position, the can position and the finger gap at its first step; two places are
near when hand and can are each within 5 cm and the finger gaps within 2 cm.
"""
import glob
import json
import sys
import zipfile

import numpy as np

O = 23  # observation size (Can)
STEPS = 30000
RADIUS = 0.05


def load(run):
    config = json.load(open(run + "/config.json"))
    a = 7 if config.get("rotation_actions", True) else 4
    width = 2 * O + a + 4
    parts, saved_width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f)
        name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4")
        saved_width = saved_width or len(flat)  # the first file holds one step
        parts.append(flat.reshape(-1, saved_width)[:, :width])
    rows = np.concatenate(parts)[:STEPS]
    return rows, a


def summarize(run, label):
    rows, a = load(run)
    n = len(rows)
    obs, reward, human, nxt = rows[:, :O], rows[:, O + a], rows[:, O + a + 2] > 0, rows[:, O + a + 3:2 * O + a + 3]
    new_ep = np.ones(n, bool)
    new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    ep = np.cumsum(new_ep) - 1
    first = np.flatnonzero(new_ep)
    length = np.bincount(ep)
    ok = np.zeros(ep.max() + 1, bool)
    ok[ep[reward > 0]] = True
    touched = np.zeros(ep.max() + 1, bool)
    touched[ep[human]] = True
    starts = np.flatnonzero(human & ~np.r_[False, human[:-1]])
    ends = np.flatnonzero(human & ~np.r_[human[1:], False])
    takeover_len = ends - starts + 1
    place = np.c_[obs[starts, 14:17], obs[starts, 7:10], np.abs(obs[starts, 21] - obs[starts, 22])]
    lifted = obs[:, 9] > obs[first[0], 9] + 0.04

    print(f"== {label}: {run.replace(chr(92), '/').split('/')[-1]}")
    print(f"  {n} steps, {ep.max() + 1} episodes, {int(human.sum())} human steps, {len(starts)} takeovers")
    print("  successful episodes, mean seconds per 10k steps: untouched (count) | touched (count) | all (count)")
    for lo in range(0, STEPS, 10000):
        e = np.flatnonzero((first >= lo) & (first < lo + 10000))
        e = e[e < len(ok)]
        u, t, s = e[ok[e] & ~touched[e]], e[ok[e] & touched[e]], e[ok[e]]
        cell = lambda x: f"{length[x].mean() / 20:5.1f} ({len(x)})" if len(x) else "    - (0)"
        print(f"    {lo // 1000:>2d}-{lo // 1000 + 10}k: {cell(u)} | {cell(t)} | {cell(s)}")
    lift, carry = [], []
    for e in np.flatnonzero(ok & ~touched):
        if first[e] < 20000:
            continue
        seg = np.flatnonzero(lifted[first[e]:first[e] + length[e]])
        if len(seg):
            lift.append(seg[0] / 20)
            carry.append((length[e] - seg[0]) / 20)
    if lift:
        print(f"  untouched successes after 20k: reach and lift {np.mean(lift):.1f} s, carry and place {np.mean(carry):.1f} s ({len(lift)} episodes)")
    print("  takeovers per 10k: count | length in steps: median, mean (25th-75th percentile) | human steps")
    for lo in range(0, STEPS, 10000):
        m = (starts >= lo) & (starts < lo + 10000)
        if m.any():
            x = takeover_len[m]
            print(f"    {lo // 1000:>2d}-{lo // 1000 + 10}k: {int(m.sum()):>3d} | {np.median(x):5.0f}, {x.mean():5.1f} "
                  f"({np.percentile(x, 25):.0f}-{np.percentile(x, 75):.0f}) | {int(x.sum())}")
    x = takeover_len
    print(f"    all    : {len(x):>3d} | {np.median(x):5.0f}, {x.mean():5.1f} ({np.percentile(x, 25):.0f}-{np.percentile(x, 75):.0f}) | {int(x.sum())}")
    print(f"  takeovers starting before the can is lifted: {1 - lifted[starts].mean():.0%}")
    return place


def near(a, b):
    return ((np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=-1) < RADIUS)
            & (np.linalg.norm(a[:, None, 3:6] - b[None, :, 3:6], axis=-1) < RADIUS)
            & (np.abs(a[:, None, 6] - b[None, :, 6]) < 0.02))


if __name__ == "__main__":
    run_a, run_b = sys.argv[1].rstrip("/\\"), sys.argv[2].rstrip("/\\")
    label_a, label_b = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
    places = {label_a: summarize(run_a, label_a), label_b: summarize(run_b, label_b)}
    print(f"== takeover places ({RADIUS * 100:.0f} cm)")
    for label, p in places.items():
        nn = near(p, p)
        np.fill_diagonal(nn, False)
        print(f"  within {label}: takeovers with another takeover near them {nn.any(1).mean():.0%}; average number of near takeovers {nn.sum(1).mean():.1f}")
    a, b = places[label_a], places[label_b]
    print(f"  across: {label_a} takeovers near some {label_b} takeover {near(a, b).any(1).mean():.0%}; "
          f"{label_b} takeovers near some {label_a} takeover {near(b, a).any(1).mean():.0%}")
