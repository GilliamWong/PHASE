"""How Can takeovers changed with asking, per intervener (numpy only).  python results/slides/takeover_summary.py
For each takeover (a run of human steps, split at episode ends) it records the length, whether the person handed back
before lifting the can (can within 2 cm of its start height and not past the bin wall at y = 0), and whether the person
finished the task themselves (success reward on the takeover's last step). It also keeps the hand position (side view, cm,
every 2nd human step; height from the can's start) for the backup heatmap. Writes takeover_summary.json for make_charts.py."""
import glob
import json
import zipfile

import numpy as np

OBS, ACT = 23, 4  # Can observation and action sizes; buffer rows are obs | action | reward | mask | intervention | next_obs | ...
CAN, HAND, LIFTED_M = slice(7, 10), slice(14, 17), 0.02


def load(run):
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f)
        name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4")
        width = width or len(flat)
        parts.append(flat.reshape(-1, width))
    return np.concatenate(parts)[:30000]


out = {}
for who in ("william", "david", "ben"):
    for mode, pattern in (("no asking", "bcall"), ("asking", "stuck")):
        run = sorted(glob.glob(f"results/{who}_run_results/sessions/live_norot_fixed_can_{pattern}_v2_*"))[-1]
        r = load(run)
        obs, reward, human = r[:, :OBS], r[:, OBS + ACT], r[:, OBS + ACT + 2] > 0
        next_obs = r[:, OBS + ACT + 3:2 * OBS + ACT + 3]
        new_ep = np.ones(len(r), bool)
        new_ep[1:] = np.abs(next_obs[:-1] - obs[1:]).max(1) > 1e-6
        starts = np.flatnonzero(human & (~np.r_[False, human[:-1]] | new_ep))
        stops = np.flatnonzero(human & (~np.r_[human[1:], False] | np.r_[new_ep[1:], True]))
        can_start = obs[0, CAN]  # fixed start seed: the can starts in the same place every episode
        can_end = next_obs[stops, CAN]
        before_lift = (can_end[:, 2] - can_start[2] <= LIFTED_M) & (can_end[:, 1] <= 0)
        hand = obs[human][::2, HAND]
        hand_side_cm = np.c_[hand[:, 1] * 100, (hand[:, 2] - can_start[2]) * 100].round(1)
        out[f"{who}|{mode}"] = dict(takeovers=len(starts), median_length=float(np.median(stops - starts + 1)),
                                    share_before_lift=float(before_lift.mean()), share_person_finished=float((reward[stops] > 0).mean()),
                                    hand_side_cm=hand_side_cm.tolist())
        m = out[f"{who}|{mode}"]
        print(f"{who:8s} {mode:10s} takeovers {m['takeovers']:>3d} | median {m['median_length']:.0f} steps | "
              f"handed back before lifting {m['share_before_lift']:.0%} | person finished the task {m['share_person_finished']:.0%}")
out["can_start_y_cm"] = float(can_start[1] * 100)
json.dump(out, open("results/slides/takeover_summary.json", "w"))
