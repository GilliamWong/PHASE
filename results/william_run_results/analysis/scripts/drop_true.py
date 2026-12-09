"""Separates real drops (the can leaves the hand) from the hand lowering the can.  python drop_true.py RUN"""
import glob, sys
import numpy as np
import torch
sys.path.insert(0, ".")
from rlpd.agent import RLPDAgent

run, every = sys.argv[1], 2000
rows = torch.cat([torch.load(f, map_location="cpu") for f in sorted(glob.glob(run + "/buffer/step_*.pt"))])
n = len(rows); mode = None
for start in range(0, n, every):
    agent = RLPDAgent.from_checkpoint(f"{run}/checkpoints/step_{start:07d}.pt", torch.device("cpu"))
    o, a = agent.obs_dim, agent.action_dim
    if mode is None: mode = np.zeros((n, a))
    with torch.no_grad(): mode[start:start + every] = agent.actor.mode(rows[start:start + every, :o]).numpy()
rows = rows.numpy()
obs, act, reward, human, nxt = rows[:, :o], rows[:, o:o + a], rows[:, o + a], rows[:, o + a + 2] > 0, rows[:, o + a + 3:2 * o + a + 3]
g = a - 1
new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); length = np.bincount(ep)
success = np.zeros(ep.max() + 1, bool); success[ep[reward > 0]] = True
end = first[ep] + length[ep] - 1; to_end = end - np.arange(n)
z0 = obs[first[ep], 9]
up = obs[:, 9] > z0 + 0.04
apart = np.linalg.norm(obs[:, 0:3], axis=1)            # distance between the can and the hand
held = up & (apart < np.percentile(apart[up], 50) + 0.02)
print(f"{run[-52:]}: can-to-hand distance while lifted: median {np.median(apart[up]) * 100:.1f} cm, 90th percentile {np.percentile(apart[up], 90) * 100:.1f} cm")
# A real drop: held now, and within 8 steps the can is more than 6 cm from the hand (and it is not the put-down of a success).
drops = []
i = 0
while i < n - 1:
    if held[i] and not human[i] and not (success[ep[i]] and to_end[i] < 15):
        j = min(i + 8, end[i])
        if apart[j] > np.median(apart[up]) + 0.06 and not held[i + 1:j + 1].all():
            k = i
            while k < j and held[k + 1]:
                k += 1
            drops.append(k); i = j + 1; continue
    i += 1
drops = np.array(sorted(set(drops)))
goal_rows = np.flatnonzero(success[ep] & (to_end == 12) & up)
goal = np.median(obs[goal_rows, 7:9], axis=0) if len(goal_rows) else obs[success[ep] & (to_end == 0), 7:9].mean(0)
dist = np.linalg.norm(obs[:, 7:9] - goal, axis=1)
carry = np.flatnonzero(held & ~human)
gap = np.abs(obs[:, 21] - obs[:, 22])
for lo in range(0, n - 1, 10000):
    d = drops[(drops >= lo) & (drops < lo + 10000)]
    c = carry[(carry >= lo) & (carry < lo + 10000)]
    if not len(d):
        print(f"  {lo // 1000}-{(lo + 10000) // 1000}k: no real drops; robot steps holding the can {len(c)}"); continue
    intended = np.array([(mode[max(k - 3, first[ep[k]]):k + 1, g] < 0).mean() > 0.5 for k in d])     # the policy meant to open
    sent = np.array([(act[max(k - 3, first[ep[k]]):k + 1, g] < 0).mean() > 0.5 for k in d])
    settle = np.minimum(d + 15, end[d]); q = nxt[settle, 10:14]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1, 1)))
    ended = ~success[ep[d]] & (length[ep[d]] < 400)
    print(f"  {lo // 1000}-{(lo + 10000) // 1000}k: {len(d)} real drops in {len(c)} robot steps holding the can ({1000 * len(d) / max(len(c), 1):.1f} per 1,000); "
          f"policy meant to open in {intended.mean():.0%}, opened only through noise in {(sent & ~intended).mean():.0%}, neither (slipped or knocked) in {(~sent & ~intended).mean():.0%}; "
          f"distance from the put-down point median {np.median(dist[d]) * 100:.0f} cm; can left lying over {np.mean(tilt > 45):.0%}; episode then ended by the person {ended.mean():.0%} "
          f"(lying over: {np.mean(ended[tilt > 45]) if (tilt > 45).any() else float('nan'):.0%}, upright: {np.mean(ended[tilt <= 45]) if (tilt <= 45).any() else float('nan'):.0%})")
c = carry
print(f"  whole session: robot holding steps {len(c)}; policy intends open on {np.mean(mode[c, g] < 0):.0%} of them, command sent is open on {np.mean(act[c, g] < 0):.0%}; "
      f"far (>8 cm) from the put-down point: intends open {np.mean(mode[c[dist[c] > 0.08], g] < 0):.0%}, sent open {np.mean(act[c[dist[c] > 0.08], g] < 0):.0%}")
