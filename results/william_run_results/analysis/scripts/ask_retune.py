"""Replays the asking rule with other thresholds on saved live sessions that had NO help box (so your takeovers
were your own choice), and scores each setting.  Run from the code folder, with no live session open:
  python ask_retune.py RUN [RUN ...]
Score per step = the robot's own critic value, from the checkpoint saved at the start of each 2,000-step block.
covered   takeovers (not at an episode's first step) with a request up at some point in the 40 steps before
ended     episodes you ended with T that had a request up in their last 60 robot steps
false     requests not followed within 40 steps by a takeover or by you ending the episode, per 1,000 robot steps
quiet ok  successful episodes you never touched in which the robot never asked
"""
import glob, itertools, sys
import numpy as np, torch
sys.path.insert(0, ".")
from rlpd.agent import RLPDAgent
from rlpd.human import StallTest

HOLD, BEFORE, END = 20, 40, 60
def trace(run):
    rows = torch.cat([torch.load(f, map_location="cpu") for f in sorted(glob.glob(run + "/buffer/step_*.pt"))])[:30000]
    n = len(rows); score = np.zeros(n)
    for start in range(0, n, 2000):
        agent = RLPDAgent.from_checkpoint(f"{run}/checkpoints/step_{start:07d}.pt", torch.device("cpu")); o, a = agent.obs_dim, agent.action_dim
        with torch.no_grad():
            obs = rows[start:start + 2000, :o]
            score[start:start + 2000] = agent.critic(obs, agent.actor.mode(obs)).mean(0).flatten().numpy()
    r = rows.numpy(); obs, reward, human, nxt = r[:, :o], r[:, o + a], r[:, o + a + 2] > 0, r[:, o + a + 3:2 * o + a + 3]
    new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    return score, human, new_ep, reward

data = [trace(run) for run in sys.argv[1:]]
print(f"{len(data)} sessions; {sum(int((h & ~np.r_[False, h[:-1]] & ~e).sum()) for _, h, e, _ in data)} takeovers after an episode's first step")
print("stall drop | covered takeovers | covered T-endings | false requests per 1,000 robot steps | requests per session | quiet untouched successes")
results = []
for stall, drop in itertools.product((10, 15, 20, 30, 40, 0), (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)):
    if stall == 0 and drop == 0: continue
    cov = tot = endc = endt = false = robot = reqs = quiet = quiet_t = 0
    for score, human, new_ep, reward in data:
        n = len(score); ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); length = np.bincount(ep); end = first + length - 1
        ok = np.zeros(ep.max() + 1, bool); ok[ep[reward > 0]] = True
        test = StallTest(stall, drop, 3); asked = np.zeros(n, bool); was_human, hold, was_asking = True, 0, False
        for t in range(n):
            if new_ep[t]: was_human, hold, was_asking = True, 0, False
            if was_human: test.reset(score[t])
            stuck = test.step(score[t])
            if stuck and not was_asking: hold = HOLD
            a = (stuck or hold > 0) and not human[t]
            hold = max(hold - 1, 0); asked[t] = a; was_asking = a; was_human = human[t]
        starts = np.flatnonzero(asked & ~np.r_[False, asked[:-1]])
        tk = np.flatnonzero(human & ~np.r_[False, human[:-1]] & ~new_ep)
        tot += len(tk); cov += sum(asked[max(first[ep[t]], t - BEFORE):t].any() for t in tk)
        gave = [e for e in range(ep.max()) if not ok[e] and length[e] < 400]
        endt += len(gave); endc += sum((asked[max(first[e], end[e] - END):end[e] + 1]).any() for e in gave)
        for s in starts:
            stop = min(s + BEFORE, end[ep[s]])
            answered = human[s:stop + 1].any() or (not ok[ep[s]] and length[ep[s]] < 400 and end[ep[s]] - s <= END)
            false += not answered
        robot += int((~human).sum()); reqs += len(starts)
        touched = np.zeros(ep.max() + 1, bool); touched[ep[human]] = True; asked_ep = np.zeros(ep.max() + 1, bool); asked_ep[ep[asked]] = True
        u = ok & ~touched; quiet_t += int(u.sum()); quiet += int((u & ~asked_ep).sum())
    results.append((stall, drop, cov / max(tot, 1), endc / max(endt, 1), 1000 * false / robot, reqs / len(data), quiet / max(quiet_t, 1)))
for r in results:
    mark = "  <- current" if (r[0], r[1]) == (20, 1.0) else ""
    print(f"{r[0]:>5d} {r[1]:>4.1f} | {r[2]:>6.0%} | {r[3]:>6.0%} | {r[4]:>6.1f} | {r[5]:>6.0f} | {r[6]:>6.0%}{mark}")
