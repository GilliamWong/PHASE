"""How much do a session's takeovers repeat each other, and does the robot need help again where it got it?
numpy only (safe while a live session is open).  python intervention_overlap_np.py [NAME_PATTERN] [RADIUS_CM]
A takeover's place: the hand position, the can position, and how far the fingers are apart, at its first step.
Two places are near when all of these are within RADIUS_CM (default 5 cm) of each other.
repeat     : share of takeovers that start near an earlier takeover's start
recurs     : share of takeovers (before the last 20 episodes) followed by another takeover near the same place
             within the next 20 episodes (help there did not stick)
rescued    : share of takeovers whose episode then succeeded
"""
import glob, json, os, sys, zipfile
import numpy as np
RUNS = os.environ.get("RUNS_DIR", "D:/599J_runs")  # the folder holding the session folders
pattern = sys.argv[1] if len(sys.argv) > 1 else "live_norot_fixed_can_*"
R = (float(sys.argv[2]) if len(sys.argv) > 2 else 5.0) / 100
O = 23
def load(run, A):
    W = 2 * O + A + 4; parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4"); width = width or len(flat); parts.append(flat.reshape(-1, width)[:, :W])
    return np.concatenate(parts)[:30000]
print(f"radius {R * 100:.0f} cm | session | takeovers | repeat | recurs within 20 episodes | rescued | median takeover length | per 10k: takeovers (repeat share)")
for run in sorted(glob.glob(os.path.join(RUNS, pattern)), key=lambda r: r[-15:]):
    if not glob.glob(run + "/buffer/step_*.pt"): continue
    cfg = json.load(open(run + "/config.json")); A = 7 if cfg.get("rotation_actions", True) else 4
    r = load(run, A); n = len(r)
    if n < 20000: continue
    obs, reward, human, nxt = r[:, :O], r[:, O + A], r[:, O + A + 2] > 0, r[:, O + A + 3:2 * O + A + 3]
    new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    ep = np.cumsum(new_ep) - 1
    ok = np.zeros(ep.max() + 1, bool); ok[ep[reward > 0]] = True
    starts = np.flatnonzero(human & ~np.r_[False, human[:-1]])
    ends = np.flatnonzero(human & ~np.r_[human[1:], False])
    place = np.c_[obs[starts, 14:17], obs[starts, 7:10], np.abs(obs[starts, 21] - obs[starts, 22])]
    def near(i, j):
        return (np.linalg.norm(place[i, :3] - place[j, :3], axis=-1) < R) & (np.linalg.norm(place[i, 3:6] - place[j, 3:6], axis=-1) < R) & (np.abs(place[i, 6] - place[j, 6]) < 0.02)
    k = len(starts)
    repeat = np.array([near(i, np.arange(i)).any() if i else False for i in range(k)])
    last_ep = ep.max()
    judged = ep[starts] <= last_ep - 20
    recurs = np.array([near(i, np.flatnonzero((ep[starts] > ep[starts[i]]) & (ep[starts] <= ep[starts[i]] + 20))).any() for i in range(k)])
    name = ("asking" if cfg.get("ask_stall") or cfg.get("ask_drop") else "no asking") + (" v2" if cfg.get("gripper_intended") else "") + (" + box" if cfg.get("release_gain") else "") + (" + own" if cfg.get("recall_weight") else "") + (" + repeat" if cfg.get("ask_repeat_boost") else "")
    per = []
    for lo in range(0, 30000, 10000):
        m = (starts >= lo) & (starts < lo + 10000)
        per.append(f"{int(m.sum()):>3d} ({repeat[m].mean():.0%})" if m.any() else "  -")
    print(f"  {run[-15:]} {name:18s} | {k:>3d} | {repeat.mean():.0%} | {recurs[judged].mean():.0%} | {ok[ep[starts]].mean():.0%} | {int(np.median(ends - starts + 1)):>3d} | " + "  ".join(per))
