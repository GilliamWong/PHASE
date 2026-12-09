"""Per session, from the saved steps (numpy only): who picks the can up, where each side lets go of it, and how
strongly cloning acts over time.  python who_does_what_np.py"""
import glob, json, os, sys, zipfile
import numpy as np
RUNS = os.environ.get("RUNS_DIR", "D:/599J_runs")  # the folder holding the session folders
O = 23
def load(run, A=7):
    W = 2 * O + A + 4
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4"); width = width or len(flat); parts.append(flat.reshape(-1, width)[:, :W])
    return np.concatenate(parts)
pattern = sys.argv[1] if len(sys.argv) > 1 else "live_norot_fixed_can_*"
for run in sorted(glob.glob(os.path.join(RUNS, pattern)), key=lambda r: r[-15:]):
    if not glob.glob(run + "/buffer/step_*.pt"): continue
    cfg = json.load(open(run + "/config.json"))
    A = 7 if cfg.get("rotation_actions", True) else 4
    rows = load(run, A); n = len(rows)
    if n < 8000: continue
    obs, act, reward, human, nxt = rows[:, :O], rows[:, O:O + A], rows[:, O + A], rows[:, O + A + 2] > 0, rows[:, O + A + 3:2 * O + A + 3]
    new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); length = np.bincount(ep); E = len(first)
    success = np.zeros(E, bool); success[ep[reward > 0]] = True
    end = first + length - 1
    z0 = obs[first[0], 9]; up = obs[:, 9] > z0 + 0.04
    apart = np.linalg.norm(obs[:, 0:3], axis=1); usual = np.median(apart[up]); held = up & (apart < usual + 0.02)
    # where a success comes to rest
    goal = np.median(nxt[end[success], 7:10], axis=0)
    # who picks it up: in the 15 steps before the can first rises, who was in control
    lifter = np.full(E, -1)  # -1 never lifted, 0 robot, 1 human
    for e in range(E):
        seg = np.flatnonzero(up[first[e]:end[e] + 1])
        if len(seg):
            t = first[e] + seg[0]; lifter[e] = int(human[max(first[e], t - 15):t + 1].mean() > 0.5)
    # releases: the can is held and lifted at step i, and the gripper command changes from close to open
    g = act[:, A - 1]
    rel = np.flatnonzero(held[:-1] & (g[:-1] < 0) & (np.r_[1.0, g[:-2]] > 0) & (ep[:-1] == np.r_[ep[0], ep[:-2]]))
    name = run.split("fixed_can_")[1].split("_can_mh")[0]
    print(f"{run[-15:]} {name:13s} {n:>5d} steps")
    for lo in range(0, min(n, 30000), 10000):
        k = (first >= lo) & (first < lo + 10000)
        hr = rel[(rel >= lo) & (rel < lo + 10000) & human[rel]]; rr = rel[(rel >= lo) & (rel < lo + 10000) & ~human[rel]]
        def where(x):
            if not len(x): return "none"
            dxy = np.linalg.norm(obs[x, 7:9] - goal[:2], axis=1) * 100; h = (obs[x, 9] - goal[2]) * 100
            good = success[ep[x]] & (end[ep[x]] - x < 40)
            return f"{len(x):>3d} (led to success {good.mean():.0%}); from the resting point: sideways median {np.median(dxy):.0f} cm (90th pct {np.percentile(dxy, 90):.0f}), height {np.median(h):.0f} cm"
        print(f"   {lo // 1000:>2d}-{(lo + 10000) // 1000}k: episodes {int(k.sum()):>3d}; can picked up by robot {np.mean(lifter[k] == 0):.0%}, by you {np.mean(lifter[k] == 1):.0%}, never {np.mean(lifter[k] == -1):.0%}; human share of steps {human[lo:lo + 10000].mean():.0%}")
        print(f"          your releases:  {where(hr)}")
        print(f"          robot releases: {where(rr)}")
