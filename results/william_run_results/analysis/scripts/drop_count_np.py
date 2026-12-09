"""Counts real drops (the can leaves the hand while lifted) per session, reading the saved steps with numpy only
(no torch), so it is safe while a live session is open.  python drop_count_np.py [NAME_PATTERN]
Same definition as drop_true.py: the robot holds the lifted can, and within 8 steps the can is more than 6 cm
further from the hand than usual; the put-down of a successful episode does not count."""
import glob, json, os, sys, zipfile
import numpy as np

RUNS = os.environ.get("RUNS_DIR", "D:/599J_runs")  # the folder holding the session folders
O = 23
def load(run, A=7):
    W = 2 * O + A + 4
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4")
        width = width or len(flat)  # the first file holds one step
        parts.append(flat.reshape(-1, width)[:, :W])
    return np.concatenate(parts)

pattern = sys.argv[1] if len(sys.argv) > 1 else "live_norot_fixed_can_*"
print("session | steps | per window (0-10k, 10-20k, 20-30k): real drops by the robot / robot steps holding the can (per 1,000) | gripper command at the drop was 'open' | within 30 steps after you handed back | episode then ended by you | drops while you held it")
for run in sorted(glob.glob(os.path.join(RUNS, pattern)), key=lambda r: r[-15:]):
    if not glob.glob(run + "/buffer/step_*.pt"): continue
    cfg = json.load(open(run + "/config.json"))
    A = 7 if cfg.get("rotation_actions", True) else 4
    rows = load(run, A); n = len(rows)
    if n < 5000: continue
    obs, act, reward, human, nxt = rows[:, :O], rows[:, O:O + A], rows[:, O + A], rows[:, O + A + 2] > 0, rows[:, O + A + 3:2 * O + A + 3]
    new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); length = np.bincount(ep)
    success = np.zeros(ep.max() + 1, bool); success[ep[reward > 0]] = True
    end = first[ep] + length[ep] - 1; to_end = end - np.arange(n)
    up = obs[:, 9] > obs[first[ep], 9] + 0.04
    apart = np.linalg.norm(obs[:, 0:3], axis=1); usual = np.median(apart[up])
    held = up & (apart < usual + 0.02)
    since_human = np.zeros(n, int); c = 10**6
    for i in range(n):
        c = 10**6 if new_ep[i] else c
        c = 0 if human[i] else c + 1
        since_human[i] = c
    def find(who):
        drops, i = [], 0
        while i < n - 1:
            if held[i] and who[i] and not (success[ep[i]] and to_end[i] < 15):
                j = min(i + 8, end[i])
                if apart[j] > usual + 0.06 and not held[i + 1:j + 1].all():
                    k = i
                    while k < j and held[k + 1]: k += 1
                    drops.append(k); i = j + 1; continue
            i += 1
        return np.array(sorted(set(drops)), dtype=int)
    d, dh = find(~human), find(human)
    carry = held & ~human
    asking = bool(cfg.get("ask_stall") or cfg.get("ask_drop"))
    name = ("asking" if asking else "no asking") + "".join(" + " + k for k, on in (("own", cfg.get("recall_weight", 0)), ("repeat", cfg.get("ask_repeat_boost", 0)), ("box", cfg.get("release_gain", 0)), ("penalty", cfg.get("give_up_penalty", 0)), ("terminal", cfg.get("give_up_terminal")), ("loglik", cfg.get("bc_loss") == "log_prob"), ("outcome", cfg.get("bc_weighting") == "takeover_outcome")) if on)
    cells = []
    for lo in range(0, min(n, 30000), 10000):
        w = (d >= lo) & (d < lo + 10000); cs = int(carry[lo:lo + 10000].sum())
        cells.append(f"{int(w.sum()):>2d}/{cs:<5d}({1000 * w.sum() / max(cs, 1):4.1f})")
    k = d[d < 30000]
    if len(k):
        opened = np.array([(act[max(x - 3, first[ep[x]]):x + 1, A - 1] < 0).mean() > 0.5 for x in k])
        ended = ~success[ep[k]] & (length[ep[k]] < 400)
        extra = f"{opened.mean():.0%} | {np.mean(since_human[k] <= 30):.0%} | {ended.mean():.0%} ({int(ended.sum())})"
    else:
        extra = "- | - | -"
    print(f"{run[-15:]} {name:22s} | {n:>5d} | " + " ".join(cells) + f" | {extra} | {int((dh < 30000).sum())}")
