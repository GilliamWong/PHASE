"""Robot value before, during and after interventions, and how unfamiliar takeover states were (Can, six sessions).
numpy only; reads results/visualizations/data/critic_values (computed per step from block-start checkpoints)."""
import glob, zipfile, numpy as np, os, json
def load(run):
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4"); width = width or len(flat); parts.append(flat.reshape(-1, width))
    return np.concatenate(parts)
res, per = {}, []
for npy in sorted(glob.glob("results/visualizations/data/critic_values/*.npy")):
    name = os.path.basename(npy)[:-4]
    if "_can_" not in name: continue
    mode = "no asking" if "_bcall_" in name else "asking" if "_stuck_" in name else None
    if mode is None: continue
    run = os.path.normpath(glob.glob(f"results/*_run_results/*sessions/{name}")[0]); who = run.split(os.sep)[1].split("_")[0]
    O, A = 23, 4
    r = load(run); v = np.load(npy); n = min(len(r), len(v)); r, v = r[:n], v[:n]
    human = r[:, O + A + 2] > 0; obs, nxt = r[:, :O], r[:, O + A + 3:2 * O + A + 3]
    new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
    ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); end = np.r_[first[1:], n] - 1
    pct = np.full(n, np.nan)
    for lo in range(0, n, 2000):
        blk = np.arange(lo, min(lo + 2000, n)); ref = np.sort(v[blk][~human[blk] & np.isfinite(v[blk])])
        if len(ref) > 50: pct[blk] = np.searchsorted(ref, v[blk]) / len(ref)
    starts = np.flatnonzero(human & ~np.r_[False, human[:-1]] & ~new_ep)
    ends = np.flatnonzero(human & ~np.r_[human[1:], False])
    before, during, after = [], [], []
    for s in starts:
        e = ends[ends >= s][0]
        if e + 1 > end[ep[s]]: continue  # no hand-back inside the episode
        before.append(np.nanmean(pct[max(first[ep[s]], s - 20):s])); during.append(np.nanmean(pct[s:e + 1]))
        after.append(np.nanmean(pct[e + 1:min(end[ep[s]], e + 20) + 1]))
    feat = np.c_[obs[:, 7:10] - obs[:, 14:17], (obs[:, 21] - obs[:, 22])[:, None], obs[:, 7:10]]
    def novelty(t):
        lo = max(0, t - 2000); past = np.flatnonzero(~human[lo:t]) + lo; past = past[ep[past] != ep[t]]
        return np.linalg.norm(feat[past] - feat[t], axis=1).min() * 100 if len(past) > 50 else np.nan
    rng = np.random.default_rng(0)
    tk = [novelty(t) for t in starts if t > 2000]
    rs = [novelty(t) for t in rng.choice(np.flatnonzero(~human & (np.arange(n) > 2000)), 300, replace=False)]
    d = res.setdefault(mode, {"before": [], "during": [], "after": [], "nov_takeover": [], "nov_robot": []})
    d["before"] += before; d["during"] += during; d["after"] += after; d["nov_takeover"] += tk; d["nov_robot"] += rs
    per.append(dict(person=who, mode=mode, handbacks=len(before), before=float(np.nanmedian(before)), during=float(np.nanmedian(during)),
                    after=float(np.nanmedian(after)), novelty_takeover_cm=float(np.nanmedian(tk)), novelty_robot_cm=float(np.nanmedian(rs))))
    print(f"{who:8s} {mode:10s} hand-backs {len(before):>3d}: value percentile before {np.nanmedian(before):.0%}, during {np.nanmedian(during):.0%}, after {np.nanmedian(after):.0%} | "
          f"nearest earlier robot state: takeover starts {np.nanmedian(tk):.1f} cm, random robot steps {np.nanmedian(rs):.1f} cm")
summary = {m: {k: float(np.nanmedian(x)) for k, x in d.items()} | {"n": len(d["before"])} for m, d in res.items()}
for m, s in summary.items():
    print(f"POOLED {m:10s}: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()))
json.dump({"per_session": per, "pooled_median": summary}, open("results/slides/value_phases.json", "w"), indent=1)
