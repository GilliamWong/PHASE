"""Takeover paths on Can, per person, no asking vs asking (numpy only).
Side view in world coordinates: y (cm) runs from the can's start (left) toward the bin (right); height is measured from
the can's centre at the start. Each takeover (split at episode ends) is also resampled to 30 points over its length so a
median path can be drawn. Writes intervention_paths.json for make_charts.py."""
import glob, zipfile, json, numpy as np
O, A = 23, 4
def load(run):
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4"); width = width or len(flat); parts.append(flat.reshape(-1, width))
    return np.concatenate(parts)[:30000]
out = {}
for who in ("william", "david", "ben"):
    for mode, pat in (("no asking", "bcall"), ("asking", "stuck")):
        run = sorted(glob.glob(f"results/{who}_run_results/sessions/live_norot_fixed_can_{pat}_v2_*"))[-1]
        r = load(run); n = len(r)
        obs, human, nxt = r[:, :O], r[:, O + A + 2] > 0, r[:, O + A + 3:2 * O + A + 3]
        new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
        starts = np.flatnonzero(human & (~np.r_[False, human[:-1]] | new_ep))
        stops = np.flatnonzero(human & (~np.r_[human[1:], False] | np.r_[new_ep[1:], True]))
        can0 = obs[0, 7:10]
        paths, resampled, lengths, crossed = [], [], [], []
        for s, e in zip(starts, stops):
            hand = obs[s:e + 1, 14:17]
            yz = np.c_[hand[:, 1] * 100, (hand[:, 2] - can0[2]) * 100]
            paths.append(yz[::2].round(1).tolist()); lengths.append(e - s + 1)
            t = np.linspace(0, len(yz) - 1, 30)
            resampled.append(np.c_[np.interp(t, np.arange(len(yz)), yz[:, 0]), np.interp(t, np.arange(len(yz)), yz[:, 1])])
            crossed.append(bool((hand[:, 1] > 0).any()))  # the bin wall is at y = 0
        R = np.array(resampled)
        out[f"{who}|{mode}"] = dict(paths=paths, median=np.median(R, 0).round(2).tolist(), n=len(paths),
                                    median_length=float(np.median(lengths)), share_to_bin_side=float(np.mean(crossed)))
        m = out[f"{who}|{mode}"]
        print(f"{who:8s} {mode:10s} takeovers {m['n']:>3d} | median length {m['median_length']:.0f} steps | reached the bin side {m['share_to_bin_side']:.0%}")
out["can"] = [float(can0[1] * 100), 0.0]
json.dump(out, open("results/slides/intervention_paths.json", "w"))
