"""How people intervened on Lift, asking vs no asking (numpy only).  python results/slides/lift_interventions.py"""
import glob, zipfile, json, numpy as np
O, A = 19, 4  # Lift: cube 0:3, cube quat 3:7, gripper-to-cube 7:10, hand 10:13, hand quat 13:17, fingers 17:19
def load(run):
    parts, width = [], None
    for f in sorted(glob.glob(run + "/buffer/step_*.pt")):
        z = zipfile.ZipFile(f); name = [i.filename for i in z.infolist() if i.filename.endswith("data/0")][0]
        flat = np.frombuffer(z.read(name), dtype="<f4"); width = width or len(flat); parts.append(flat.reshape(-1, width))
    return np.concatenate(parts)[:10000]
out = []
print("person   mode       | eps | takeovers (per ep) | median len | early (first 1 s) | start: far >8cm / near / grasped | took the grasp | person finished the task | robot then finished alone | human steps")
for who in ("william", "david", "ben"):
    for mode, pat in (("no asking", "bcall"), ("asking", "stuck")):
        run = sorted(glob.glob(f"results/{who}_run_results/lift_sessions/live_norot_fixed_lift_{pat}_v2_*"))[-1]
        r = load(run); n = len(r)
        obs, act, reward, human, nxt = r[:, :O], r[:, O:O + A], r[:, O + A], r[:, O + A + 2] > 0, r[:, O + A + 3:2 * O + A + 3]
        new_ep = np.ones(n, bool); new_ep[1:] = np.abs(nxt[:-1] - obs[1:]).max(1) > 1e-6
        ep = np.cumsum(new_ep) - 1; first = np.flatnonzero(new_ep); end = np.r_[first[1:], n] - 1
        ok = np.zeros(ep.max() + 1, bool); ok[ep[reward > 0]] = True
        dist = np.linalg.norm(obs[:, 10:13] - obs[:, 0:3], axis=1) * 100
        gap = (obs[:, 17] - obs[:, 18]) * 100
        lifted = obs[:, 2] > obs[first[ep], 2] + 0.01
        # takeovers split at episode boundaries (a person can keep control into the next episode)
        starts = np.flatnonzero(human & (~np.r_[False, human[:-1]] | new_ep))
        stops = np.flatnonzero(human & (~np.r_[human[1:], False] | np.r_[new_ep[1:], True]))
        L = stops - starts + 1
        early = (starts - first[ep[starts]]) < 20
        held_start = (dist[starts] < 3) & (gap[starts] < 6)
        far = dist[starts] > 8; near = ~far & ~held_start
        took_grasp = np.array([(act[s:e + 1, -1] > 0).any() and not (act[max(s - 1, 0), -1] > 0) for s, e in zip(starts, stops)])
        took_lift = np.array([e == end[ep[s]] and ok[ep[s]] for s, e in zip(starts, stops)])  # the person finished the task in this takeover
        after_ok = []
        for s, e in zip(starts, stops):
            if e + 1 <= end[ep[s]]:
                rest = slice(e + 1, end[ep[s]] + 1)
                after_ok.append(ok[ep[s]] and not human[rest].any())
        row = dict(person=who, mode=mode, episodes=int(ep.max() + 1), takeovers=len(starts), median_length=float(np.median(L)), early=float(early.mean()),
                   far=float(far.mean()), near=float(near.mean()), holding=float(held_start.mean()), took_grasp=float(took_grasp.mean()), took_lift=float(took_lift.mean()),
                   robot_finished_after=float(np.mean(after_ok)) if after_ok else float("nan"), human_steps=int(human.sum()))
        out.append(row)
        print(f"{who:8s} {mode:10s} | {row['episodes']:>3d} | {len(starts):>3d} ({len(starts) / row['episodes']:.2f}) | {row['median_length']:>4.0f} | {early.mean():>5.0%} | "
              f"{far.mean():.0%} / {near.mean():.0%} / {held_start.mean():.0%} | {took_grasp.mean():.0%} | {took_lift.mean():.0%} | {row['robot_finished_after']:.0%} ({len(after_ok)}) | {row['human_steps']}")
json.dump(out, open("results/slides/lift_interventions.json", "w"), indent=1)
