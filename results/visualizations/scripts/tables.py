"""Saves every takeover and request of the six sessions as CSV files, and the numbers the README quotes.
numpy only.  python results/visualizations/scripts/tables.py
Writes results/visualizations/data/takeovers.csv, requests.csv and summary.txt.
"""
import csv

import numpy as np

from events import KINDS, PHASES, ANSWERS, requests, takeovers
from live_sessions import DATA, ENDED_WITH_T, SUCCESS, TIME_LIMIT, load_all, put_down_point


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    sessions = load_all(need_values=True)
    goal, _ = put_down_point(sessions)
    lines = [f"put-down point (median rest of successful cans, all sessions): x {goal[0]:.3f}, y {goal[1]:.3f}, z {goal[2]:.3f} m",
             f"can start: {sessions[0].can_start.round(3).tolist()} m; hand start {sessions[0].hand[0].round(3).tolist()} m", ""]
    tk_rows, rq_rows = [], []
    pooled = {False: {}, True: {}}
    for s in sessions:
        spec = s.spec
        t = takeovers(s, goal)
        n = len(t["step"])
        for i in range(n):
            tk_rows.append([spec.person, spec.mode, int(spec.ran_first), t["step"][i], t["end"][i], t["length"][i], t["episode"][i],
                            t["step_in_episode"][i], t["outcome"][i], t["phase"][i],
                            *np.round(t["hand"][i], 4), *np.round(t["can"][i], 4), round(float(t["value"][i]), 3),
                            *[int(t["kind: " + k][i]) for k in KINDS],
                            int(t["request showing"][i]) if spec.asking else "",
                            t["steps since request start"][i] if spec.asking else ""])
        eps = len(s.first)
        lines.append(f"== {spec.person}, {spec.mode} ({'ran first' if spec.ran_first else 'ran second'})")
        lines.append(f"  human steps {int(s.human.sum())}, takeovers {n}, median takeover length {np.median(t['length']):.0f} steps, "
                     f"episodes {eps}: success {int((s.outcome == SUCCESS).sum())}, ended with T {int((s.outcome == ENDED_WITH_T).sum())}, "
                     f"time limit {int((s.outcome == TIME_LIMIT).sum())}, 1 unfinished")
        lines.append("  kind: takeovers | human steps in them")
        for k in KINDS:
            m = t["kind: " + k]
            lines.append(f"    {k:28s} {int(m.sum()):>4d} | {int(t['length'][m].sum()):>6d}")
            pooled[spec.asking].setdefault(k, [0, 0])
            pooled[spec.asking][k][0] += int(m.sum())
            pooled[spec.asking][k][1] += int(t["length"][m].sum())
        lines.append("  phase at the takeover: " + ", ".join(f"{p} {int((t['phase'] == p).sum())}" for p in PHASES))
        # Facts the README quotes: help before the robot had moved, and cans lying over.
        at_start = np.linalg.norm(t["hand"] - s.hand[0], axis=1) < 0.04
        first_takeover = {}
        for step in t["step"]:
            first_takeover.setdefault(s.ep[step], s.step_in_ep[step])
        within_1s = sum(v < 20 for v in first_takeover.values())
        lying_eps = np.unique(s.ep[s.can_lying])
        tipped_by_person = sum(s.human[max(s.first[e], k - 10):k + 1].any()
                               for e in lying_eps for k in [s.first[e] + np.flatnonzero(s.can_lying[s.first[e]:s.end[e] + 1])[0]])
        lines.append(f"  takeovers with the hand still within 4 cm of its start: {int(at_start.sum())} ({int(t['length'][at_start].sum())} human steps); "
                     f"episodes with a takeover in their first second: {within_1s} of {eps}")
        lines.append(f"  episodes in which the can lay over: {len(lying_eps)} (the person in control within 10 steps before it fell: "
                     f"{tipped_by_person}); human steps with the can lying over: {int((s.can_lying & s.human).sum())}")
        lines.append(f"  episodes touched by the person per 10k steps: " + " / ".join(
            f"{np.isin(np.flatnonzero((s.first >= lo) & (s.first < lo + 10000)), s.ep[s.human]).mean():.0%}" for lo in (0, 10000, 20000))
            + "; human steps per 10k: " + " / ".join(str(int(s.human[lo:lo + 10000].sum())) for lo in (0, 10000, 20000)))
        if spec.asking:
            showing = t["request showing"]
            lead = t["steps since request start"]
            lines.append(f"  request showing at the takeover: {int(showing.sum())} of {n} ({showing.mean():.0%}), "
                         f"human steps in them {int(t['length'][showing].sum())} of {int(t['length'].sum())}; "
                         f"a request started within 40 steps before: {int(((lead >= 0) & (lead <= 40)).sum())}")
            r = requests(s, goal)
            for i in range(len(r["step"])):
                rq_rows.append([spec.person, int(spec.ran_first), r["step"][i], r["end"][i], r["length"][i], r["episode"][i], r["step_in_episode"][i],
                                r["outcome"][i], r["phase"][i], *np.round(r["hand"][i], 4), *np.round(r["can"][i], 4), r["answer"][i], r["then"][i],
                                r["steps_to_next_takeover"][i]])
            k = len(r["step"])
            lines.append(f"  requests {k}: " + ", ".join(f"{a} {int((r['answer'] == a).sum())} ({(r['answer'] == a).mean():.0%})" for a in ANSWERS)
                         + " (within 40 steps)")
            lines.append("  request phases: " + ", ".join(f"{p} {int((r['phase'] == p).sum())}" for p in PHASES))
        lines.append("")
    lines.append("== pooled over the three people: kind | takeovers no asking -> asking | human steps no asking -> asking")
    for k in KINDS:
        a, b = pooled[False][k], pooled[True][k]
        lines.append(f"  {k:28s} {a[0]:>4d} -> {b[0]:>4d} | {a[1]:>6d} -> {b[1]:>6d}")
    write_csv(f"{DATA}/takeovers.csv",
              ["person", "mode", "ran_first", "step", "end_step", "length", "episode", "step_in_episode", "episode_outcome", "phase",
               "hand_x", "hand_y", "hand_z", "can_x", "can_y", "can_z", "critic_value", *[f"kind_{k.replace(' ', '_')}" for k in KINDS],
               "request_showing", "steps_since_request_start"], tk_rows)
    write_csv(f"{DATA}/requests.csv",
              ["person", "ran_first", "step", "end_step", "length", "episode", "step_in_episode", "episode_outcome", "phase",
               "hand_x", "hand_y", "hand_z", "can_x", "can_y", "can_z", "answer_within_40_steps", "what_followed", "steps_to_next_takeover"], rq_rows)
    open(f"{DATA}/summary.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
