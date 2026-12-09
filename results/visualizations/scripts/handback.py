"""Do people hand back when the robot's own value is higher than when they took over? Every hand-back, per session.
numpy, scipy and matplotlib; needs critic_values.py's output.
  python results/visualizations/scripts/handback.py
Writes results/visualizations/data/handbacks.csv, data/handback_values.txt, figures/12_handback_values.png (Can) and,
once Lift critic values exist, figures/12_handback_values_lift.png.

For each takeover that hands control back inside its episode (first step t0, last human step t1, hand-back h = t1+1):
  dV          V(h) - V(t0): the robot's critic value of the state it gets back, minus that of the state it was taken
              over in. V is evaluated on the state after the person's actions, so V(h) is how well the robot expects
              to do from where it was handed back.
  percentile  where V(t0) and V(h) fall among the values of all robot-controlled steps of the same 2,000-step block
              (same checkpoint, same point in training).
  robot dV    for comparison: the median value change over windows of the same number of steps in which the robot
              alone was in control, in the same block and episode-internal.
  then        what followed: the robot finished with no further takeover ("success, no further takeover"), another
              takeover came, or the episode failed without one.
Takeovers that end their episode (success, T or the time limit during the takeover) have no hand-back and are
counted apart. Reward-DAgger-style sessions are left out: once taken over, an episode is the person's to its end.
"""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import style
from live_sessions import (DATA, ENDED_WITH_T, FIGURES, LIFT_SESSIONS, PEOPLE, REWARD_DAGGER, SUCCESS, TIME_LIMIT,
                           Session, critic_value_path, finished_lift_sessions, load_all)

BLOCK = 2000
THEN = ("success, no further takeover", "another takeover", "failed, no further takeover", "session ended")


def percentile_in_block(values, robot, steps):
    """For each step, the share of the same block's robot-step values at or below its value."""
    out = np.zeros(len(steps))
    for i, t in enumerate(steps):
        lo = (t // BLOCK) * BLOCK
        pool = values[lo:lo + BLOCK][robot[lo:lo + BLOCK]]
        out[i] = np.mean(pool <= values[t])
    return out


def robot_value_change(s, robot, length, block):
    """Median value change over windows of `length` steps run by the robot alone, inside one episode, in a block."""
    lo, hi = block * BLOCK, min((block + 1) * BLOCK, len(s.ep))
    starts = np.arange(lo, hi - length)
    if not len(starts):
        return np.nan
    owned = np.r_[0, np.cumsum(~robot)]
    clean = (owned[starts + length + 1] - owned[starts] == 0) & (s.ep[starts] == s.ep[starts + length])
    if not clean.any():
        return np.nan
    return float(np.median(s.value[starts[clean] + length] - s.value[starts[clean]]))


def handbacks(s) -> dict:
    robot = ~s.person_owned
    rows = dict(t0=[], h=[], length=[], dv=[], then=[], same_block=[], robot_dv=[], request=[])
    ended = {SUCCESS: 0, ENDED_WITH_T: 0, TIME_LIMIT: 0, "unfinished at the end": 0}
    for t0, t1 in zip(s.takeover_start, s.takeover_end):
        e = s.ep[t0]
        if t1 >= s.end[e]:  # the takeover ran to the episode's end (or past it): no hand-back
            ended[s.outcome[e]] += 1
            continue
        h = t1 + 1
        later = s.human[h:s.end[e] + 1].any()
        if later:
            then = "another takeover"
        elif s.outcome[e] == SUCCESS:
            then = "success, no further takeover"
        elif s.outcome[e] in (ENDED_WITH_T, TIME_LIMIT):
            then = "failed, no further takeover"
        else:
            then = "session ended"
        rows["t0"].append(t0)
        rows["h"].append(h)
        rows["length"].append(h - t0)
        rows["dv"].append(float(s.value[h] - s.value[t0]))
        rows["then"].append(then)
        rows["same_block"].append(t0 // BLOCK == h // BLOCK)
        rows["robot_dv"].append(robot_value_change(s, robot, h - t0, h // BLOCK))
        rows["request"].append(bool(s.asked[t0]) if s.asked is not None else False)
    out = {k: np.array(v) for k, v in rows.items()}
    out["pct_start"] = percentile_in_block(s.value, robot, out["t0"])
    out["pct_back"] = percentile_in_block(s.value, robot, out["h"])
    out["ended_episode"] = ended
    return out


def summarize(label, hb) -> list:
    dv, n = hb["dv"], len(hb["dv"])
    if n == 0:
        return [f"{label}: no hand-backs"]
    p = wilcoxon(dv).pvalue if n >= 6 else float("nan")
    same = hb["same_block"]
    ok = hb["then"] == "success, no further takeover"
    up = dv > 0
    robot = hb["robot_dv"]
    finite = np.isfinite(robot)
    lines = [
        f"{label}: {n} hand-backs; dV median {np.median(dv):+.2f} (25-75% {np.percentile(dv, 25):+.2f} to {np.percentile(dv, 75):+.2f}), "
        f"higher at hand-back in {up.mean():.0%} (Wilcoxon p = {p:.2g}); same block only: {same.sum()} hand-backs, "
        f"higher in {up[same].mean():.0%}, median {np.median(dv[same]):+.2f}",
        f"    percentile among the block's robot steps: at takeover start median {np.median(hb['pct_start']):.0%}, at hand-back "
        f"{np.median(hb['pct_back']):.0%}; robot alone over the same number of steps: median dV {np.median(robot[finite]):+.2f} "
        f"(the hand-back dV beats it in {np.mean(dv[finite] > robot[finite]):.0%})",
        f"    then: " + ", ".join(f"{k} {int((hb['then'] == k).sum())}" for k in THEN)
        + f"; succeeded with no further takeover after dV > 0: {ok[up].mean() if up.any() else float('nan'):.0%} ({int(ok[up].sum())}/{int(up.sum())}), "
        f"after dV <= 0: {ok[~up].mean() if (~up).any() else float('nan'):.0%} ({int(ok[~up].sum())}/{int((~up).sum())})",
    ]
    ended = hb.get("ended_episode")
    if ended:
        lines.append("    takeovers that ended their episode (no hand-back): " + ", ".join(f"{k} {v}" for k, v in ended.items() if v))
    return lines


def merge(parts):
    keys = [k for k in parts[0] if k != "ended_episode"]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def figure(sessions, table, title, subtitle, path, groups):
    """groups: list of (group label, [sessions]) shown left to right."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    rng = np.random.default_rng(0)
    xticks, xlabels = [], []
    x = 0
    positions = {}
    for label, members in groups:
        for s in members:
            positions[s.spec] = x
            xticks.append(x)
            xlabels.append(f"{label}\n{s.spec.method}")
            x += 1
        x += 0.6
    ax = axes[0]
    for s in sessions:
        hb, pos = table[s.spec], positions[s.spec]
        color = style.METHOD_COLORS[s.spec.method]
        dv = hb["dv"]
        ax.scatter(pos + rng.uniform(-0.28, 0.28, len(dv)), dv, s=10, color=color, alpha=0.55, lw=0, zorder=3)
        ax.plot([pos - 0.32, pos + 0.32], [np.median(dv)] * 2, color=style.INK, lw=2, zorder=4)
        ax.text(pos, ax.get_ylim()[1] if False else np.percentile(dv, 99) + 0.4, f"{np.mean(dv > 0):.0%} up\nn={len(dv)}",
                ha="center", va="bottom", fontsize=8, color=style.INK)
    ax.axhline(0, color=style.AXIS, lw=1, zorder=1)
    ax.set_xticks(xticks, xlabels, fontsize=8.5)
    ax.set_ylabel("value at hand-back minus value at takeover start")
    ax.grid(True, axis="y")
    ax.set_title("Change in the robot's own value across each takeover", color=style.INK)
    # B: percentile at takeover start and at hand-back.
    ax = axes[1]
    for i, s in enumerate(sessions):
        hb = table[s.spec]
        a, b = np.median(hb["pct_start"]) * 100, np.median(hb["pct_back"]) * 100
        color = style.METHOD_COLORS[s.spec.method]
        ax.plot([a, b], [i, i], color=color, lw=2, zorder=2)
        ax.scatter([a], [i], s=60, facecolor=style.SURFACE, edgecolor=color, lw=2, zorder=3)
        ax.scatter([b], [i], s=60, color=color, edgecolor=style.SURFACE, lw=1, zorder=3)
    ax.set_yticks(range(len(sessions)), [f"{s.spec.person}, {s.spec.method}" for s in sessions])
    ax.set_ylim(len(sessions) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("percentile among the same block's robot-step values (median)")
    ax.grid(True, axis="x")
    ax.set_title("Where the values sit in training's range\n(hollow: takeover start, filled: hand-back)", color=style.INK)
    # C: untouched success after a hand-back, by whether the value went up.
    ax = axes[2]
    for i, s in enumerate(sessions):
        hb = table[s.spec]
        ok = hb["then"] == "success, no further takeover"
        up = hb["dv"] > 0
        for j, (m, shade) in enumerate(((up, 1.0), (~up, 0.45))):
            rate = ok[m].mean() if m.any() else 0
            y = i + (j - 0.5) * 0.36
            ax.barh(y, rate, height=0.32, color=style.METHOD_COLORS[s.spec.method], alpha=shade, zorder=2)
            ax.text(rate + 0.01, y, f"{int(ok[m].sum())}/{int(m.sum())}", va="center", fontsize=8, color=style.INK)
    ax.set_yticks(range(len(sessions)), [""] * len(sessions))
    ax.set_ylim(len(sessions) - 0.5, -0.5)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.grid(True, axis="x")
    ax.set_title("Robot then finished with no further takeover\n(dark: value went up, light: it did not)", color=style.INK)
    fig.subplots_adjust(top=0.8, bottom=0.17, wspace=0.35)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", fontsize=10, color=style.INK_2)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    style.setup()
    can = load_all(need_values=True)
    lift = [Session(spec) for spec in LIFT_SESSIONS + finished_lift_sessions("William")
            if spec.method != REWARD_DAGGER and os.path.exists(critic_value_path(spec))]
    table = {s.spec: handbacks(s) for s in can + lift}
    lines = ["Hand-backs: the robot's own critic value at the hand-back step against the takeover's first step "
             "(see handback.py). Can, per session:"]
    for s in can:
        lines += summarize(f"  {s.spec.person}, {s.spec.method}", table[s.spec])
    lines.append("Can, pooled over the three people:")
    for method in ("no asking", "asking"):
        lines += summarize(f"  {method}", merge([table[s.spec] for s in can if s.spec.method == method]))
    lines.append("Can, pooled over both modes, per person:")
    for person in PEOPLE:
        lines += summarize(f"  {person}", merge([table[s.spec] for s in can if s.spec.person == person]))
    asking = merge([table[s.spec] for s in can if s.spec.method == "asking"])
    req = asking["request"]
    lines.append(f"Can, asking sessions: takeovers that answered a showing request: dV higher in {np.mean(asking['dv'][req] > 0):.0%} "
                 f"(n={int(req.sum())}); others: {np.mean(asking['dv'][~req] > 0):.0%} (n={int((~req).sum())})")
    if lift:
        lines.append("Lift (Reward-DAgger-style left out; RLIF's critic is on another reward scale), per session:")
        for s in lift:
            lines += summarize(f"  {s.spec.person}, {s.spec.method} ({s.spec.order})", table[s.spec])
    open(f"{DATA}/handback_values.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    with open(f"{DATA}/handbacks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["person", "task", "method", "takeover_start", "hand_back_step", "length", "value_start", "value_back",
                    "dV", "same_block", "percentile_start", "percentile_back", "robot_alone_dV_same_length", "request_showing", "then"])
        for s in can + lift:
            hb = table[s.spec]
            for i in range(len(hb["dv"])):
                w.writerow([s.spec.person, s.spec.task, s.spec.method, hb["t0"][i], hb["h"][i], hb["length"][i],
                            round(float(s.value[hb["t0"][i]]), 3), round(float(s.value[hb["h"][i]]), 3), round(hb["dv"][i], 3),
                            int(hb["same_block"][i]), round(hb["pct_start"][i], 3), round(hb["pct_back"][i], 3),
                            round(hb["robot_dv"][i], 3), int(hb["request"][i]), hb["then"][i]])
    by = {(s.spec.person, s.spec.method): s for s in can}
    ordered = [by[(p, m)] for p in PEOPLE for m in ("no asking", "asking")]
    pooled = {m: merge([table[s.spec] for s in can if s.spec.method == m]) for m in ("no asking", "asking")}
    figure(ordered, table,
           f"People hand back once the robot's value has risen ({np.mean(pooled['no asking']['dv'] > 0):.0%} of hand-backs "
           f"without asking, {np.mean(pooled['asking']['dv'] > 0):.0%} with); with asking the rise is smaller (median "
           f"{np.median(pooled['asking']['dv']):+.2f} against {np.median(pooled['no asking']['dv']):+.2f})",
           "Can, every takeover that handed control back inside its episode. Value: the robot's own critic (ensemble-mean Q of its "
           "mean action, block-start checkpoint) of the state, after the person's actions; a success is worth 10.",
           f"{FIGURES}/12_handback_values.png", [(p, [by[(p, 'no asking')], by[(p, 'asking')]]) for p in PEOPLE])
    if lift:
        figure(lift, table, "Lift: the value is higher at hand-back in five of six sessions (58-79% of hand-backs); "
               "William's no-asking session, with 16 hand-backs, is the exception",
               "Ben's and William's Lift sessions with critic values (Reward-DAgger-style left out: no hand-back). RLIF's critic "
               "learns from -1 per takeover and no success reward, so its values are on another scale.",
               f"{FIGURES}/12_handback_values_lift.png", [(s.spec.person, [s]) for s in lift])


if __name__ == "__main__":
    main()
