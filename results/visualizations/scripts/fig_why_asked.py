"""Figure 5: why the robot asked. For four kinds of episode per asking session, the robot's own critic value over the
episode with the asking rule drawn on top: best value so far, the 0.5 drop band under it, the 30-step windows with
no new best that set off a stall, the requests (as logged live) and who was in control.  numpy only, but needs
critic_values.py's output.
  python results/visualizations/scripts/fig_why_asked.py
Writes results/visualizations/figures/5_why_the_robot_asked.png.

The value is the critic from the checkpoint at the start of the step's 2,000-step block (as ask_retune.py), so it
approximates the value the live rule saw; the request intervals drawn are the logged ones.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from asking_rule import DROP, HOLD, PATIENCE, STALL, replay
from events import requests
from live_sessions import ENDED_WITH_T, FIGURES, PEOPLE, SUCCESS, TIME_LIMIT, load_all, put_down_point

CASES = (
    "request answered by a takeover,\nepisode succeeded",
    "request left alone,\nrobot recovered on its own",
    "request, then the person\nended the episode with T",
    "failed episode\nwith no request",
)


def pick_episodes(s, goal) -> list:
    """One episode per case: among the candidates from step 10,000 on (all steps if there are none), the one whose
    length is nearest the candidates' median. None when the session has no such episode."""
    r = requests(s, goal)
    episodes_with_request = set(r["episode"].tolist())
    candidates = [
        {e for e, a in zip(r["episode"], r["answer"]) if a == "takeover" and s.outcome[e] == SUCCESS},
        {e for e, t in zip(r["episode"], r["then"]) if t == "success, nobody touched"},
        {e for e in episodes_with_request if s.outcome[e] == ENDED_WITH_T},
        {e for e in range(len(s.first)) if s.outcome[e] in (ENDED_WITH_T, TIME_LIMIT) and e not in episodes_with_request
         and s.length[e] > 1},
    ]
    picks = []
    for c in candidates:
        c = np.array(sorted(c), int)
        late = c[s.first[c] >= 10000]
        c = late if len(late) else c
        if not len(c):
            picks.append(None)
            continue
        picks.append(int(c[np.argmin(np.abs(s.length[c] - np.median(s.length[c])))]))
    return picks


def spans(mask: np.ndarray):
    """(start, end) index pairs of the runs of True."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def draw_episode(ax, s, rule, e):
    sl = slice(s.first[e], s.end[e] + 1)
    t = np.arange(s.length[e]) / 20
    value, human, asked = s.value[sl], s.human[sl], s.asked[sl]
    robot_best = np.where(human, np.nan, rule.best[sl])
    for a, b in spans(asked & ~human):
        ax.axvspan(a / 20, b / 20, color=style.REQUEST, alpha=0.28, lw=0, zorder=0)
    for a, b in spans(human):
        ax.axvspan(a / 20, b / 20, color=style.ASKING, alpha=0.22, lw=0, zorder=0)
    ax.fill_between(t, robot_best - DROP, robot_best, color=style.INK_2, alpha=0.12, lw=0, zorder=1)
    ax.plot(t, robot_best, color=style.INK_2, lw=1.2, zorder=2)
    ax.plot(t, value, color=style.INK, lw=1.6, zorder=3)
    # Where the stall test fired: a bracket over the 30 steps without a new best.
    stalled = rule.stalled[sl] & ~human
    for a, _ in spans(stalled):
        y = np.nanmax(value) + 0.25
        ax.plot([(a - STALL) / 20, a / 20], [y, y], color=style.INK, lw=1.2, zorder=4)
        ax.plot([(a - STALL) / 20] * 2, [y - 0.12, y], color=style.INK, lw=1.2, zorder=4)
        ax.plot([a / 20] * 2, [y - 0.12, y], color=style.INK, lw=1.2, zorder=4)
    regressed = rule.regressed[sl] & ~human & ~np.r_[False, rule.regressed[sl][:-1]]
    ax.scatter(t[regressed], value[regressed], marker="v", s=42, color=style.INK, zorder=5, edgecolor=style.SURFACE, lw=0.6)
    ax.set_xlim(0, max(t[-1], 1))
    ax.grid(True, axis="y")
    ax.set_title(f"episode at step {s.first[e]:,}: {s.outcome[e]}, {s.length[e] / 20:.1f} s", fontsize=9, color=style.INK_2,
                 loc="left", fontweight="normal")


def main():
    style.setup()
    everyone = load_all(need_values=True)
    goal, _ = put_down_point(everyone)
    sessions = [s for s in everyone if s.spec.asking]
    fig, axes = plt.subplots(3, 4, figsize=(18, 10.5))
    agree = []
    for row, s in enumerate(sorted(sessions, key=lambda s: PEOPLE.index(s.spec.person))):
        rule = replay(s.value, s.human, s.new_ep)
        robot = ~s.human
        agree.append(f"{s.spec.person} {np.mean((rule.stalled | rule.regressed)[robot] == s.stuck[robot]):.0%}")
        for col, e in enumerate(pick_episodes(s, goal)):
            ax = axes[row, col]
            if e is None:
                ax.text(0.5, 0.5, "no such episode in this session", ha="center", va="center", transform=ax.transAxes, color=style.INK_2)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            draw_episode(ax, s, rule, e)
            if row == 2:
                ax.set_xlabel("time in the episode (s)")
        axes[row, 0].set_ylabel(f"{s.spec.person}\nrobot's critic value")
    for col, case in enumerate(CASES):
        axes[0, col].annotate(case, (0, 1.25), xycoords="axes fraction", fontsize=11, fontweight="semibold", color=style.INK, va="bottom")
    handles = [Line2D([], [], color=style.INK, lw=1.6, label="robot's critic value of its state"),
               Line2D([], [], color=style.INK_2, lw=1.2, label="best value so far (resets when control comes back)"),
               Patch(color=style.INK_2, alpha=0.12, label=f"within {DROP} of the best"),
               Line2D([], [], marker="v", ls="", color=style.INK, label=f"regression: {PATIENCE} steps more than {DROP} below the best"),
               Line2D([], [], color=style.INK, lw=1.2, label=f"stall: {STALL} steps with no new best"),
               Patch(color=style.REQUEST, alpha=0.28, label=f"request showing (logged; at least {HOLD} steps unless answered)"),
               Patch(color=style.ASKING, alpha=0.22, label="person in control")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(top=0.82, bottom=0.12, hspace=0.42, wspace=0.18)
    fig.suptitle("Why the robot asked: its own value of the state stopped rising (stall) or fell back (regression)",
                 x=0.01, y=0.99, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.95, "Typical episodes from step 10,000 on (the one with the median length in each case). The value comes from "
             "the checkpoint at the start of each 2,000-step block, so the replayed rule\nagrees with the live one on "
             f"{', '.join(agree)} of the robot's steps; the request bands are the logged ones. A success is worth 10.",
             ha="left", va="top", fontsize=10, color=style.INK_2)
    path = f"{FIGURES}/5_why_the_robot_asked.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
