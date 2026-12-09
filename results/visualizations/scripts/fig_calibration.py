"""Figure 6: how well-calibrated the requests were. Per asking session and per 10,000 steps: what followed each request;
the share of takeovers and of failed episodes that a request came before, with the same rule replayed on the
no-asking sessions for comparison; and how far ahead of a takeover its request came.  numpy only, but needs
critic_values.py's output (for the replay).
  python results/visualizations/scripts/fig_calibration.py
Writes results/visualizations/figures/6_request_calibration.png and data/calibration.txt.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import style
from asking_rule import replay
from events import ANSWER_WINDOW, requests
from live_sessions import DATA, ENDED_WITH_T, FIGURES, PEOPLE, TIME_LIMIT, load_all, put_down_point

PERIODS = ((0, 10000, "0-10k"), (10000, 20000, "10-20k"), (20000, 30000, "20-30k"), (0, 30000, "all"))
FOLLOWED = (  # what followed a request, and its colour: blue = the person helped, red = failure, grey = robot alone
    ("takeover", style.ASKING),
    ("success after a later takeover", "#9dc8f7"),
    ("ended with T", "#dc3c3d"),
    ("episode failed later", "#f1a3a3"),
    ("success, nobody touched", "#c2c2c2"),
    ("session ended", "#efefef"),
)
FOLLOWED_LABELS = {"takeover": f"takeover within {ANSWER_WINDOW} steps", "ended with T": f"ended with T within {ANSWER_WINDOW} steps"}


def coverage(s, asked):
    """Per takeover: was a request showing in the 40 steps up to and including its first step (inside its episode)?
    Per failed episode (T or time limit): did a request show at any step? Also how long before the end the first
    one came."""
    starts = s.takeover_start
    covered = np.array([asked[max(s.first[s.ep[t]], t - ANSWER_WINDOW):t + 1].any() for t in starts])
    failed = np.flatnonzero(np.isin(s.outcome, (ENDED_WITH_T, TIME_LIMIT)))
    flagged = np.array([asked[s.first[e]:s.end[e] + 1].any() for e in failed], bool)
    lead = np.array([s.end[e] - (s.first[e] + np.flatnonzero(asked[s.first[e]:s.end[e] + 1])[0]) for e in failed[flagged]])
    return starts, covered, failed, flagged, lead


def in_period(steps, lo, hi):
    return (steps >= lo) & (steps < hi)


def main():
    style.setup()
    sessions = load_all(need_values=True)
    goal, _ = put_down_point(sessions)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    lines = []
    fig, axes = plt.subplots(3, 4, figsize=(19, 11.5), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    for row, person in enumerate(PEOPLE):
        s = by[(person, True)]
        r = requests(s, goal)
        robot_steps = int((~s.human).sum())
        lines.append(f"== {person}, asking: {len(r['step'])} requests, {1000 * len(r['step']) / robot_steps:.1f} per 1,000 robot steps")

        # A: what followed each request, per period (100% bars, counts in the labels).
        ax = axes[row, 0]
        for k, (lo, hi, name) in enumerate(PERIODS):
            m = in_period(r["step"], lo, hi)
            left = 0.0
            parts = []
            for what, color in FOLLOWED:
                share = float(np.mean(r["then"][m] == what)) if m.any() else 0.0
                if share > 0:
                    ax.barh(k, share - 0.004, left=left, height=0.55, color=color, zorder=2)
                    if share >= 0.09:
                        ink = "#ffffff" if color in (style.ASKING, "#dc3c3d") else style.INK
                        ax.text(left + 0.008, k, f"{share:.0%}", va="center", ha="left", fontsize=8.5, color=ink, zorder=3)
                left += share
                parts.append(f"{what} {int((r['then'][m] == what).sum())}")
            ax.text(1.01, k, f"n={int(m.sum())}", va="center", ha="left", fontsize=9, color=style.INK_2)
            lines.append(f"  requests {name}: " + ", ".join(parts))
        ax.set_yticks(range(len(PERIODS)), [p[2] for p in PERIODS])
        ax.set_ylim(len(PERIODS) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(person, fontsize=12, color=style.INK, fontweight="semibold")

        # B and C: share of takeovers / failed episodes a request came before; asking logged, no asking replayed.
        for col, (what, key) in ((1, ("takeovers", "takeover")), (2, ("failed episodes", "failed"))):
            ax = axes[row, col]
            for asking in (False, True):
                ss = by[(person, asking)]
                asked = ss.asked if asking else replay(ss.value, ss.human, ss.new_ep).asked
                starts, covered, failed, flagged, lead = coverage(ss, asked)
                x = np.arange(len(PERIODS)) + (0.2 if asking else -0.2)
                shares, counts = [], []
                for lo, hi, name in PERIODS:
                    if key == "takeover":
                        m = in_period(starts, lo, hi)
                        hit = covered[m]
                    else:
                        m = in_period(ss.first[failed], lo, hi)
                        hit = flagged[m]
                    shares.append(hit.mean() if len(hit) else 0.0)
                    counts.append((int(hit.sum()), len(hit)))
                ax.bar(x, shares, width=0.38, color=style.mode_color(asking), zorder=2)
                for xi, sh, (a, b) in zip(x, shares, counts):
                    ax.text(xi, sh + 0.02, f"{a}/{b}", ha="center", va="bottom", fontsize=7.5, color=style.INK)
                source = "logged" if asking else "replayed"
                lines.append(f"  {what} with a request ({source}, {ss.spec.mode}): " +
                             ", ".join(f"{p[2]} {a}/{b}" for p, (a, b) in zip(PERIODS, counts)))
                if key == "failed" and len(lead):
                    lines.append(f"    first request before the end of a flagged failed episode ({ss.spec.mode}): median "
                                 f"{np.median(lead) / 20:.1f} s, 25-75% {np.percentile(lead, 25) / 20:.1f}-{np.percentile(lead, 75) / 20:.1f} s")
                if key == "takeover" and not asking:
                    rs = np.flatnonzero(asked & ~np.r_[False, asked[:-1]])
                    lines.append(f"    replayed requests in the no-asking session: {len(rs)}, "
                                 f"{1000 * len(rs) / int((~ss.human).sum()):.1f} per 1,000 robot steps")
            ax.set_xticks(range(len(PERIODS)), [p[2] for p in PERIODS])
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
            ax.grid(True, axis="y", zorder=0)

        # D: how far ahead of the takeover its request started.
        ax = axes[row, 3]
        t_lead = []
        for t in s.takeover_start:
            e0 = s.first[s.ep[t]]
            earlier = r["step"][(r["step"] <= t) & (r["step"] >= max(e0, t - 200))]
            if len(earlier) and s.asked[max(e0, t - ANSWER_WINDOW):t + 1].any():
                t_lead.append(t - earlier[-1])
        t_lead = np.array(t_lead)
        bins = np.arange(0, 101, 5)
        ax.hist(np.minimum(t_lead, 99), bins=bins, color=style.ASKING, rwidth=0.85, zorder=2)
        ax.axvline(np.median(t_lead), color=style.INK, lw=1.2, zorder=3)
        ax.text(0.97, 0.95, f"median {np.median(t_lead):.0f} steps ({np.median(t_lead) / 20:.1f} s)\nn = {len(t_lead)} takeovers",
                transform=ax.transAxes, fontsize=9, color=style.INK, va="top", ha="right")
        ax.set_xlim(0, 100)
        ax.set_ylabel("takeovers")
        ax.grid(True, axis="y", zorder=0)
        lines.append(f"  takeovers after a request: lead from the request's start, median {np.median(t_lead):.0f} steps, "
                     f"25-75% {np.percentile(t_lead, 25):.0f}-{np.percentile(t_lead, 75):.0f} (n={len(t_lead)})")
        if row == 2:
            ax.set_xlabel("steps from the request's start to the takeover")
            axes[row, 0].set_xlabel("share of requests")
    titles = ("What followed each request (asking)", "Takeovers with a request in the 2 s before",
              "Failed episodes (T or time limit) with a request", "How long after the request people took over")
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, color=style.INK)
    fig.legend(handles=[Patch(color=c, label=FOLLOWED_LABELS.get(w, w)) for w, c in FOLLOWED] +
               [Patch(color=style.ASKING, label="asking: logged requests"),
                Patch(color=style.NO_ASKING, label="no asking: the rule replayed on its critic")],
               loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(top=0.86, bottom=0.12, hspace=0.35, wspace=0.25)
    fig.suptitle("Requests came before 91-100% of failed episodes, but a quarter to a third of William's and David's requests "
                 "needed no help; Ben answered 83% with a takeover", x=0.01, y=0.99, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.955, "Asking sessions use the requests as logged live. For no asking, the same rule (stall 30, drop 0.5, "
             "hold 20) is replayed on the critic from each 2,000-step block's checkpoint: what it would have flagged, had the "
             "person seen it.\nA request counts for a takeover when it showed at any step in the 40 steps up to the takeover; "
             "for a failed episode when it showed at any step of it.", ha="left", va="top", fontsize=10, color=style.INK_2)
    path = f"{FIGURES}/6_request_calibration.png"
    fig.savefig(path)
    plt.close(fig)
    open(f"{DATA}/calibration.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main()
