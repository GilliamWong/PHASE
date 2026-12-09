"""Figure 3: what kind of takeovers people made, no asking against asking, per person and pooled: by kind (counts,
and the human steps they cost), by task phase, and (asking) by whether a request was showing.  numpy only.
  python results/visualizations/scripts/fig_kinds.py
Writes results/visualizations/figures/3_takeover_kinds.png and 3_takeover_phase_and_request.png.
"""
import matplotlib.pyplot as plt
import numpy as np

import style
from events import KINDS, PHASES, takeovers
from live_sessions import FIGURES, PEOPLE, load_all, put_down_point

BAR = 0.38
GROUPS = PEOPLE + ("All three",)


def grouped_bars(ax, labels, no_asking, asking, fmt="{:,.0f}", label_size=8):
    """Horizontal bars, no asking above asking for each label, values at the bar tips."""
    y = np.arange(len(labels))
    top = max(max(no_asking), max(asking), 1)
    for values, offset, asking_mode in ((no_asking, -BAR / 2, False), (asking, BAR / 2, True)):
        ax.barh(y + offset, values, height=BAR - 0.04, color=style.mode_color(asking_mode), zorder=2)
        for yi, v in zip(y + offset, values):
            ax.text(v + top * 0.015, yi, fmt.format(v), va="center", ha="left", fontsize=label_size, color=style.INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)  # first label on top (not invert_yaxis: it toggles shared axes)
    ax.set_xlim(0, top * 1.22)
    ax.grid(True, axis="x", zorder=0)
    ax.spines["left"].set_visible(False)


def mode_legend(fig, y):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=style.NO_ASKING, label="no asking"), Patch(color=style.ASKING, label="asking")],
               loc="upper right", ncol=2, bbox_to_anchor=(0.99, y), fontsize=10)


def main():
    style.setup()
    sessions = load_all(need_values=True)
    goal, _ = put_down_point(sessions)
    table = {(s.spec.person, s.spec.asking): takeovers(s, goal) for s in sessions}

    def per_group(fn):
        """fn(takeover table) -> vector; per person and summed over people, for each mode."""
        out = {}
        for asking in (False, True):
            rows = [fn(table[(p, asking)]) for p in PEOPLE]
            out[asking] = rows + [np.sum(rows, axis=0)]
        return out

    # Kinds: counts and human steps.
    counts = per_group(lambda t: np.array([t["kind: " + k].sum() for k in KINDS]))
    steps = per_group(lambda t: np.array([t["length"][t["kind: " + k]].sum() for k in KINDS]))
    totals = per_group(lambda t: np.array([len(t["step"]), t["length"].sum()]))
    fig, axes = plt.subplots(2, 4, figsize=(17, 9.5), sharey=True)
    for g, name in enumerate(GROUPS):
        grouped_bars(axes[0, g], KINDS, counts[False][g], counts[True][g])
        grouped_bars(axes[1, g], KINDS, steps[False][g], steps[True][g], label_size=7.5)
        n0, n1 = totals[False][g], totals[True][g]
        axes[0, g].set_title(f"{name}\n{n0[0]} -> {n1[0]} takeovers", color=style.INK)
        axes[1, g].set_title(f"{name}\n{n0[1]:,} -> {n1[1]:,} human steps", color=style.INK)
        axes[0, g].set_xlabel("takeovers")
        axes[1, g].set_xlabel("human steps in those takeovers")
    fig.subplots_adjust(top=0.86, hspace=0.42, wspace=0.12)
    fig.suptitle("With asking, help shifted toward moments the robot flags (stalled, regression) and away from\n"
                 "early-episode takeovers, tipped-can rescues and unexplained ones", x=0.01, y=0.995, ha="left", fontsize=14,
                 fontweight="semibold")
    fig.text(0.01, 0.925, "Kind of each takeover, judged from the steps just before it (definitions in the README). A takeover can "
             "have several kinds, so bars add up to more than the total.", ha="left", va="top", fontsize=10, color=style.INK_2)
    mode_legend(fig, 0.93)
    path = f"{FIGURES}/3_takeover_kinds.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)

    # Task phase at the takeover, and (asking) whether a request was showing.
    phase_counts = per_group(lambda t: np.array([(t["phase"] == p).sum() for p in PHASES]))
    phase_steps = per_group(lambda t: np.array([t["length"][t["phase"] == p].sum() for p in PHASES]))
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.5), gridspec_kw=dict(height_ratios=[1, 1, 0.55]))
    for g, name in enumerate(GROUPS):
        grouped_bars(axes[0, g], PHASES, phase_counts[False][g], phase_counts[True][g])
        grouped_bars(axes[1, g], PHASES, phase_steps[False][g], phase_steps[True][g], label_size=7.5)
        axes[0, g].set_title(name, color=style.INK)
        axes[0, g].set_xlabel("takeovers")
        axes[1, g].set_xlabel("human steps in those takeovers")
        if g:
            axes[0, g].set_yticklabels([])
            axes[1, g].set_yticklabels([])
    # Asking only: was a request showing when the person took over?
    for g, name in enumerate(GROUPS):
        ax = axes[2, g]
        people = PEOPLE if g == 3 else (PEOPLE[g],)
        shown = sum(int(table[(p, True)]["request showing"].sum()) for p in people)
        total = sum(len(table[(p, True)]["step"]) for p in people)
        shown_steps = sum(int(table[(p, True)]["length"][table[(p, True)]["request showing"]].sum()) for p in people)
        total_steps = sum(int(table[(p, True)]["length"].sum()) for p in people)
        for row, (a, b) in enumerate(((shown, total), (shown_steps, total_steps))):
            ax.barh(row, a / b, height=0.4, color=style.ASKING, zorder=2)
            ax.barh(row, 1 - a / b, left=a / b + 0.006, height=0.4, color="#cce3fd", zorder=2)
            ax.text(0.012, row, f"{a / b:.0%}  ({a:,} of {b:,})", va="center", ha="left", fontsize=8.5, color="#ffffff")
        ax.set_yticks([0, 1], ["takeovers", "human steps"] if g == 0 else ["", ""])
        ax.set_ylim(1.5, -0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{name}, asking only", color=style.INK, fontsize=10)
    fig.subplots_adjust(top=0.87, hspace=0.55, wspace=0.12)
    fig.suptitle("Most help comes while the robot is still reaching for the can; with asking, 55% of takeovers answered a "
                 "showing request", x=0.01, y=0.995, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.95, "Task phase at each takeover's first step: reaching (hand more than 5 cm from the can), grasping (hand within "
             "5 cm, can not held), carrying (can held), placing (can within 10 cm of the put-down point).\nBottom row, asking sessions "
             "only: share of takeovers (and of their human steps) that began while a request was showing (dark); light = no request.",
             ha="left", va="top", fontsize=10, color=style.INK_2)
    mode_legend(fig, 0.995)
    path = f"{FIGURES}/3_takeover_phase_and_request.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
