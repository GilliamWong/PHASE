"""Figure 4: when and where the robot asked. Per person, a raster of every episode (one row each, one column per
step in the episode): robot control, human control, request showing, and how the episode ended; no asking beside
asking. And a map of where requests started, by how they were answered and by training time.  numpy only.
  python results/visualizations/scripts/fig_requests.py
Writes results/visualizations/figures/4_raster_<person>.png and 4_request_map.png.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from events import ANSWERS, requests
from live_sessions import ENDED_WITH_T, FIGURES, HORIZON, PEOPLE, SUCCESS, TIME_LIMIT, load_all, put_down_point

OUTCOME_COLORS = {ENDED_WITH_T: "#dc3c3d", TIME_LIMIT: "#666666"}  # failures only (a status colour, with a legend)


def raster(s) -> np.ndarray:
    """Episodes x steps: 0 no step, 1 robot control, 2 human control, 3 request showing (robot in control)."""
    img = np.zeros((len(s.first), HORIZON), int)
    code = np.where(s.human, 2, 1)
    if s.asked is not None:
        code = np.where(s.asked & ~s.human, 3, code)
    img[s.ep, s.step_in_ep] = code
    return img


def draw_raster(ax, s, title_lines):
    img = raster(s)
    cmap = ListedColormap([style.SURFACE, style.ROBOT, style.mode_color(s.spec.asking), style.REQUEST])
    ax.imshow(img, cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4), aspect="auto", interpolation="nearest",
              extent=(0, HORIZON, len(img) - 0.5, -0.5))
    # Outcome strip just right of the longest episode: failures only.
    for e, outcome in enumerate(s.outcome):
        if outcome in OUTCOME_COLORS:
            ax.add_patch(plt.Rectangle((HORIZON + 6, e - 0.5), 10, 1, color=OUTCOME_COLORS[outcome], lw=0, clip_on=False))
    ax.set_xlim(0, HORIZON + 18)
    ax.set_ylim(len(img) - 0.5, -0.5)
    ax.set_xticks([0, 100, 200, 300, 400], ["0", "5", "10", "15", "20"])
    ax.set_xlabel("time in the episode (s)")
    ticks = [int(np.searchsorted(s.first, k)) for k in range(0, 30001, 5000) if np.searchsorted(s.first, k) < len(s.first)]
    ax.set_yticks(ticks, [f"{s.first[e] / 1000:.0f}k" for e in ticks])
    ax.set_ylabel("episode, by training step at its start")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title_lines[0], color=style.INK, pad=31)
    ax.text(0, 1.012, title_lines[1], transform=ax.transAxes, fontsize=9, color=style.INK_2, va="bottom")


def touched_share(s, lo, hi):
    eps = np.flatnonzero((s.first >= lo) & (s.first < hi))
    touched = np.zeros(len(s.first), bool)
    touched[s.ep[s.human]] = True
    return touched[eps].mean()


RASTER_TITLES = {
    "William": "William: with asking, 86% of takeovers answer a request (aqua), and help fades out sooner",
    "David": "David: about the same total help, but with asking it came early and then stopped (14% of episodes touched "
             "after 20k steps, 38% without)",
    "Ben": "Ben: without asking he took control in the first second of 68 of 134 episodes; with asking, 25 of 116, "
           "and his takeovers were shorter",
}


def main():
    style.setup()
    sessions = load_all(need_values=True)
    goal, rest = put_down_point(sessions)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    for person in PEOPLE:
        fig, axes = plt.subplots(1, 2, figsize=(14, 9.2))
        for col, asking in enumerate((False, True)):
            s = by[(person, asking)]
            order = "ran first" if s.spec.ran_first else "ran second"
            n_out = {k: int((s.outcome == k).sum()) for k in (SUCCESS, ENDED_WITH_T, TIME_LIMIT)}
            line = (f"{len(s.first)} episodes: {n_out[SUCCESS]} succeeded, {n_out[ENDED_WITH_T]} ended with T, {n_out[TIME_LIMIT]} hit the "
                    f"time limit" + (f"; {len(s.request_start)} requests" if asking else "") +
                    f"\nepisodes the person touched: {touched_share(s, 0, 10000):.0%} / {touched_share(s, 10000, 20000):.0%} / "
                    f"{touched_share(s, 20000, 30000):.0%} in steps 0-10k / 10-20k / 20-30k")
            draw_raster(axes[col], s, (f"{person}, {s.spec.mode} ({order})", line))
        handles = [Patch(color=style.ROBOT, label="robot in control"), Patch(color=style.NO_ASKING, label="person in control (no asking)"),
                   Patch(color=style.ASKING, label="person in control (asking)"), Patch(color=style.REQUEST, label="request showing"),
                   Patch(color=OUTCOME_COLORS[ENDED_WITH_T], label="right strip: ended with T"),
                   Patch(color=OUTCOME_COLORS[TIME_LIMIT], label="hit the time limit (blank: success)")]
        fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.005))
        fig.subplots_adjust(top=0.87, bottom=0.1, wspace=0.22)
        fig.suptitle(RASTER_TITLES[person], x=0.01, y=0.985, ha="left", fontsize=14, fontweight="semibold")
        fig.text(0.01, 0.95, "One row per episode, oldest at the top; each row runs from the episode's first step to its end "
                 "(20 steps = 1 s). The last episode of each session is cut off at 30,000 steps.",
                 ha="left", va="top", fontsize=10, color=style.INK_2)
        path = f"{FIGURES}/4_raster_{person.lower()}.png"
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)

    # Where requests started: by answer, and by training step.
    answer_style = {
        "takeover": dict(marker="o", facecolor=style.ASKING, edgecolor=style.SURFACE, s=34, lw=0.8),
        "ended with T": dict(marker="X", facecolor=style.INK, edgecolor=style.SURFACE, s=46, lw=0.6),
        "left alone": dict(marker="o", facecolor="none", edgecolor="#8a8a8a", s=34, lw=1.1),
    }
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.4), sharex=True, sharey=True)
    for col, person in enumerate(PEOPLE):
        s = by[(person, True)]
        r = requests(s, goal)
        h, v = style.to_view(r["hand"], "top", s.can_start)
        for row in range(2):
            style.draw_scene(axes[row, col], "top", s.can_start, goal, rest, s.hand[0])
        for a in ANSWERS:
            m = r["answer"] == a
            axes[0, col].scatter(h[m], v[m], zorder=4, label=f"{a} ({int(m.sum())})", **answer_style[a])
        axes[0, col].legend(loc="lower right", fontsize=8.5, title="answered within 2 s by", title_fontsize=8.5)
        k = len(r["step"])
        axes[0, col].set_title(f"{person}: {k} requests", color=style.INK)
        sc = axes[1, col].scatter(h, v, c=r["step"] / 1000, cmap=style.RAMP[True], vmin=0, vmax=30, s=34, edgecolor=style.SURFACE,
                                  lw=0.6, zorder=4)
        axes[1, col].set_title(f"{person}: by training step", color=style.INK)
        axes[1, col].set_xlabel(style.VIEWS["top"]["xlabel"])
    for row in range(2):
        axes[row, 0].set_ylabel(style.VIEWS["top"]["ylabel"])
    fig.subplots_adjust(top=0.86, bottom=0.17, hspace=0.3, wspace=0.05)
    cax = fig.add_axes([0.35, 0.075, 0.3, 0.012])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("training step at the request (thousands)", color=style.INK_2)
    fig.legend(handles=style.scene_legend_handles()[:4], loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Requests come mostly at the can and on the way to it; Ben answered 83% with a takeover, William 51%, David 40%",
                 x=0.01, y=0.985, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.945, "Hand position when each request appeared, seen from above (asking sessions). Top: what followed within 40 "
             "steps (2 s). Bottom: the same requests coloured by when in training they came.", ha="left", va="top", fontsize=10,
             color=style.INK_2)
    path = f"{FIGURES}/4_request_map.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
