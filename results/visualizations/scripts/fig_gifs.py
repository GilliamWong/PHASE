"""Figure 2: how takeover places (and, asking, request places) change over training, one frame per 2,000 steps with
older points fading; below, each session's human steps so far. One GIF per person.  numpy, matplotlib, Pillow.
  python results/visualizations/scripts/fig_gifs.py
Writes results/visualizations/figures/2_takeovers_over_training_<person>.gif.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

import style
from live_sessions import FIGURES, PEOPLE, STEPS, load_all, put_down_point

BLOCK = 2000
FADE = (1.0, 0.45, 0.22, 0.1)  # opacity by age in blocks; older points keep the last value
HOLD_FRAMES = 3  # the last frame is shown this many extra times


def opacity(block_of_point: np.ndarray, current: int) -> np.ndarray:
    age = current - block_of_point
    return np.where(age < len(FADE), np.take(FADE, np.minimum(age, len(FADE) - 1)), FADE[-1])


def make_gif(person, by, goal, rest):
    sessions = {asking: by[(person, asking)] for asking in (False, True)}
    fig = plt.figure(figsize=(12.5, 7.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], hspace=0.42, wspace=0.08, top=0.84, bottom=0.1, left=0.06, right=0.97)
    maps = {asking: fig.add_subplot(grid[0, int(asking)]) for asking in (False, True)}
    line_ax = fig.add_subplot(grid[1, :])
    for asking, ax in maps.items():
        s = sessions[asking]
        style.draw_scene(ax, "top", s.can_start, goal, rest, s.hand[0])
        order = "ran first" if s.spec.ran_first else "ran second"
        ax.set_title(f"{person}, {s.spec.mode} ({order})", color=style.INK, pad=17)
        ax.set_xlabel(style.VIEWS["top"]["xlabel"], fontsize=9)
    maps[False].set_ylabel(style.VIEWS["top"]["ylabel"])
    maps[True].set_yticklabels([])
    # Cumulative human steps.
    for asking, s in sessions.items():
        line_ax.plot(np.arange(STEPS) / 1000, np.cumsum(s.human), color=style.mode_color(asking), lw=2, alpha=0.18)
    line_ax.set_xlim(0, 30)
    top = max(int(s.human.sum()) for s in sessions.values())
    line_ax.set_ylim(0, top * 1.15)
    line_ax.set_xlabel("training step (thousands)")
    line_ax.set_ylabel("human steps so far")
    line_ax.grid(True, axis="y")
    progress = {asking: line_ax.plot([], [], color=style.mode_color(asking), lw=2)[0] for asking in (False, True)}
    so_far_text = line_ax.text(0, 1.04, "", transform=line_ax.transAxes, fontsize=10, color=style.INK, va="bottom")
    cursor = line_ax.axvline(0, color=style.AXIS, lw=1)
    fig.suptitle(f"{person}: where takeovers start as training goes on", x=0.01, y=0.985, ha="left", fontsize=14, fontweight="semibold")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=style.NO_ASKING, label="takeover start, no asking"),
                        Line2D([], [], marker="o", ls="", color=style.ASKING, label="takeover start, asking"),
                        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=style.REQUEST, markeredgewidth=1.6,
                               label="request start (asking)"),
                        *style.scene_legend_handles()[:3]],
               loc="upper left", ncol=6, fontsize=8.5, bbox_to_anchor=(0.005, 0.95))
    block_text = fig.text(0.97, 0.985, "", ha="right", va="top", fontsize=13, color=style.INK)
    stats = {asking: maps[asking].text(0, 1.015, "", transform=maps[asking].transAxes, fontsize=9, color=style.INK_2, va="bottom")
             for asking in (False, True)}
    drawn = []

    points = {}
    for asking, s in sessions.items():
        h, v = style.to_view(s.hand[s.takeover_start], "top", s.can_start)
        points[(asking, "takeover")] = (h, v, s.takeover_start // BLOCK)
        if asking:
            r = s.request_start
            h, v = style.to_view(s.hand[r], "top", s.can_start)
            points[(asking, "request")] = (h, v, r // BLOCK)
    n_blocks = STEPS // BLOCK

    def draw(frame):
        current = min(frame, n_blocks - 1)
        for artist in drawn:
            artist.remove()
        drawn.clear()
        lo, hi = current * BLOCK, (current + 1) * BLOCK
        for asking, s in sessions.items():
            ax = maps[asking]
            h, v, b = points[(asking, "takeover")]
            m = b <= current
            colors = np.array([to_rgba(style.mode_color(asking))] * int(m.sum()))
            if len(colors):
                colors[:, 3] = opacity(b[m], current)
            drawn.append(ax.scatter(h[m], v[m], s=np.where(b[m] == current, 46, 26), c=colors, edgecolor=style.SURFACE, lw=0.7, zorder=4))
            text = f"steps {lo:,}-{hi:,}: {int((b == current).sum())} takeovers, {int(s.human[lo:hi].sum()):,} human steps"
            if asking:
                h, v, b = points[(asking, "request")]
                m = b <= current
                colors = np.array([to_rgba(style.REQUEST)] * int(m.sum()))
                if len(colors):
                    colors[:, 3] = opacity(b[m], current)
                drawn.append(ax.scatter(h[m], v[m], s=np.where(b[m] == current, 60, 34), facecolor="none", edgecolor=colors, lw=1.5, zorder=4))
                text += f", {int((b == current).sum())} requests"
            stats[asking].set_text(text)
            so_far = np.cumsum(s.human[:hi])
            progress[asking].set_data(np.arange(hi) / 1000, so_far)
        cursor.set_xdata([hi / 1000, hi / 1000])
        so_far_text.set_text("human steps so far: " + ", ".join(
            f"{s.spec.mode} {int(s.human[:hi].sum()):,}" for s in sessions.values()) + " (faint: the rest of the session)")
        block_text.set_text(f"training steps {lo:,}-{hi:,}")
        return []

    anim = FuncAnimation(fig, draw, frames=n_blocks + HOLD_FRAMES, blit=False)
    path = f"{FIGURES}/2_takeovers_over_training_{person.lower()}.gif"
    anim.save(path, writer=PillowWriter(fps=1.2), dpi=80)
    plt.close(fig)
    print("wrote", path)


def main():
    style.setup()
    sessions = load_all()
    goal, rest = put_down_point(sessions)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    for person in PEOPLE:
        make_gif(person, by, goal, rest)


if __name__ == "__main__":
    main()
