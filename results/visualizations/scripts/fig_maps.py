"""Figure 1: where takeovers started, as maps of the hand (gripper) position at each takeover's first step, no asking
beside asking for each person; seen from above and from the side.  numpy and matplotlib only.
  python results/visualizations/scripts/fig_maps.py
Writes results/visualizations/figures/1_takeover_map_top.png and 1_takeover_map_side.png.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

import style
from events import takeovers
from live_sessions import FIGURES, PEOPLE, load_all, put_down_point

HEX_CM = 3.0  # hexagon width


def hex_counts(ax, h, v, view, **kw):
    xlim, ylim = style.VIEWS[view]["xlim"], style.VIEWS[view]["ylim"]
    gridsize = (int((xlim[1] - xlim[0]) / HEX_CM), int((ylim[1] - ylim[0]) / HEX_CM / np.sqrt(3)))
    return ax.hexbin(h, v, gridsize=gridsize, extent=(*xlim, *ylim), mincnt=1, **kw)


def draw(view: str, sessions, table, goal, rest, title: str, subtitle: str, path: str):
    # One colour scale for every panel, up to the most takeovers that started in any one cell.
    scratch = plt.figure().add_subplot()
    vmax = max(int(hex_counts(scratch, *style.to_view(table[s.spec]["hand"], view, s.can_start), view).get_array().max())
               for s in sessions)
    plt.close(scratch.figure)
    norm = PowerNorm(0.5, vmin=1, vmax=vmax)  # square-root scale, so single takeovers stay visible

    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.6 if view == "top" else 8.6), sharex=True, sharey=True)
    images = {}
    for s in sessions:
        row, col = PEOPLE.index(s.spec.person), int(s.spec.asking)
        ax = axes[row, col]
        t = table[s.spec]
        style.draw_scene(ax, view, s.can_start, goal, rest, s.hand[0], style.robot_routes(s))
        h, v = style.to_view(t["hand"], view, s.can_start)
        images[s.spec.asking] = hex_counts(ax, h, v, view, cmap=style.RAMP[s.spec.asking], norm=norm, linewidths=0.4,
                                           edgecolors=style.SURFACE, zorder=3)
        order = "ran first" if s.spec.ran_first else "ran second"
        ax.set_title(f"{s.spec.person}, {s.spec.mode} ({order})", color=style.INK, pad=17)
        before_lift = 1 - s.lifted[t["step"]].mean()
        ax.text(0, 1.015, f"{len(t['step'])} takeovers, {int(s.human.sum()):,} human steps; {before_lift:.0%} before the can was lifted",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=9, color=style.INK_2)
        if row == 2:
            ax.set_xlabel(style.VIEWS[view]["xlabel"])
        if col == 0:
            ax.set_ylabel(style.VIEWS[view]["ylabel"])
    fig.subplots_adjust(top=0.875, bottom=0.17, hspace=0.42, wspace=0.05)
    ticks = [t for t in (1, 2, 5, 10, 20, 30, 50) if t <= vmax]
    for asking in (False, True):
        cax = fig.add_axes([0.14 + 0.41 * asking, 0.085, 0.3, 0.011])
        cb = fig.colorbar(images[asking], cax=cax, orientation="horizontal", ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.xaxis.set_label_position("top")
        cb.set_label(f"{'asking' if asking else 'no asking'}: takeovers starting in a {HEX_CM:.0f}-cm cell", color=style.INK_2)
    fig.legend(handles=style.scene_legend_handles(), loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.95, subtitle, ha="left", va="top", fontsize=10, color=style.INK_2)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    style.setup()
    sessions = load_all(need_values=True)
    goal, rest = put_down_point(sessions)
    table = {s.spec: takeovers(s, goal) for s in sessions}
    draw("top", sessions, table, goal, rest,
         "Help starts mostly around the can, before the lift, in both modes",
         "Hand position at the first step of each takeover, seen from above. Ben's no-asking session adds a cluster at the hand's "
         "start:\n45 takeovers before the robot had moved (15 with asking). William's asking takeovers start in the same places, "
         "but take half the human steps.",
         f"{FIGURES}/1_takeover_map_top.png")
    draw("side", sessions, table, goal, rest,
         "From the side: most takeovers start over the can, on the way down to it, before the lift (75-86% per session)",
         "Hand position at the first step of each takeover; height is measured from the can's centre at the start "
         "(the hand starts 16 cm above it).",
         f"{FIGURES}/1_takeover_map_side.png")


if __name__ == "__main__":
    main()
