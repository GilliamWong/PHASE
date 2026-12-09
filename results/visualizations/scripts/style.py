"""Colours and chart styling shared by every figure, and the drawing of the task's layout on a map.

Colours (dataviz skill reference palette; blue, orange and aqua validated together for colour-vision deficiency):
asking is blue and no asking orange in every figure; a request showing is aqua; robot control is a light grey.
Lift's RLIF session is magenta and its Reward-DAgger-style session violet.
"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ASKING, NO_ASKING, REQUEST = "#257de0", "#f47230", "#00b894"
# Lift's other two methods (each drawn in its own panel; violet and aqua validated together, RLIF has no requests).
RLIF_COLOR, REWARD_DAGGER_COLOR = "#ee7fac", "#6a4ce2"
METHOD_COLORS = {"no asking": NO_ASKING, "asking": ASKING, "RLIF": RLIF_COLOR, "Reward-DAgger-style": REWARD_DAGGER_COLOR}
ROBOT = "#e7e7e7"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SURFACE = "#ffffff"


def mode_color(asking: bool) -> str:
    return ASKING if asking else NO_ASKING


# Sequential ramps (one hue, light to dark) for counts in each mode's own maps.
RAMP = {
    True: LinearSegmentedColormap.from_list("asking", ["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"]),
    False: LinearSegmentedColormap.from_list("no_asking", ["#fde3d4", "#f9ae86", "#f47230", "#c4521a", "#7f3208"]),
}


def setup():
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # Segoe UI is used; the fallback's weights are not
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "text.color": INK,
    })


def suptitle(fig, title: str, subtitle: str = ""):
    """A takeaway title, and a smaller secondary line under it."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="semibold", color=INK)
    if subtitle:
        fig.text(0.01, 0.995, subtitle, ha="left", va="top", fontsize=10, color=INK_2, transform=fig.transFigure)


# Map views: (horizontal, vertical) world axes, in cm. y runs from the can's start to the bin.
VIEWS = {
    "top": dict(axes=(1, 0), xlabel="y (cm), from the can's start toward the bin", ylabel="x (cm)", xlim=(-52, 48),
                ylim=(-20, 36)),
    "side": dict(axes=(1, 2), xlabel="y (cm), from the can's start toward the bin", ylabel="height (cm)", xlim=(-52, 48),
                 ylim=(-6, 40)),
}


def to_view(points: np.ndarray, view: str, can_start: np.ndarray) -> tuple:
    """World points (metres) as the view's horizontal and vertical coordinates in cm; heights are measured from the
    can's starting centre."""
    h, v = VIEWS[view]["axes"]
    origin = np.zeros(3)
    origin[2] = can_start[2]
    p = (np.atleast_2d(points) - origin) * 100
    return p[:, h], p[:, v]


def draw_scene(ax, view: str, can_start, goal, rest, hand_start, routes=()):
    """The task's layout: the robot's own routes (faint grey), where successful cans came to rest (grey dots), the
    hand's start (triangle), the can's start (circle) and the put-down point (star)."""
    for route in routes:
        ax.plot(*to_view(route, view, can_start), color="#b0b0b0", lw=0.8, alpha=0.5, zorder=1)
    ax.scatter(*to_view(rest, view, can_start), s=4, color="#9c9c9c", alpha=0.35, lw=0, zorder=1)
    ax.scatter(*to_view(can_start, view, can_start), s=110, marker="o", facecolor="none", edgecolor=INK, lw=1.6, zorder=5)
    ax.scatter(*to_view(goal, view, can_start), s=170, marker="*", facecolor=INK, edgecolor=SURFACE, lw=1.0, zorder=5)
    ax.scatter(*to_view(hand_start, view, can_start), s=80, marker="^", facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
    v = VIEWS[view]
    ax.set_xlim(*v["xlim"])
    ax.set_ylim(*v["ylim"])
    ax.set_aspect("equal")
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)


def scene_legend_handles():
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], marker="^", ls="", markerfacecolor="none", markeredgecolor=INK, markersize=8, label="hand start"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=INK, markersize=9, label="can start"),
        Line2D([], [], marker="*", ls="", color=INK, markersize=12, label="put-down point"),
        Line2D([], [], marker="o", ls="", color="#9c9c9c", markersize=4, label="where successful cans came to rest"),
        Line2D([], [], color="#b0b0b0", lw=1, label="robot's own successful hand paths (after 20k steps)"),
    ]


def robot_routes(s, count: int = 12) -> list:
    """Hand paths of the session's last successful episodes the person never touched (from step 20,000)."""
    from live_sessions import SUCCESS
    touched = np.zeros(len(s.first), bool)
    touched[s.ep[s.human]] = True
    picks = [e for e in range(len(s.first)) if s.first[e] >= 20000 and s.outcome[e] == SUCCESS and not touched[e]]
    return [s.hand[s.first[e]:s.end[e] + 1] for e in picks[-count:]]
