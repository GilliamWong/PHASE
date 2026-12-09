"""Figure 7: a competence map by task phase. Per session and per 5,000 steps: how many takeovers (and, asking, requests)
started in each phase, with the success rate of the block's episodes on top.  numpy only.
  python results/visualizations/scripts/fig_competence.py
Writes results/visualizations/figures/7_competence_map.png and data/competence.txt.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

import style
from events import PHASES, requests, takeovers
from live_sessions import DATA, FIGURES, PEOPLE, STEPS, SUCCESS, load_all, put_down_point

BLOCK = 5000
REQUEST_RAMP = LinearSegmentedColormap.from_list("request", ["#d5f4ec", "#7fdcc6", "#00b894", "#008a6e", "#005443"])


def block_success(s):
    """Per block: share of its episodes (by start step) that succeeded, and that succeeded with no human step."""
    touched = np.zeros(len(s.first), bool)
    touched[s.ep[s.human]] = True
    ok = s.outcome == SUCCESS
    out = []
    for lo in range(0, STEPS, BLOCK):
        e = (s.first >= lo) & (s.first < lo + BLOCK)
        out.append((ok[e].mean(), (ok & ~touched)[e].mean(), int(e.sum())))
    return out


def phase_grid(steps, phases):
    grid = np.zeros((len(PHASES), STEPS // BLOCK), int)
    for p, b in zip(phases, steps // BLOCK):
        grid[PHASES.index(p), b] += 1
    return grid


def main():
    style.setup()
    sessions = load_all(need_values=True)
    goal, _ = put_down_point(sessions)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    panels, lines = {}, []
    for person in PEOPLE:
        for asking in (False, True):
            s = by[(person, asking)]
            t = takeovers(s, goal)
            panels[(person, asking, "takeovers")] = (phase_grid(t["step"], t["phase"]), block_success(s))
            if asking:
                r = requests(s, goal)
                panels[(person, asking, "requests")] = (phase_grid(r["step"], r["phase"]), block_success(s))
    vmax = max(g.max() for g, _ in panels.values())
    norm = PowerNorm(0.5, vmin=0, vmax=vmax)
    fig, axes = plt.subplots(3, 3, figsize=(17, 10.5))
    columns = ((False, "takeovers", "No asking: takeovers"), (True, "takeovers", "Asking: takeovers"), (True, "requests", "Asking: requests"))
    for row, person in enumerate(PEOPLE):
        for col, (asking, what, title) in enumerate(columns):
            ax = axes[row, col]
            grid, success = panels[(person, asking, what)]
            cmap = REQUEST_RAMP if what == "requests" else style.RAMP[asking]
            ax.imshow(np.ma.masked_equal(grid, 0), cmap=cmap, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(grid):
                if v:
                    ink = "#ffffff" if norm(v) > 0.55 else style.INK
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color=ink)
            ax.set_xticks(range(grid.shape[1]), [f"{k * 5}-{k * 5 + 5}k" for k in range(grid.shape[1])], fontsize=8.5)
            ax.set_yticks(range(len(PHASES)), PHASES if col == 0 else [""] * len(PHASES))
            top = ax.secondary_xaxis("top")
            top.set_xticks(range(grid.shape[1]), [f"{a:.0%} ({u:.0%})" for a, u, _ in success], fontsize=8.5, color=style.INK)
            top.tick_params(length=0)
            top.spines["top"].set_visible(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
            ax.set_yticks(np.arange(-0.5, len(PHASES)), minor=True)
            ax.grid(True, which="minor", color=style.SURFACE, lw=2)
            ax.tick_params(which="minor", length=0)
            name = f"{person}, {title.lower()}"
            ax.set_title(name, color=style.INK, pad=22)
            lines.append(f"{name}: total {int(grid.sum())}; by phase " + ", ".join(f"{p} {int(grid[i].sum())}" for i, p in enumerate(PHASES))
                         + "; per 5k block " + " ".join(str(int(c)) for c in grid.sum(0))
                         + "; success (untouched) per block " + " ".join(f"{a:.0%}({u:.0%})" for a, u, _ in success))
    fig.subplots_adjust(top=0.86, bottom=0.05, hspace=0.55, wspace=0.08)
    fig.suptitle("Reaching draws the most help everywhere; William's and David's help fades out by 20-30k steps, while Ben "
                 "kept helping in every phase to the end", x=0.01, y=0.99, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.955, "Cells: takeovers (or requests) starting in each task phase per 5,000 steps (empty = none). Numbers above "
             "each column: success rate of the episodes that started in that block, and in brackets the share that succeeded "
             "with no takeover.\nPhases: reaching (hand more than 5 cm from the can), grasping (within 5 cm, can not held), "
             "carrying (can held), placing (can within 10 cm of the put-down point).", ha="left", va="top", fontsize=10,
             color=style.INK_2)
    path = f"{FIGURES}/7_competence_map.png"
    fig.savefig(path)
    plt.close(fig)
    open(f"{DATA}/competence.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main()
