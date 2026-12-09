"""Charts and the cropped GIF for the presentation.  python results/slides/make_charts.py
Reads results/slides/headline.csv (headline_table.py), value_phases.json (value_phases.py),
lift_interventions.json (lift_interventions.py), intervention_paths.json (intervention_paths.py) and a
visualization GIF; writes results/slides/figures/."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = "results/slides/figures"
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#111111", "#555555", "#E5E5E5"
ASK, NOASK, RLIF, RD = "#1F6FEB", "#9AA0A6", "#5F6368", "#2B2F33"
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 20, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 26,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 18,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})

rows = list(csv.DictReader(open("results/slides/headline.csv", encoding="utf-8")))


def get(person, task, method, key, seed="42"):
    for r in rows:
        if r["person"] == person and r["task"] == task and r["method"] == method and r["seed"] == seed:
            return float(r[key])
    return None


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=160, bbox_inches="tight")
    plt.close(fig)


people = ["william", "david", "ben"]
x3, w2 = np.arange(3), 0.38


def bar_labels(ax, bars, fmt, dy):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + dy, fmt.format(bar.get_height()), ha="center", va="bottom", fontsize=16)


def tidy(ax, title, ylabel):
    ax.set_title(title, pad=44 if "Lift)" in title and "Human" in title else 18); ax.set_ylabel(ylabel); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)


# 1. Successes per 1k human steps, asking vs no asking, every person and task
pairs = [("william", "Can"), ("david", "Can"), ("ben", "Can"), ("william", "Lift"), ("david", "Lift"), ("ben", "Lift")]
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(pairs))
bar_labels(ax, ax.bar(x - w2 / 2, [get(p, t, "no asking", "successes_per_1k_human_steps") for p, t in pairs], w2, color=NOASK, label="No asking"), "{:.0f}", 2)
bar_labels(ax, ax.bar(x + w2 / 2, [get(p, t, "asking", "successes_per_1k_human_steps") for p, t in pairs], w2, color=ASK, label="Asking"), "{:.0f}", 2)
ax.set_xticks(x, [f"{p.capitalize()}\n{t}" for p, t in pairs])
tidy(ax, "Successes per 1k human steps", "successes per 1k human steps"); ax.legend(frameon=False, loc="upper left")
save(fig, "1_efficiency.png")

# 2. Human steps per success on Lift, every method, each person
methods = [("No asking", "no asking", NOASK), ("Asking", "asking", ASK), ("RLIF*", "RLIF", RLIF), ("Reward-DAgger-style*", "Reward-DAgger-style", RD)]
fig, ax = plt.subplots(figsize=(10, 6))
w4 = 0.2
for j, (label, m, color) in enumerate(methods):
    bar_labels(ax, ax.bar(x3 + (j - 1.5) * w4, [get(p, "Lift", m, "human_steps_per_success") for p in people], w4, color=color, label=label), "{:.0f}", 0.8)
ax.set_xticks(x3, [p.capitalize() for p in people])
tidy(ax, "Human steps per success (Lift)", "lower is better"); ax.set_ylim(0, 72)
ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 0.99), fontsize=15, handlelength=1.2, columnspacing=1.2)
save(fig, "2_lift_methods.png")

# 3. Timing matters: Ben on Lift
vals = [get("ben", "Lift", m, "human_steps_per_success") for m in ("no asking", "random asking", "asking")]
fig, ax = plt.subplots(figsize=(6, 6))
bars = ax.bar(range(3), vals, 0.6, color=[NOASK, RLIF, ASK])
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=18, fontweight="bold")
ax.set_xticks(range(3), ["No asking", "Random\nasking", "Asking\nwhen stuck"])
tidy(ax, "Timing matters (Ben, Lift)", "human steps per success"); ax.set_ylim(0, 1.15 * max(vals))
save(fig, "3_timing.png")

# 4. Robot value around takeovers (Can, pooled over six sessions)
vp = json.load(open("results/slides/value_phases.json"))["pooled_median"]
fig, ax = plt.subplots(figsize=(7, 5.5))
for mode, color, label in (("no asking", NOASK, "No asking"), ("asking", ASK, "Asking")):
    y = [100 * vp[mode][k] for k in ("before", "during", "after")]
    ax.plot(range(3), y, "-o", color=color, lw=4, ms=12, label=label)
    for i, v in enumerate(y):
        dy = (2.2 if mode == "no asking" else -2.2) if i == 0 else 0
        ax.text(i + 0.08, v + dy, f"{v:.0f}", color=INK, fontsize=18, va="center", fontweight="bold")
ax.set_xticks(range(3), ["Before", "During", "After"]); ax.set_xlim(-0.3, 2.45); ax.set_ylim(20, 65)
tidy(ax, "Robot value around takeovers (Can)", "robot value (percentile)"); ax.legend(frameon=False, loc="upper left")
save(fig, "4_value_phases.png")

# 5. Takeovers that started while the robot's own value was in the top half of its recent values (Can)
fine = {"william": (38, 33), "david": (49, 33), "ben": (38, 31)}  # from the takeover-percentile check, Dec 9
fig, ax = plt.subplots(figsize=(8.5, 6))
bar_labels(ax, ax.bar(x3 - w2 / 2, [fine[p][0] for p in people], w2, color=NOASK, label="No asking"), "{:.0f}%", 1)
bar_labels(ax, ax.bar(x3 + w2 / 2, [fine[p][1] for p in people], w2, color=ASK, label="Asking"), "{:.0f}%", 1)
ax.set_xticks(x3, [p.capitalize() for p in people]); ax.set_ylim(0, 60)
tidy(ax, "Help at high-value moments (Can)", "% of takeovers"); ax.legend(frameon=False, loc="upper right")
save(fig, "5_help_when_fine.png")

# 6. Unfamiliar states (Can, pooled): distance to the nearest state the robot drove itself in the last 2k steps
fig, ax = plt.subplots(figsize=(7.5, 6))
xs = [0, 1.1, 2.8, 3.9]
vals = [vp["no asking"]["nov_robot"], vp["no asking"]["nov_takeover"], vp["asking"]["nov_robot"], vp["asking"]["nov_takeover"]]
bars = ax.bar(xs, vals, 0.8, color=["white", NOASK, "white", ASK], edgecolor=[INK, NOASK, INK, ASK], linewidth=2)
bar_labels(ax, bars, "{:.1f}", 0.05)
ax.set_xticks(xs, ["Robot's\nown steps", "Where help\nstarted", "Robot's\nown steps", "Where help\nstarted"], fontsize=17)
for cx, label in ((0.55, "No asking"), (3.35, "Asking")):
    ax.text(cx, -0.2, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=20, fontweight="bold")
tidy(ax, "Help starts in unfamiliar states (Can)", "distance to robot's past states (cm)")
save(fig, "6_unfamiliar.png")

# 7. Lift: takeovers per episode, and the robot alone at 10k steps
lift = {r["person"] + r["mode"]: r for r in json.load(open("results/slides/lift_interventions.json"))}
alone = {"william": (100, 100), "david": (93, 100), "ben": (83, 97)}  # no-person rollouts at 10k, 30 episodes each
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
ax = axes[0]
for dx, mode, color, label in ((-w2 / 2, "no asking", NOASK, "No asking"), (w2 / 2, "asking", ASK, "Asking")):
    bar_labels(ax, ax.bar(x3 + dx, [lift[p + mode]["takeovers"] / lift[p + mode]["episodes"] for p in people], w2, color=color, label=label), "{:.2f}", 0.02)
ax.set_xticks(x3, [p.capitalize() for p in people]); ax.set_ylim(0, 1.35)
tidy(ax, "Takeovers per episode", ""); ax.title.set_fontsize(22); ax.legend(frameon=False, loc="upper left", fontsize=15)
ax = axes[1]
for dx, i, color in ((-w2 / 2, 0, NOASK), (w2 / 2, 1, ASK)):
    bar_labels(ax, ax.bar(x3 + dx, [alone[p][i] for p in people], w2, color=color), "{:.0f}%", 1)
ax.set_xticks(x3, [p.capitalize() for p in people]); ax.set_ylim(0, 115)
tidy(ax, "Robot alone (10k steps)", ""); ax.title.set_fontsize(22)
fig.tight_layout()
save(fig, "7_lift_less_help.png")

# 8. Takeover paths on Can, side view: one thin line per takeover
paths = json.load(open("results/slides/intervention_paths.json"))
can_y = paths["can"][0]
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharex=True, sharey=True)
for col, p in enumerate(people):
    for row, (mode, color, label) in enumerate((("no asking", NOASK, "No asking"), ("asking", ASK, "Asking"))):
        ax = axes[row, col]; d = paths[f"{p}|{mode}"]
        ax.axvspan(0, 50, color="#F2F2F2", zorder=0)
        for path in d["paths"]:
            a = np.array(path)
            ax.plot(a[:, 0], a[:, 1], color=color, lw=1, alpha=0.3)
        ax.scatter([can_y], [0], s=260, facecolor="white", edgecolor=INK, linewidth=3, zorder=4)
        ax.text(0.97, 0.95, f"{d['median_length']:.0f} steps\n{d['share_to_bin_side']:.0%} to bin", transform=ax.transAxes, ha="right", va="top", fontsize=17, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        ax.set_xlim(-50, 45); ax.set_ylim(-6, 35); ax.grid(True, color=GRID); ax.set_axisbelow(True)
        if row == 0: ax.set_title(p.capitalize(), fontsize=24)
        if col == 0: ax.set_ylabel(f"{label}\nheight (cm)", fontsize=20)
        if row == 1: ax.set_xlabel("can  →  bin (cm)")
axes[0, 0].text(can_y + 4, -3.5, "can", fontsize=15)
axes[1, 0].text(3, -3.5, "bin side", fontsize=15, color=MUTED)
fig.suptitle("Takeover paths (Can, side view)", x=0.06, ha="left", fontsize=26, fontweight="bold"); fig.tight_layout()
save(fig, "8_takeover_paths.png")

# 9. Heatmaps (Can, side view, all three people): where the robot asked, and where people's hands were while in control
req = list(csv.DictReader(open("results/visualizations/data/requests.csv", encoding="utf-8")))
req_pts = np.array([[float(r["hand_y"]) * 100, (float(r["hand_z"]) - float(r["can_z"])) * 100] for r in req])
panels = [("Robot asked", req_pts, "Blues"),
          ("Help, no asking", np.concatenate([np.array(path) for p in people for path in paths[f"{p}|no asking"]["paths"]]), "Greys"),
          ("Help, asking", np.concatenate([np.array(path) for p in people for path in paths[f"{p}|asking"]["paths"]]), "Blues")]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), sharex=True, sharey=True)
for ax, (label, pts, cmap) in zip(axes, panels):
    h, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=[38, 16], range=[[-50, 45], [-6, 34]])
    ax.imshow(np.ma.masked_equal(100 * h.T / h.sum(), 0), origin="lower", extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap=cmap, vmin=0, vmax=4, aspect="auto")
    ax.scatter([can_y], [0], s=220, facecolor="white", edgecolor=INK, linewidth=3, zorder=4)
    ax.axvline(0, color=MUTED, lw=1.5, ls="--")
    ax.set_title(label, fontsize=22); ax.set_xlabel("can  →  bin (cm)")
axes[0].set_ylabel("height (cm)")
axes[0].text(can_y + 4, -4.5, "can", fontsize=15); axes[0].text(2, 31, "bin side", fontsize=15, color=MUTED, va="top")
fig.suptitle("Where help happened (Can)", x=0.06, ha="left", fontsize=26, fontweight="bold"); fig.tight_layout()
save(fig, "9_help_heatmap.png")


# GIF: crop the wordy header off the replay of an answered request
def crop_gif(src, dst, box):
    im = Image.open(src)
    frames, durations = [], []
    for i in range(im.n_frames):
        im.seek(i)
        frames.append(im.convert("RGB").crop(box).quantize(colors=255, method=Image.Quantize.MEDIANCUT))
        durations.append(im.info.get("duration", 100))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


crop_gif("results/visualizations/figures/11_replay_william_asking_request_answered.gif", f"{OUT}/gif_request_answered.gif", (0, 36, 628, 416))
print(sorted(os.listdir(OUT)))
