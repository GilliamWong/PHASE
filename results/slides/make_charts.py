"""Minimal charts and cropped GIFs for the presentation.  python results/slides/make_charts.py
Reads results/slides/headline.csv (headline_table.py) and value_phases.json (value_phases.py), and the
visualization GIFs; writes results/slides/figures/."""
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
ASK, NOASK, OTHER, LIGHT = "#1F6FEB", "#9AA0A6", "#4D4D4D", "#C9CCD1"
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


# 1. Successes per 1k human steps, asking vs no asking, every person and task
pairs = [("william", "Can"), ("david", "Can"), ("ben", "Can"), ("william", "Lift"), ("david", "Lift"), ("ben", "Lift")]
labels = [f"{p.capitalize()}\n{t}" for p, t in pairs]
no = [get(p, t, "no asking", "successes_per_1k_human_steps") for p, t in pairs]
yes = [get(p, t, "asking", "successes_per_1k_human_steps") for p, t in pairs]
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(pairs)); w = 0.38
b1 = ax.bar(x - w / 2, no, w, color=NOASK, label="No asking")
b2 = ax.bar(x + w / 2, yes, w, color=ASK, label="Asking")
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=16)
ax.set_xticks(x, labels); ax.set_ylabel("successes per 1k human steps"); ax.set_title("Efficiency")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
save(fig, "1_efficiency.png")

# 2. Human steps per success on Lift: all four methods, three people
methods = [("No asking", "no asking", NOASK), ("Asking", "asking", ASK), ("RLIF*", "RLIF", OTHER), ("Reward-DAgger\nstyle*", "Reward-DAgger-style", LIGHT)]
people = ["william", "david", "ben"]
fig, ax = plt.subplots(figsize=(11, 6))
for i, (label, m, color) in enumerate(methods):
    vals = [get(p, "Lift", m, "human_steps_per_success") for p in people]
    ax.bar(i, np.mean(vals), 0.6, color=color)
    ax.scatter([i] * 3, vals, color=INK, s=40, zorder=3)
    ax.text(i, np.mean(vals) + 2, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=18, fontweight="bold")
ax.set_xticks(range(len(methods)), [m[0] for m in methods])
ax.set_ylabel("human steps per success (lower is better)"); ax.set_title("Human cost on Lift")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "2_lift_methods.png")

# 3. Timing matters: Ben on Lift
vals = [get("ben", "Lift", m, "human_steps_per_success") for m in ("no asking", "random asking", "asking")]
fig, ax = plt.subplots(figsize=(7, 6))
bars = ax.bar(range(3), vals, 0.6, color=[NOASK, LIGHT, ASK])
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=18, fontweight="bold")
ax.set_xticks(range(3), ["No asking", "Random\nasking", "Asking\nwhen stuck"])
ax.set_ylabel("human steps per success"); ax.set_title("Timing matters")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "3_timing.png")

# 4. Robot value around interventions (Can, pooled)
vp = json.load(open("results/slides/value_phases.json"))["pooled_median"]
fig, ax = plt.subplots(figsize=(9, 6))
for mode, color, label in (("no asking", NOASK, "No asking"), ("asking", ASK, "Asking")):
    y = [100 * vp[mode][k] for k in ("before", "during", "after")]
    ax.plot(range(3), y, "-o", color=color, lw=4, ms=12, label=label)
    for i, v in enumerate(y):
        dy = (2.2 if mode == "no asking" else -2.2) if i == 0 else 0
        ax.text(i + 0.08, v + dy, f"{v:.0f}", color=color, fontsize=18, va="center", fontweight="bold")
ax.set_xticks(range(3), ["Before", "During", "After"])
ax.set_xlim(-0.3, 2.45); ax.set_ylim(20, 65)
ax.set_ylabel("robot value (percentile)"); ax.set_title("Robot value around interventions")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
save(fig, "4_value_phases.png")

# 5. Help while the robot was fine (Can): share of takeovers starting in the top half of the robot's own value
fine = {"william": (38, 33), "david": (49, 33), "ben": (38, 31)}  # from the takeover-percentile check, Dec 9
fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(3); w = 0.38
b1 = ax.bar(x - w / 2, [fine[p][0] for p in people], w, color=NOASK, label="No asking")
b2 = ax.bar(x + w / 2, [fine[p][1] for p in people], w, color=ASK, label="Asking")
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=16)
ax.set_xticks(x, [p.capitalize() for p in people]); ax.set_ylim(0, 60)
ax.set_ylabel("takeovers (%)"); ax.set_title("Help while robot was fine")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper right")
save(fig, "5_help_when_fine.png")

# 6. Help lands in unfamiliar states (Can, pooled): distance to the nearest state the robot visited in the last 2k steps
fig, ax = plt.subplots(figsize=(9, 6))
xs = [0, 1, 2.6, 3.6]
vals = [vp["no asking"]["nov_robot"], vp["no asking"]["nov_takeover"], vp["asking"]["nov_robot"], vp["asking"]["nov_takeover"]]
bars = ax.bar(xs, vals, 0.8, color=[LIGHT, NOASK, LIGHT, ASK])
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=16)
ax.set_xticks(xs, ["Robot\nsteps", "Takeover\nstarts", "Robot\nsteps", "Takeover\nstarts"])
for cx, label in ((0.5, "No asking"), (3.1, "Asking")):
    ax.text(cx, -0.28, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=20, fontweight="bold")
ax.set_ylabel("cm to nearest familiar state"); ax.set_title("Unfamiliar states")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "6_unfamiliar.png")


# GIFs: crop the wordy header off the existing ones
def crop_gif(src, dst, box):
    im = Image.open(src)
    frames, durations = [], []
    for i in range(im.n_frames):
        im.seek(i)
        frames.append(im.convert("RGB").crop(box).quantize(colors=255, method=Image.Quantize.MEDIANCUT))
        durations.append(im.info.get("duration", 100))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)


crop_gif("results/visualizations/figures/11_replay_william_asking_request_answered.gif", f"{OUT}/gif_request_answered.gif", (0, 36, 628, 446))
crop_gif("results/visualizations/figures/13_matched_handed_back_robot_finished_william.gif", f"{OUT}/gif_matched_takeover.gif", (0, 85, 900, 595))
print(sorted(os.listdir(OUT)))

# 7. Lift: less help, same robot (takeovers per episode; robot alone at 10k in the labels)
lift = {r["person"] + r["mode"]: r for r in json.load(open("results/slides/lift_interventions.json"))}
alone = {"william": (100, 100), "david": (93, 100), "ben": (83, 97)}  # no-person rollouts at 10k, 30 episodes each
fig, ax = plt.subplots(figsize=(9, 6))
x = np.arange(3); w = 0.38
b1 = ax.bar(x - w / 2, [lift[p + "no asking"]["takeovers"] / lift[p + "no asking"]["episodes"] for p in people], w, color=NOASK, label="No asking")
b2 = ax.bar(x + w / 2, [lift[p + "asking"]["takeovers"] / lift[p + "asking"]["episodes"] for p in people], w, color=ASK, label="Asking")
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=16)
ax.set_xticks(x, [f"{p.capitalize()}\nalone: {alone[p][0]}% → {alone[p][1]}%" for p in people])
ax.set_ylabel("takeovers per episode"); ax.set_title("Lift: less help, same robot")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
save(fig, "7_lift_less_help.png")
