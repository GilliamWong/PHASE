"""Charts and the cropped GIF for the presentation.  python results/slides/make_charts.py
Reads results/slides/headline.csv (headline_table.py), value_phases.json (value_phases.py),
lift_interventions.json (lift_interventions.py), takeover_summary.json (takeover_summary.py) and a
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


people = ["william", "david", "ben"]  # used only to look data up; charts show averages over the three interveners
w2 = 0.38


def mean_se(vals):
    v = np.asarray(vals, dtype=float)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def err_bars(ax, xs, vals_per_bar, width, color, fmt, label=None, dy=0.0):
    """Bars at the mean over interveners with +-1 standard error, the mean written above the error bar."""
    stats = [mean_se(v) for v in vals_per_bar]
    m = [s[0] for s in stats]; se = [s[1] for s in stats]
    ax.bar(xs, m, width, yerr=se, color=color, label=label, capsize=6, error_kw=dict(ecolor=INK, lw=1.6, capthick=1.6))
    for x, mm, ss in zip(xs, m, se):
        ax.text(x, mm + ss + dy, fmt.format(mm), ha="center", va="bottom", fontsize=16)
    return m


def tidy(ax, title, ylabel):
    ax.set_title(title); ax.set_ylabel(ylabel); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)


def rate(person, task, method):
    return get(person, task, method, "successes_per_1k_human_steps")


# 1. Gain from asking: each intervener's ratio (asking / no asking of successes per 1k human steps), geometric mean +- s.e.
def geo_bar(ax, x, ratios, color):
    logs = np.log(ratios)
    m, se = logs.mean(), (logs.std(ddof=1) / np.sqrt(len(logs)) if len(logs) > 1 else 0.0)
    ax.bar(x, np.exp(m), 0.6, color=color, yerr=[[np.exp(m) - np.exp(m - se)], [np.exp(m + se) - np.exp(m)]] if se else None,
           capsize=6, error_kw=dict(ecolor=INK, lw=1.6, capthick=1.6))
    ax.text(x, np.exp(m + se) + 0.04, f"×{np.exp(m):.2g}", ha="center", va="bottom", fontsize=17, fontweight="bold")


def no_change(ax, right, label=" no asking"):
    ax.axhline(1, color=INK, lw=1.5, ls="--")
    ax.text(right, 1.0, label, ha="left", va="center", fontsize=14, color=MUTED)


fig, ax = plt.subplots(figsize=(7, 5.6))
groups = [("Can", [("Can", p) for p in people]), ("Lift", [("Lift", p) for p in people]), ("Both", [(t, p) for t in ("Can", "Lift") for p in people])]
for i, (label, items) in enumerate(groups):
    geo_bar(ax, i, [rate(p, t, "asking") / rate(p, t, "no asking") for t, p in items], ASK)
no_change(ax, 2.35)
ax.set_xticks(range(3), [g[0] for g in groups]); ax.set_ylim(0, 2.6)
tidy(ax, "Gain from asking", "asking ÷ no asking")
save(fig, "1_efficiency.png")

# 2. Methods relative to the same intervener's no asking (successes per 1k human steps), geometric mean +- s.e.
# No asking is the BC + RL baseline (RLPD plus cloning every human step), shown as its own bar at x1.
# All three interveners ran every Lift method; on Can all three ran no asking and asking, but only intervener 1
# (william) ran RLIF and Reward-DAgger-style, and Can RLIF used penalty 10 (see results/BASELINES.md).
methods = [("BC + RL" + chr(10) + "(no asking)", "no asking", NOASK), ("Asking", "asking", ASK), ("RLIF*", "RLIF", RLIF),
           ("Reward-" + chr(10) + "DAgger*", "Reward-DAgger-style", RD)]
can_runs = {"no asking": (people, "no asking"), "asking": (people, "asking"), "RLIF": (["william"], "RLIF, penalty 10"), "Reward-DAgger-style": (["william"], "Reward-DAgger-style")}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True)
for i, (label, m, color) in enumerate(methods):
    geo_bar(axes[0], i, [rate(p, "Lift", m) / rate(p, "Lift", "no asking") for p in people], color)
    runners, can_method = can_runs[m]
    can_ratios = [rate(p, "Can", can_method) / rate(p, "Can", "no asking") for p in runners]
    geo_bar(axes[1], i, can_ratios, color)
    if len(can_ratios) == 1:
        axes[1].text(i, can_ratios[0] + 0.3, "1 intervener", ha="center", va="bottom", fontsize=13, color=MUTED)
for ax, title in zip(axes, ("Lift", "Can")):
    no_change(ax, 3.35, ""); ax.set_xticks(range(4), [m[0] for m in methods], fontsize=16); ax.set_ylim(0, 3.0)
    tidy(ax, title, "÷ BC + RL" if ax is axes[0] else ""); ax.title.set_fontsize(22)
fig.tight_layout(); save(fig, "2_methods.png")

# Backup: every intervener separately (anonymized), successes per 1k human steps
labels = {"william": "Intervener 1", "david": "Intervener 2", "ben": "Intervener 3"}
pairs = [(p, t) for t in ("Can", "Lift") for p in people]
fig, ax = plt.subplots(figsize=(11, 5.6))
x = np.arange(len(pairs))
for dx, method, color, label in ((-w2 / 2, "no asking", NOASK, "No asking"), (w2 / 2, "asking", ASK, "Asking")):
    vals = [rate(p, t, method) for p, t in pairs]
    ax.bar(x + dx, vals, w2, color=color, label=label)
    for xx, v in zip(x + dx, vals):
        ax.text(xx, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=15)
ax.set_xticks(x, [f"{labels[p].replace('Intervener ', '#')}\n{t}" for p, t in pairs])
tidy(ax, "Each intervener", "successes per 1k human steps"); ax.legend(frameon=False, loc="upper left")
save(fig, "10_per_intervener.png")

fig, ax = plt.subplots(figsize=(11, 5.6))
w4 = 0.2
for j, (label, m, color) in enumerate([("No asking", "no asking", NOASK)] + [(l.replace(chr(10), " ").replace("- ", "-"), m, c) for l, m, c in methods]):
    vals = [rate(p, "Lift", m) for p in people]
    ax.bar(np.arange(3) + (j - 1.5) * w4, vals, w4, color=color, label=label)
    for xx, v in zip(np.arange(3) + (j - 1.5) * w4, vals):
        ax.text(xx, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=14)
ax.set_xticks(np.arange(3), [labels[p].replace("Intervener ", "#") for p in people])
tidy(ax, "Each intervener, Lift", "successes per 1k human steps"); ax.legend(frameon=False, loc="upper right", fontsize=15)
save(fig, "11_methods_per_intervener.png")

# 3. Timing matters: one intervener on Lift, requests replayed at fixed times vs asked when stuck
vals = [rate("ben", "Lift", m) for m in ("no asking", "random asking", "asking")]
fig, ax = plt.subplots(figsize=(6, 6))
bars = ax.bar(range(3), vals, 0.6, color=[NOASK, RLIF, ASK])
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=18, fontweight="bold")
ax.set_xticks(range(3), ["No asking", "Random\nasking", "Asking\nwhen stuck"])
tidy(ax, "Timing (1 intervener, Lift)", "successes per 1k human steps"); ax.set_ylim(0, 1.15 * max(vals))
save(fig, "3_timing.png")

# 4. Robot Q value around takeovers (Can): percentile before, during and after, mean +- s.e. over 3 interveners
per = json.load(open("results/slides/value_phases.json"))["per_session"]
sess = lambda mode, key: [r[key] for r in per if r["mode"] == mode]
fig, ax = plt.subplots(figsize=(7, 5.5))
for mode, color, label, off in (("no asking", NOASK, "No asking", -0.04), ("asking", ASK, "Asking", 0.04)):
    st = [mean_se(100 * np.array(sess(mode, k))) for k in ("before", "during", "after")]
    xs = np.arange(3) + off
    ax.errorbar(xs, [s[0] for s in st], yerr=[s[1] for s in st], fmt="-o", color=color, lw=4, ms=11, capsize=6, elinewidth=1.6, ecolor=INK, label=label)
    for xx, (mm, _) in zip(xs, st):
        first = xx < 0.5
        ax.text(xx - 0.09 if first else xx + 0.09, mm + (2.5 if mode == "no asking" else -2.5) * first, f"{mm:.0f}", color=INK, fontsize=17,
                va="center", ha="right" if first else "left", fontweight="bold")
ax.set_xticks(range(3), ["Before", "During", "After"]); ax.set_xlim(-0.3, 2.45); ax.set_ylim(15, 70)
tidy(ax, "Robot Q value around takeovers", "robot Q value (percentile)"); ax.legend(frameon=False, loc="upper left")
save(fig, "4_value_phases.png")

# 5. Takeovers that started while the robot Q value was in the top half of its recent values (Can)
fine = {"william": (38, 33), "david": (49, 33), "ben": (38, 31)}  # from the takeover-percentile check, Dec 9
fig, ax = plt.subplots(figsize=(6, 5.5))
err_bars(ax, [0], [[fine[p][0] for p in people]], 0.6, NOASK, "{:.0f}%", dy=1)
err_bars(ax, [1], [[fine[p][1] for p in people]], 0.6, ASK, "{:.0f}%", dy=1)
ax.set_xticks([0, 1], ["No asking", "Asking"]); ax.set_ylim(0, 60)
tidy(ax, "Help when robot Q was high", "% of takeovers")
save(fig, "5_help_when_fine.png")

# 6. Unfamiliar states (Can): distance to the nearest state the robot drove in the last 2k steps, mean +- s.e. over 3 interveners
fig, ax = plt.subplots(figsize=(7.5, 6))
xs = [0, 1.1, 2.8, 3.9]
vals = [sess("no asking", "novelty_robot_cm"), sess("no asking", "novelty_takeover_cm"), sess("asking", "novelty_robot_cm"), sess("asking", "novelty_takeover_cm")]
for xx, v, face, edge in zip(xs, vals, ["white", NOASK, "white", ASK], [INK, NOASK, INK, ASK]):
    mm, se = mean_se(v)
    ax.bar(xx, mm, 0.8, yerr=se, color=face, edgecolor=edge, linewidth=2, capsize=6, error_kw=dict(ecolor=INK, lw=1.6, capthick=1.6))
    ax.text(xx, mm + se + 0.06, f"{mm:.1f}", ha="center", va="bottom", fontsize=16)
ax.set_xticks(xs, ["Robot\nsteps", "Where help\nstarted", "Robot\nsteps", "Where help\nstarted"], fontsize=17)
for cx, label in ((0.55, "No asking"), (3.35, "Asking")):
    ax.text(cx, -0.2, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=20, fontweight="bold")
tidy(ax, "Help starts in unfamiliar states", "distance to past robot states (cm)")
save(fig, "6_unfamiliar.png")

# 7. Lift: takeovers per episode, and the robot alone at 10k steps (mean +- s.e. over 3 interveners)
lift = {r["person"] + r["mode"]: r for r in json.load(open("results/slides/lift_interventions.json"))}
alone = {"william": (100, 100), "david": (93, 100), "ben": (83, 97)}  # no-person rollouts at 10k, 30 episodes each
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
ax = axes[0]
for i, (mode, color) in enumerate((("no asking", NOASK), ("asking", ASK))):
    err_bars(ax, [i], [[lift[p + mode]["takeovers"] / lift[p + mode]["episodes"] for p in people]], 0.6, color, "{:.2f}", dy=0.02)
ax.set_xticks([0, 1], ["No asking", "Asking"]); ax.set_ylim(0, 1.25)
tidy(ax, "Takeovers per episode", ""); ax.title.set_fontsize(22)
ax = axes[1]
for i, color in enumerate((NOASK, ASK)):
    err_bars(ax, [i], [[alone[p][i] for p in people]], 0.6, color, "{:.0f}%", dy=1)
ax.set_xticks([0, 1], ["No asking", "Asking"]); ax.set_ylim(0, 115)
tidy(ax, "Robot alone (10k steps)", ""); ax.title.set_fontsize(22)
fig.tight_layout(); save(fig, "7_lift_less_help.png")

# 8. Example Can takeovers: 8 per intervener and mode, evenly spaced from shortest to longest (takeover_summary.py).
# Each row is one takeover, coloured by where the can was at each step; a tick marks takeovers where the person finished the task.
takeovers = json.load(open("results/slides/takeover_summary.json"))
NL = chr(10)
STAGE_COLORS = {1: "#F3D2A2", 2: "#DB8A2E", 3: "#7A3E00"}  # can on the table, lifted, over the bin
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True)
for ax, (mode, title) in zip(axes, (("no asking", "No asking"), ("asking", "Asking"))):
    rows = sorted((ex for p in people for ex in takeovers[f"{p}|{mode}"]["examples"]), key=lambda ex: len(ex["stage"]))
    for row, ex in enumerate(rows):
        stage = np.array(ex["stage"])
        change = np.flatnonzero(np.diff(stage)) + 1
        for s, e in zip(np.r_[0, change], np.r_[change, len(stage)]):
            ax.barh(row, e - s, left=s, height=0.78, color=STAGE_COLORS[stage[s]], linewidth=0)
        if ex["finished"]:
            ax.text(len(stage) + 3, row, "✓", va="center", fontsize=16, fontweight="bold")
    steps = np.mean([takeovers[f"{p}|{mode}"]["median_length"] for p in people])
    before = np.mean([takeovers[f"{p}|{mode}"]["share_before_lift"] for p in people])
    ax.text(0.97, 0.97, NL.join(["All takeovers:", f"{steps:.0f} steps", f"{before:.0%} handed back", "before lifting"]), transform=ax.transAxes,
            ha="right", va="top", fontsize=17, color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 200); ax.set_xlabel("steps in control"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=24)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in STAGE_COLORS.values()]
labels = ["can on the table", "can lifted", "can over the bin"]
handles.append(plt.Line2D([], [], linestyle="none", marker="$✓$", markersize=14, color=INK)); labels.append("person finished the task")
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=18, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "8_takeover_examples.png")

# 12 (backup). How Can takeovers changed (mean +- s.e. over 3 interveners)
takeovers = json.load(open("results/slides/takeover_summary.json"))
panels = (("Steps per" + chr(10) + "takeover", "median_length", 1, "{:.0f}", 1.5, 75),
          ("Handed back" + chr(10) + "before lifting", "share_before_lift", 100, "{:.0f}%", 2, 100),
          ("Person finished" + chr(10) + "the task", "share_person_finished", 100, "{:.0f}%", 0.6, 25))
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.0))
for ax, (title, key, scale, fmt, dy, top) in zip(axes, panels):
    for i, (mode, color) in enumerate((("no asking", NOASK), ("asking", ASK))):
        err_bars(ax, [i], [[takeovers[f"{p}|{mode}"][key] * scale for p in people]], 0.6, color, fmt, dy=dy)
    ax.set_xticks([0, 1], ["No asking", "Asking"]); ax.set_ylim(0, top)
    tidy(ax, title, ""); ax.title.set_fontsize(22)
fig.tight_layout(); save(fig, "12_takeover_summary.png")

# 9. Heatmaps (Can, side view, all three people): where the robot asked, and where people's hands were while in control
req = list(csv.DictReader(open("results/visualizations/data/requests.csv", encoding="utf-8")))
req_pts = np.array([[float(r["hand_y"]) * 100, (float(r["hand_z"]) - float(r["can_z"])) * 100] for r in req])
panels = [("Robot asked", req_pts, "Blues"),
          ("Help, no asking", np.concatenate([takeovers[f"{p}|no asking"]["hand_side_cm"] for p in people]), "Greys"),
          ("Help, asking", np.concatenate([takeovers[f"{p}|asking"]["hand_side_cm"] for p in people]), "Blues")]
can_y = takeovers["can_start_y_cm"]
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
