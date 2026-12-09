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


def no_change(ax, right):
    ax.axhline(1, color=INK, lw=1.5, ls="--")
    ax.text(right, 1.0, " no asking", ha="left", va="center", fontsize=14, color=MUTED)


fig, ax = plt.subplots(figsize=(7, 5.6))
groups = [("Can", [("Can", p) for p in people]), ("Lift", [("Lift", p) for p in people]), ("Both", [(t, p) for t in ("Can", "Lift") for p in people])]
for i, (label, items) in enumerate(groups):
    geo_bar(ax, i, [rate(p, t, "asking") / rate(p, t, "no asking") for t, p in items], ASK)
no_change(ax, 2.35)
ax.set_xticks(range(3), [g[0] for g in groups]); ax.set_ylim(0, 2.6)
tidy(ax, "Gain from asking", "asking ÷ no asking")
save(fig, "1_efficiency.png")

# 2. Other methods relative to no asking (successes per 1k human steps): Lift, 3 interveners (geometric mean +- s.e.); Can, 1 intervener
methods = [("Asking", "asking", ASK), ("RLIF*", "RLIF", RLIF), ("Reward-\nDAgger*", "Reward-DAgger-style", RD)]
can = {"no asking": rate("william", "Can", "no asking"), "asking": rate("william", "Can", "asking"),
       "RLIF": get("william", "Can", "RLIF, penalty 10", "successes_per_1k_human_steps"), "Reward-DAgger-style": rate("william", "Can", "Reward-DAgger-style")}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
for i, (label, m, color) in enumerate(methods):
    geo_bar(axes[0], i, [rate(p, "Lift", m) / rate(p, "Lift", "no asking") for p in people], color)
    geo_bar(axes[1], i, [can[m] / can["no asking"]], color)
for ax, title in zip(axes, ("Lift (3 interveners)", "Can (1 intervener)")):
    no_change(ax, 2.35); ax.set_xticks(range(3), [m[0] for m in methods], fontsize=17); ax.set_ylim(0, 3.0)
    tidy(ax, title, "÷ no asking" if ax is axes[0] else ""); ax.title.set_fontsize(22)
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

# 8. Takeover paths on Can, side view, all three interveners: one thin line per takeover
paths = json.load(open("results/slides/intervention_paths.json"))
can_y = paths["can"][0]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True, sharey=True)
for ax, (mode, color, label) in zip(axes, (("no asking", NOASK, "No asking"), ("asking", ASK, "Asking"))):
    ax.axvspan(0, 50, color="#F2F2F2", zorder=0)
    for p in people:
        for path in paths[f"{p}|{mode}"]["paths"]:
            a = np.array(path)
            ax.plot(a[:, 0], a[:, 1], color=color, lw=0.8, alpha=0.22)
    ax.scatter([can_y], [0], s=260, facecolor="white", edgecolor=INK, linewidth=3, zorder=4)
    length = np.mean([paths[f"{p}|{mode}"]["median_length"] for p in people])
    to_bin = np.mean([paths[f"{p}|{mode}"]["share_to_bin_side"] for p in people])
    ax.text(0.97, 0.95, f"{length:.0f} steps\n{to_bin:.0%} to bin", transform=ax.transAxes, ha="right", va="top", fontsize=18, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_xlim(-50, 45); ax.set_ylim(-6, 35); ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(label, fontsize=22); ax.set_xlabel("can  →  bin (cm)")
axes[0].set_ylabel("height (cm)")
axes[0].text(can_y + 4, -3.5, "can", fontsize=15); axes[0].text(3, -3.5, "bin side", fontsize=15, color=MUTED)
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
