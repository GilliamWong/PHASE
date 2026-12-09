"""Figure 13: matched takeovers, no asking beside asking, for each person: the scene replay (the person's view) above a
strip with the robot's own critic value over the same seconds, synchronized at the takeover's first step, from 3 s
before it to 3 s after the hand-back (or to the episode's end).  numpy, matplotlib, Pillow, imageio-ffmpeg; needs
critic_values.py's and render_scenes.py's output.
  python results/visualizations/scripts/fig_matched.py
Writes results/visualizations/figures/13_matched_<kind>_<person>.gif (and .mp4), and data/matched_takeovers.txt.

Kinds:
  handed_back_robot_finished  the person hands back inside the episode, and the robot then succeeds with no further
                              takeover
  last_takeover_then_T        the last takeover of an episode that the person ended with T
Selection rule, the same for every session: among the takeovers of that kind that start between steps 10,000 and
20,000 (the middle of training; all steps if there is none there), and not at an episode's first step, the one whose
length is closest to the median length of those candidates (the earliest on a tie).
"""
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import style
from fig_scene import show
from live_sessions import DATA, ENDED_WITH_T, FIGURES, PEOPLE, SUCCESS, load_all
from scene import greyed, load_view, project

BEFORE = AFTER = 60  # steps (3 s) shown before the takeover and after the hand-back
WINDOW = (10000, 20000)  # the matched part of training
STRIDE = 2  # steps per frame (10 frames per second = real time)
KINDS = {
    "handed_back_robot_finished": "the person hands back and the robot finishes on its own",
    "last_takeover_then_T": "the last takeover before the person ends the episode with T",
}


def candidates(s, kind):
    out = []
    for i, (t0, t1) in enumerate(zip(s.takeover_start, s.takeover_end)):
        e = s.ep[t0]
        if s.new_ep[t0] or s.ep[t1] != e:
            continue
        handed_back = t1 < s.end[e]
        if kind == "handed_back_robot_finished":
            ok = handed_back and s.outcome[e] == SUCCESS and not s.human[t1 + 1:s.end[e] + 1].any()
        else:
            ok = s.outcome[e] == ENDED_WITH_T and not s.human[t1 + 1:s.end[e] + 1].any()
        if ok:
            out.append(i)
    return np.array(out, int)


def pick(s, kind):
    """The rule in the module docstring. Returns the takeover's index and a note on where it came from."""
    c = candidates(s, kind)
    starts = s.takeover_start[c]
    inside = c[(starts >= WINDOW[0]) & (starts < WINDOW[1])]
    note = f"{len(inside)} of this kind in steps {WINDOW[0]:,}-{WINDOW[1]:,}"
    if not len(inside):
        inside, note = c, f"none in steps {WINDOW[0]:,}-{WINDOW[1]:,}; {len(c)} in the whole session"
    if not len(inside):
        return None, "none in the session"
    lengths = s.takeover_end[inside] - s.takeover_start[inside] + 1
    best = inside[np.argmin(np.abs(lengths - np.median(lengths)))]  # argmin takes the earliest on a tie
    return int(best), note + f", median length {np.median(lengths) / 20:.1f} s"


def clip(s, i):
    """The steps shown for takeover i: 3 s before it to 3 s after the hand-back, inside its episode."""
    t0, t1 = int(s.takeover_start[i]), int(s.takeover_end[i])
    e = s.ep[t0]
    return max(int(s.first[e]), t0 - BEFORE), min(int(s.end[e]), t1 + 1 + AFTER), t0, t1


def make(person, kind, by, lines):
    picks = {}
    for asking in (False, True):
        s = by[(person, asking)]
        i, note = pick(s, kind)
        lines.append(f"{person}, {s.spec.method}, {kind}: " + (f"takeover at step {s.takeover_start[i]:,} "
                     f"({(s.takeover_end[i] - s.takeover_start[i] + 1) / 20:.1f} s); {note}" if i is not None else note))
        if i is None:
            return
        picks[asking] = (s, i)
    image, camera, _ = load_view("can", "person")
    background = greyed(image, 0.25)
    clips = {a: clip(s, i) for a, (s, i) in picks.items()}
    # One crop for both panels: everything either clip shows, plus a margin.
    pts = np.concatenate([project(np.concatenate([s.hand[lo:hi + 1], s.can[lo:hi + 1]]), camera)
                          for (s, _), (lo, hi, _, _) in zip(picks.values(), clips.values())])
    size = camera["size"]
    box = (max(pts[:, 0].min() - 80, 0), min(pts[:, 0].max() + 80, size), max(pts[:, 1].min() - 80, 0), min(pts[:, 1].max() + 80, size))
    values = np.concatenate([s.value[lo:hi + 1] for (s, _), (lo, hi, _, _) in zip(picks.values(), clips.values())])
    vlim = (values.min() - 0.5, values.max() + 0.5)
    rel_lo = min(lo - t0 for lo, _, t0, _ in clips.values())
    rel_hi = max(hi - t0 for _, hi, t0, _ in clips.values())

    aspect = (box[3] - box[2]) / (box[1] - box[0])
    panel_w = 5.6
    scene_h, strip_h = panel_w * aspect, 1.6
    fig_w, fig_h = 2 * panel_w + 1.3, scene_h + strip_h + 2.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.suptitle(f"{person}: {KINDS[kind]}, no asking (left) and asking (right)", x=0.01, y=1 - 0.1 / fig_h, ha="left",
                 va="top", fontsize=12.5, fontweight="semibold")
    fig.text(0.01, 1 - 0.48 / fig_h, "Synchronized at the takeover's first step (0 s). Chosen by rule: the takeover of this kind "
             "in steps 10,000-20,000 whose length is nearest that kind's median length.", ha="left", va="top", fontsize=9,
             color=style.INK_2)
    clock = fig.text(0.99, 1 - 0.1 / fig_h, "", ha="right", va="top", fontsize=12.5, color=style.INK)
    panels = {}
    for col, asking in enumerate((False, True)):
        s, i = picks[asking]
        lo, hi, t0, t1 = clips[asking]
        left = 0.45 + col * (panel_w + 0.4)
        ax = fig.add_axes([left / fig_w, (strip_h + 1.25) / fig_h, panel_w / fig_w, scene_h / fig_h])
        show(ax, background, box)
        color = style.METHOD_COLORS[s.spec.method]
        e = s.ep[t0]
        then = "the robot then finished alone" if kind == "handed_back_robot_finished" else "the episode then ended with T"
        ax.set_title(f"{s.spec.method}: takeover at step {t0:,}, {(t1 - t0 + 1) / 20:.1f} s; {then}", fontsize=9.5,
                     color=style.INK, pad=18)
        status = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", fontsize=9, color=style.INK,
                         bbox=dict(facecolor=style.SURFACE, alpha=0.85, lw=0, pad=2))
        badge = ax.text(0.99, 0.99, " Help me! ", transform=ax.transAxes, ha="right", va="top", fontsize=11,
                        fontweight="semibold", color=style.SURFACE, bbox=dict(facecolor=style.REQUEST, lw=0, pad=3), visible=False)
        strip = fig.add_axes([left / fig_w, 0.75 / fig_h, panel_w / fig_w, strip_h / fig_h])
        rel = (np.arange(lo, hi + 1) - t0) / 20
        v = s.value[lo:hi + 1]
        strip.axvspan(0, (t1 + 1 - t0) / 20, color=color, alpha=0.2, lw=0)
        if s.asked is not None:
            asked = s.asked[lo:hi + 1] & ~s.human[lo:hi + 1]
            edges = np.diff(np.r_[0, asked.astype(int), 0])
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                strip.axvspan(rel[a], rel[b - 1] + 0.05, color=style.REQUEST, alpha=0.3, lw=0)
        strip.plot(rel, v, color=style.INK, lw=1, alpha=0.25)
        past, = strip.plot([], [], color=style.INK, lw=1.8)
        if t1 + 1 <= hi:
            strip.axvline((t1 + 1 - t0) / 20, color=style.INK, lw=1.2)
            strip.text((t1 + 1 - t0) / 20, vlim[1], " hand-back", fontsize=8, va="top", color=style.INK)
        cursor = strip.axvline(rel[0], color=style.INK_2, lw=1)
        strip.set_xlim(rel_lo / 20, rel_hi / 20)
        strip.set_ylim(*vlim)
        strip.grid(True, axis="y")
        strip.set_xlabel("seconds from the takeover's first step")
        if col == 0:
            strip.set_ylabel("robot's value")
        dv = s.value[min(t1 + 1, hi)] - s.value[t0]
        strip.set_title(f"value {s.value[t0]:.2f} at the takeover, {s.value[min(t1 + 1, hi)]:.2f} at "
                        f"{'the hand-back' if t1 < s.end[e] else 'its end'} ({dv:+.2f})", fontsize=8.5, color=style.INK_2, loc="left")
        kind_of = np.where(s.person_owned, 2, np.where(s.asked if s.asked is not None else False, 1, 0))
        panels[asking] = dict(s=s, ax=ax, strip=strip, lo=lo, hi=hi, t0=t0, color=color, status=status, badge=badge,
                              past=past, cursor=cursor, kind=kind_of, hand=project(s.hand, camera), obj=project(s.can, camera), drawn=[])
    fig.legend(handles=[Line2D([], [], color="#7a7a7a", lw=2, label="robot in control"),
                        Line2D([], [], color=style.REQUEST, lw=2.5, label="request showing"),
                        Line2D([], [], color=style.NO_ASKING, lw=2.5, label="person (no asking)"),
                        Line2D([], [], color=style.ASKING, lw=2.5, label="person (asking)"),
                        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=style.INK, markersize=9,
                               markeredgewidth=2, label="the can now"),
                        Line2D([], [], color=style.INK, lw=1.8, label="robot's own critic value")],
               loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, 0.0))

    def frame(rel_step):
        for p in panels.values():
            for artist in p["drawn"]:
                artist.remove()
            p["drawn"].clear()
            s, lo, hi, t0 = p["s"], p["lo"], p["hi"], p["t0"]
            t = int(np.clip(t0 + rel_step, lo, hi))
            colors = np.array(["#7a7a7a", style.REQUEST, p["color"]], dtype=object)
            steps = np.arange(lo, t)
            if len(steps):
                segments = np.stack([p["hand"][steps], p["hand"][steps + 1]], axis=1)
                p["drawn"].append(p["ax"].add_collection(LineCollection(segments, colors=list(colors[p["kind"][steps]]),
                                                                        linewidths=2.2, alpha=0.9, zorder=4)))
            p["drawn"].append(p["ax"].scatter(*p["obj"][t], s=240, facecolor="none", edgecolor=style.INK, lw=2, zorder=6))
            p["drawn"].append(p["ax"].scatter(*p["hand"][t], s=80, color=colors[p["kind"][t]], edgecolor=style.SURFACE, lw=1.4, zorder=7))
            who = "PERSON in control" if p["kind"][t] == 2 else "robot in control"
            ending = ""
            if t == hi and t == s.end[s.ep[t]]:
                ending = " - success" if s.outcome[s.ep[t]] == SUCCESS else " - ended with T" if s.outcome[s.ep[t]] == ENDED_WITH_T else ""
            p["status"].set_text(f"{who}{ending}")
            p["badge"].set_visible(bool(p["kind"][t] == 1))
            rel = (np.arange(lo, t + 1) - t0) / 20
            p["past"].set_data(rel, s.value[lo:t + 1])
            p["cursor"].set_xdata([(t - t0) / 20] * 2)
        clock.set_text(f"{rel_step / 20:+.1f} s")
        return []

    base = f"{FIGURES}/13_matched_{kind}_{person.lower()}"
    for out, stride, writer in ((base + ".gif", 3, PillowWriter(fps=20 / 3)), (base + ".mp4", STRIDE, FFMpegWriter(fps=10, bitrate=1800))):
        frames = list(range(rel_lo, rel_hi + 1, stride)) + [rel_hi] * int(40 / stride)
        FuncAnimation(fig, frame, frames=frames, blit=False).save(out, writer=writer, dpi=72)
        print("wrote", out)
    plt.close(fig)


def main():
    style.setup()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    sessions = load_all(need_values=True)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    lines = ["Matched takeovers (fig_matched.py; rule in its docstring and the README)"]
    for kind in KINDS:
        for person in PEOPLE:
            make(person, kind, by, lines)
    open(f"{DATA}/matched_takeovers.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
