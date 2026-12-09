"""Slide 6: every Can takeover at once, no asking beside asking, on one clock. All takeovers of the three interveners'
six Can sessions start together at 0 s. While the person is in control their hand is a dot with a short trail, and the
can is a ring whenever it is off the table; at the hand-back the dot disappears. Under each panel: the share of
takeovers still in control, handed back before the can was lifted, and finished by the person, each the mean of the
three interveners' shares, so the last frame shows the deck's numbers (results/slides/takeover_summary.json; checked
below). The dots are all takeovers pooled (each intervener's share of them differs), so the counters, not the dot
counts, carry the numbers; pooled and per-intervener-mean shares differ by at most 6 points at any moment. Positions are
projected onto the rendered person's view (render_scenes.py); nothing is simulated again.  numpy, matplotlib, Pillow.
  python results/visualizations/scripts/fig_takeover_swarm.py
Writes results/slides/figures/13_all_takeovers.gif, 13_all_takeovers_frame.png (the frame at 3 s) and
13_all_takeovers_filmstrip.png (both modes at four moments).

Definitions as in results/slides/takeover_summary.py: a takeover is a run of human steps, split at episode ends. After
a step the can is over the bin (past the wall at y = 0), lifted (more than 2 cm above its start height) or on the
table. Handed back before lifting: on the table after the takeover's last step. Finished: that step got the success
reward. Positions drawn at a step are those after its action (the next observation), so a takeover's last drawn
position is where the person left the hand and the can.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from PIL import Image

from fig_scene import show
from live_sessions import PEOPLE, load_all
from scene import greyed, load_view, project

OUT = "results/slides/figures"
SUMMARY = "results/slides/takeover_summary.json"
VIEW = "person"  # the live window's view
LIFTED_M = 0.02  # takeover_summary.py's threshold for "lifted"
STEPS_PER_S = 20
REAL_TIME_STEPS = 100  # the first 5 s play at real time, the rest FAST times faster
FAST = 3
STEPS_PER_FRAME = 2  # 10 frames per second at real time
TRAIL_STEPS = 8  # the hand's trail: its last 0.4 s
FRAME_S = 3.0  # the still frame
FILMSTRIP_S = (0.0, 1.5, 3.0, 4.5)

# Deck style (results/slides/make_charts.py): grey for no asking, blue for asking; darker outlines keep the dots
# readable over the photograph.
INK, MUTED = "#111111", "#555555"
FILL = {False: "#9AA0A6", True: "#1F6FEB"}
EDGE = {False: "#3C4043", True: "#0B3D91"}
NAME = {False: "No asking", True: "Asking"}
CAPTION = ("Every Can takeover of 3 interveners, started together at 0 s. Dot: the person's hand. Ring: the can, when off "
           "the table. Percentages: mean of the 3 interveners.")


class Takeovers:
    """All takeovers of one mode, pooled over the interveners, with the projected positions of every step."""

    def __init__(self, sessions, camera):
        person, first, length, before_lift, finished = [], [], [], [], []
        hand, can, off, offset = [], [], [], 0
        self.per_person = {}  # the numbers takeover_summary.py writes, per intervener
        for p, s in enumerate(sessions):
            human, new_ep = s.human, s.new_ep
            starts = np.flatnonzero(human & (~np.r_[False, human[:-1]] | new_ep))
            stops = np.flatnonzero(human & (~np.r_[human[1:], False] | np.r_[new_ep[1:], True]))
            can_after = s.nxt[:, s.layout.object]
            # 1 on the table, 2 lifted, 3 over the bin (the wall is at y = 0)
            stage = np.where(can_after[:, 1] > 0, 3, np.where(can_after[:, 2] - s.can_start[2] > LIFTED_M, 2, 1))
            person.append(np.full(len(starts), p))
            first.append(starts + offset)
            length.append(stops - starts + 1)
            before_lift.append(stage[stops] == 1)
            finished.append(s.reward[stops] > 0)
            hand.append(project(s.nxt[:, s.layout.hand], camera))
            can.append(project(can_after, camera))
            off.append(stage > 1)
            offset += len(human)
            self.per_person[s.spec.person.lower()] = dict(
                takeovers=len(starts), median_length=float(np.median(length[-1])),
                share_before_lift=float(before_lift[-1].mean()), share_person_finished=float(finished[-1].mean()))
        self.person, self.first, self.length = map(np.concatenate, (person, first, length))
        self.before_lift, self.finished = map(np.concatenate, (before_lift, finished))
        self.hand, self.can, self.off = map(np.concatenate, (hand, can, off))
        self.people = len(sessions)
        self.median_steps = float(np.mean([v["median_length"] for v in self.per_person.values()]))

    def shares(self, t: int) -> tuple:
        """t steps after the takeovers' first step: the shares still in control, handed back before lifting, and
        finished by the person, each the mean over interveners of that intervener's share."""
        ended = self.length <= t

        def mean_share(flag):
            return float(np.mean([flag[self.person == p].mean() for p in range(self.people)]))

        return mean_share(~ended), mean_share(ended & self.before_lift), mean_share(ended & self.finished)


def check_against_deck(takeovers: dict):
    """The deck quotes takeover_summary.json; refuse to draw numbers that differ from it."""
    deck = json.load(open(SUMMARY))
    for asking, tk in takeovers.items():
        for person, mine in tk.per_person.items():
            theirs = deck[f"{person}|{'asking' if asking else 'no asking'}"]
            for key, value in mine.items():
                if not np.isclose(value, theirs[key]):
                    raise ValueError(f"{person}, {NAME[asking]}: {key} {value} here, {theirs[key]} in {SUMMARY}")


def crop_box(takeovers: dict, size: int, margin=28) -> tuple:
    """A pixel box holding 99% of the hand and can positions during takeovers, plus a margin."""
    pts = []
    for tk in takeovers.values():
        steps = np.concatenate([np.arange(f, f + n) for f, n in zip(tk.first, tk.length)])
        pts += [tk.hand[steps], tk.can[steps]]
    pts = np.concatenate(pts)
    lo, hi = np.percentile(pts, 0.5, axis=0) - margin, np.percentile(pts, 99.5, axis=0) + margin
    return max(lo[0], 0), min(hi[0], size), max(lo[1], 0), min(hi[1], size)


class Panel:
    """One mode's scene; draw(t) shows the takeovers t steps after their first step."""

    def __init__(self, ax, tk: Takeovers, asking: bool, background, box, dot_size=46, ring_size=120, trail_width=1.4):
        self.ax, self.tk, self.asking, self.drawn = ax, tk, asking, []
        self.dot_size, self.ring_size, self.trail_width = dot_size, ring_size, trail_width
        show(ax, background, box)

    def draw(self, t: int):
        for artist in self.drawn:
            artist.remove()
        self.drawn.clear()
        tk, ax, edge = self.tk, self.ax, EDGE[self.asking]
        active = np.flatnonzero(tk.length > t)
        if not len(active):
            return
        now = tk.first[active] + t
        trail = range(1, min(t, TRAIL_STEPS) + 1)  # never reaches back before the takeover's first step
        if len(trail):
            segments = np.concatenate([np.stack([tk.hand[now - k], tk.hand[now - k + 1]], axis=1) for k in trail])
            colors = np.tile(to_rgba(edge), (len(segments), 1))
            colors[:, 3] = np.repeat([0.6 * (1 - (k - 1) / TRAIL_STEPS) for k in trail], len(active))
            self.drawn.append(ax.add_collection(LineCollection(segments, colors=colors, linewidths=self.trail_width, zorder=5)))
        off = now[tk.off[now]]
        if len(off):
            self.drawn.append(ax.scatter(tk.can[off, 0], tk.can[off, 1], s=self.ring_size, facecolor="none", edgecolor=INK,
                                         lw=1.2, alpha=0.7, zorder=6))
        self.drawn.append(ax.scatter(tk.hand[now, 0], tk.hand[now, 1], s=self.dot_size, facecolor=FILL[self.asking],
                                     edgecolor=edge, lw=0.9, alpha=0.9, zorder=7))


def setup_style():
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "text.color": INK, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})


def median_note(tk: Takeovers) -> str:
    return f"{len(tk.length)} takeovers · median {tk.median_steps:.0f} steps ({tk.median_steps / STEPS_PER_S:.1f} s)"


def animation(takeovers, background, box):
    """The side-by-side figure; returns it and a function that draws time t (steps) and returns the RGB frame."""
    panel_w, gap, left = 6.85, 0.3, 0.2
    panel_h = panel_w * (box[3] - box[2]) / (box[1] - box[0])
    head, foot, caption = 1.2, 1.45, 0.4
    fig_w, fig_h = 2 * panel_w + gap + 2 * left, head + panel_h + foot + caption
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    panels, counters = {}, {}
    for col, asking in enumerate((False, True)):
        x = left + col * (panel_w + gap)
        ax = fig.add_axes([x / fig_w, (foot + caption) / fig_h, panel_w / fig_w, panel_h / fig_h])
        panels[asking] = Panel(ax, takeovers[asking], asking, background, box)
        top = (foot + caption + panel_h + 0.1) / fig_h
        fig.text(x / fig_w, top, NAME[asking], ha="left", va="bottom", fontsize=26, fontweight="bold")
        fig.text((x + panel_w) / fig_w, top + 0.02 / fig_h, median_note(takeovers[asking]), ha="right", va="bottom",
                 fontsize=15, color=MUTED)
        y0 = (foot + caption - 0.12) / fig_h
        counters[asking] = (
            fig.text(x / fig_w, y0, "", ha="left", va="top", fontsize=24, fontweight="bold", color=EDGE[asking]),
            fig.text(x / fig_w, y0 - 0.55 / fig_h, "", ha="left", va="top", fontsize=17, color=INK),
            fig.text(x / fig_w, y0 - 0.92 / fig_h, "", ha="left", va="top", fontsize=17, color=INK),
        )
    clock = fig.text(0.5, 1 - 0.5 / fig_h, "", ha="right", va="baseline", fontsize=28, fontweight="bold")
    clock_note = fig.text(0.505, 1 - 0.5 / fig_h, "", ha="left", va="baseline", fontsize=16, color=MUTED)
    fig.text(left / fig_w, 0.12 / fig_h, CAPTION, ha="left", va="bottom", fontsize=12.5, color=MUTED)

    def frame(t):
        for asking, panel in panels.items():
            panel.draw(t)
            in_control, before_lift, finished = takeovers[asking].shares(t)
            big, line2, line3 = counters[asking]
            big.set_text(f"{in_control:.0%} still in control")
            line2.set_text(f"{before_lift:.0%} handed back before lifting the can")
            line3.set_text(f"{finished:.0%} finished the task themselves")
        clock.set_text(f"{t / STEPS_PER_S:.1f} s")
        clock_note.set_text("after the person took over" + (f"   (playing {FAST}× faster)" if t > REAL_TIME_STEPS else ""))
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    return fig, frame


def save_gif(frames, durations, path):
    """One shared palette for every frame, without dithering, so the unchanged background stays identical between
    frames and the GIF stays small."""
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 2))
    sample.paste(frames[0], (0, 0))
    sample.paste(frames[len(frames) // 3], (0, frames[0].height))
    palette = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    colors = (palette.getpalette() + [0] * 255 * 3)[:255 * 3] + [255, 255, 255]  # white is entry 255
    palette.putpalette(colors)
    indexed = []
    for f in frames:
        # Pillow's palette lookup is approximate (it would draw the white page as 252 grey): set white exactly.
        index = np.array(f.quantize(palette=palette, dither=Image.Dither.NONE))
        index[(np.asarray(f) == 255).all(axis=2)] = 255
        frame = Image.frombytes("P", f.size, index.tobytes())
        frame.putpalette(colors)
        indexed.append(frame)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations, loop=0, disposal=1)


def filmstrip(takeovers, background, box, path):
    """Both modes at the moments FILMSTRIP_S, as one still."""
    cell_w, gap, label_w = 3.7, 0.1, 1.55
    cell_h = cell_w * (box[3] - box[2]) / (box[1] - box[0])
    head, share_h, row_gap, caption = 0.55, 0.36, 0.12, 0.4
    cols = len(FILMSTRIP_S)
    fig_w = label_w + cols * cell_w + (cols - 1) * gap + 0.1
    fig_h = head + 2 * (cell_h + share_h) + row_gap + caption
    fig = plt.figure(figsize=(fig_w, fig_h))
    for c, seconds in enumerate(FILMSTRIP_S):
        x = label_w + c * (cell_w + gap)
        fig.text(x / fig_w, 1 - 0.12 / fig_h, f"{seconds:g} s" + (" after the person took over" if c == 0 else ""),
                 ha="left", va="top", fontsize=17, fontweight="bold")
        for r, asking in enumerate((False, True)):
            y = caption + share_h + (1 - r) * (cell_h + share_h + row_gap)
            ax = fig.add_axes([x / fig_w, y / fig_h, cell_w / fig_w, cell_h / fig_h])
            t = round(seconds * STEPS_PER_S)
            Panel(ax, takeovers[asking], asking, background, box, dot_size=20, ring_size=55, trail_width=1.0).draw(t)
            fig.text(x / fig_w, (y - 0.04) / fig_h, f"{takeovers[asking].shares(t)[0]:.0%} still in control", ha="left",
                     va="top", fontsize=14, fontweight="bold", color=EDGE[asking])
            if c == 0:
                fig.text(0.1 / fig_w, (y + cell_h / 2) / fig_h, NAME[asking], ha="left", va="center", fontsize=20,
                         fontweight="bold")
    fig.text(0.1 / fig_w, 0.1 / fig_h, CAPTION, ha="left", va="bottom", fontsize=11.5, color=MUTED)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    setup_style()
    sessions = load_all()
    image, camera, _ = load_view("can", VIEW)
    background = greyed(image, 0.7)  # light grey, so the dots stand out (and a GIF's palette goes to them)
    by = {(s.spec.person, s.spec.asking): s for s in sessions}
    takeovers = {asking: Takeovers([by[(p, asking)] for p in PEOPLE], camera) for asking in (False, True)}
    check_against_deck(takeovers)
    box = crop_box(takeovers, camera["size"])

    longest = max(int(tk.length.max()) for tk in takeovers.values())
    fast_step = FAST * STEPS_PER_FRAME
    times = list(range(0, REAL_TIME_STEPS + 1, STEPS_PER_FRAME)) + list(range(REAL_TIME_STEPS + fast_step, longest + fast_step, fast_step))
    fig, frame = animation(takeovers, background, box)
    frames = [frame(t) for t in times]  # the last time is past every takeover: all handed back
    durations = [100] * len(frames)
    durations[0], durations[-1] = 1000, 3500
    save_gif(frames, durations, f"{OUT}/13_all_takeovers.gif")
    frame(round(FRAME_S * STEPS_PER_S))
    fig.savefig(f"{OUT}/13_all_takeovers_frame.png", dpi=150)
    plt.close(fig)
    filmstrip(takeovers, background, box, f"{OUT}/13_all_takeovers_filmstrip.png")
    print(f"wrote {OUT}/13_all_takeovers.gif ({len(frames)} frames, {sum(durations) / 1000:.1f} s), "
          f"13_all_takeovers_frame.png and 13_all_takeovers_filmstrip.png")
    for asking, tk in takeovers.items():
        print(NAME[asking], median_note(tk), "| at", ", ".join(
            f"{s:g} s: " + "/".join(f"{v:.0%}" for v in tk.shares(round(s * STEPS_PER_S))) for s in (*FILMSTRIP_S, 99)))


if __name__ == "__main__":
    main()
