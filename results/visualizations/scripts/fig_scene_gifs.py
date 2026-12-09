"""Figures 10 and 11: the intervention data through the simulator's cameras, as animations over the rendered scene.
Figure 10 plays training forward (one frame per 2,000 steps for Can, 1,000 for Lift): each block's hand paths (robot
grey, request aqua, the person in the method's colour), the previous block faded, takeover starts, failed episodes'
ends, a step counter and the running human-step totals. Figure 11 replays single episodes step by step: the hand's
trail, where the hand and the object are now, who is in control, and the request when it shows. Positions are
projected onto one rendered frame per task (render_scenes.py); nothing is simulated again, so the arm and the object
in the background stay at their start. The scene is shown in grey: a GIF has 256 colours, and a colour photograph
would take them from the drawn paths.  numpy, matplotlib and Pillow (and imageio-ffmpeg for the replays' MP4 copies).
  python results/visualizations/scripts/fig_scene_gifs.py
Writes results/visualizations/figures/10_scene_training_<can person | lift>.gif and 11_replay_<episode>.gif (+ .mp4).
"""
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import scene
import style
from fig_scene import VIEW_NAMES, VIEWS, crop_box, framed_axes, legend_handles, show
from live_sessions import ENDED_WITH_T, FIGURES, PEOPLE, SUCCESS, TIME_LIMIT, load_all, load_lift
from scene import greyed, load_view, path_segments, project

KIND_COLORS = ("#7a7a7a", style.REQUEST)  # robot, request; the person's colour is the method's


def draw_block(ax, s, camera, lo, hi, faded=False):
    """The hand paths of steps lo..hi, and that block's takeover starts and failed episodes' ends. Returns the artists."""
    segments, kind, _ = path_segments(s, camera, np.arange(lo, hi))
    colors = (*KIND_COLORS, style.METHOD_COLORS[s.spec.method])
    alpha = (0.05, 0.15, 0.12) if faded else (0.22, 0.8, 0.6)
    artists = []
    for k in (0, 1, 2):
        m = kind == k
        if m.any():
            artists.append(ax.add_collection(LineCollection(segments[m], colors=colors[k], alpha=alpha[k],
                                                            linewidths=(0.8, 1.6, 1.4)[k], zorder=2 + k + (0 if faded else 3))))
    if faded:
        return artists
    t = s.takeover_start[(s.takeover_start >= lo) & (s.takeover_start < hi)]
    if len(t):
        p = project(s.hand[t], camera)
        artists.append(ax.scatter(p[:, 0], p[:, 1], s=26, color=style.METHOD_COLORS[s.spec.method], edgecolor=style.SURFACE,
                                  lw=0.8, zorder=9))
    for outcome, marker, color in ((ENDED_WITH_T, "X", style.INK), (TIME_LIMIT, "s", style.INK_2)):
        ends = s.end[(s.outcome == outcome) & (s.end >= lo) & (s.end < hi)]
        if len(ends):
            p = project(s.hand[ends], camera)
            artists.append(ax.scatter(p[:, 0], p[:, 1], s=46, marker=marker, color=color, edgecolor=style.SURFACE, lw=0.8, zorder=10))
    return artists


def training_gif(sessions, task, title, block, path, order_names=None):
    views = VIEWS[task]
    cols = len(sessions)
    boxes = [crop_box(sessions, task, view) for view in views]
    fig, axes, fig_h = framed_axes(boxes, cols, 5.2 if cols == 2 else 3.6, top_in=1.0, title_in=0.55, bottom_in=0.7)
    cameras = []
    for r, view in enumerate(views):
        image, camera, _ = load_view(task, view)
        cameras.append(camera)
        for c, s in enumerate(sessions):
            show(axes[r, c], greyed(image, 0.35), boxes[r])
            if c == 0:
                axes[r, c].text(-0.02, 0.5, VIEW_NAMES[view], transform=axes[r, c].transAxes, rotation=90, ha="right",
                                va="center", fontsize=9, color=style.INK_2)
    stats = []
    for c, s in enumerate(sessions):
        order = order_names[s.spec.order] if order_names else ("ran first" if s.spec.ran_first else "ran second")
        axes[0, c].set_title(f"{s.spec.person}, {s.spec.method} ({order})", color=style.INK, pad=24, fontsize=10)
        stats.append(axes[0, c].text(0, 1.01, "", transform=axes[0, c].transAxes, fontsize=8, color=style.INK_2, va="bottom"))
    fig.suptitle(title, x=0.01, y=1 - 0.12 / fig_h, ha="left", va="top", fontsize=13, fontweight="semibold")
    counter = fig.text(0.99, 1 - 0.12 / fig_h, "", ha="right", va="top", fontsize=13, color=style.INK)
    fig.legend(handles=legend_handles([s.spec.method for s in sessions]), loc="lower center", ncol=4, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0))
    steps = sessions[0].layout.steps
    n_frames = steps // block
    drawn = []

    def frame(i):
        i = min(i, n_frames - 1)
        lo, hi = i * block, (i + 1) * block
        for artist in drawn:
            artist.remove()
        drawn.clear()
        for r, camera in enumerate(cameras):
            for c, s in enumerate(sessions):
                if i > 0:
                    drawn.extend(draw_block(axes[r, c], s, camera, lo - block, lo, faded=True))
                drawn.extend(draw_block(axes[r, c], s, camera, lo, hi))
        for c, s in enumerate(sessions):
            eps = int(((s.first >= lo) & (s.first < hi)).sum())
            stats[c].set_text(f"this block: {eps} episodes, {int(((s.takeover_start >= lo) & (s.takeover_start < hi)).sum())} "
                              f"takeovers\nhuman steps so far: {int(s.person_owned[:hi].sum()):,}")
        counter.set_text(f"training steps {lo:,}-{hi:,}")
        return []

    anim = FuncAnimation(fig, frame, frames=n_frames + 2, blit=False)
    anim.save(path, writer=PillowWriter(fps=1.0), dpi=72)
    plt.close(fig)
    print("wrote", path)


def replay_gif(s, episode, task, caption, path, every=3):
    """One episode, step by step at real time, over two views: a GIF showing every `every`-th step, and an MP4 copy
    showing every other step (smaller, and smoother for slides)."""
    views = VIEWS[task]
    first, last = int(s.first[episode]), int(s.end[episode])
    steps = np.arange(first, last + 1)
    boxes = []
    for view in views:
        _, camera, record = load_view(task, view)
        pts = np.concatenate([project(s.hand[steps], camera), project(s.can[steps], camera),
                              project(np.array([record["hand_start"]]), camera)])
        lo, hi = pts.min(0) - 70, pts.max(0) + 70
        size = camera["size"]
        boxes.append((max(lo[0], 0), min(hi[0], size), max(lo[1], 0), min(hi[1], size)))
    # One row, the views side by side: lay them out as a single row of panels with their own widths.
    heights = 4.6
    widths = [heights * (b[1] - b[0]) / (b[3] - b[2]) for b in boxes]
    fig_w, fig_h = sum(widths) + 0.3 + 0.1 * (len(widths) - 1), heights + 1.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    axes, cameras, x = [], [], 0.15
    for view, w, box in zip(views, widths, boxes):
        ax = fig.add_axes([x / fig_w, 0.5 / fig_h, w / fig_w, heights / fig_h])
        image, camera, _ = load_view(task, view)
        show(ax, greyed(image, 0.2), box)
        ax.text(0.01, 0.99, VIEW_NAMES[view], transform=ax.transAxes, va="top", fontsize=9, color=style.INK,
                bbox=dict(facecolor=style.SURFACE, alpha=0.8, lw=0, pad=2))
        axes.append(ax)
        cameras.append(camera)
        x += w + 0.1
    person_color = style.METHOD_COLORS[s.spec.method]
    fig.suptitle(caption, x=0.01, y=1 - 0.1 / fig_h, ha="left", va="top", fontsize=12, fontweight="semibold")
    status = fig.text(0.01, 1 - 0.62 / fig_h, "", ha="left", va="top", fontsize=11, color=style.INK)
    badge = fig.text(0.99, 1 - 0.6 / fig_h, " Help me! ", ha="right", va="top", fontsize=13, fontweight="semibold",
                     color=style.SURFACE, bbox=dict(facecolor=style.REQUEST, lw=0, pad=4), visible=False)
    fig.legend(handles=[Line2D([], [], color="#7a7a7a", lw=2, label="robot in control"),
                        Line2D([], [], color=style.REQUEST, lw=2.5, label="request showing"),
                        Line2D([], [], color=person_color, lw=2.5, label="person in control"),
                        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=style.INK, markersize=10,
                               markeredgewidth=2, label="the object now (the one in the picture stays at its start)")],
               loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    kind = np.zeros(len(s.ep), int)
    if s.asked is not None:
        kind[s.asked] = 1
    kind[s.person_owned] = 2
    colors = np.array([KIND_COLORS[0], KIND_COLORS[1], person_color], dtype=object)
    pixels = [project(s.hand, camera) for camera in cameras]
    object_pixels = [project(s.can, camera) for camera in cameras]
    drawn = []

    def frame(t):
        for artist in drawn:
            artist.remove()
        drawn.clear()
        seg_steps = np.arange(first, t)
        for ax, px, opx in zip(axes, pixels, object_pixels):
            if len(seg_steps):
                segments = np.stack([px[seg_steps], px[seg_steps + 1]], axis=1)
                drawn.append(ax.add_collection(LineCollection(segments, colors=list(colors[kind[seg_steps]]), linewidths=2.2,
                                                              alpha=0.9, capstyle="round", zorder=4)))
            drawn.append(ax.scatter(*opx[t], s=260, facecolor="none", edgecolor=style.INK, lw=2.2, zorder=6))
            drawn.append(ax.scatter(*px[t], s=90, color=colors[kind[t]], edgecolor=style.SURFACE, lw=1.5, zorder=7))
        who = "PERSON in control" if kind[t] == 2 else "robot in control"
        end_note = ""
        if t == last:
            end_note = {SUCCESS: "  -  success", ENDED_WITH_T: "  -  ended by the person (T)", TIME_LIMIT: "  -  time limit"}.get(s.outcome[episode], "")
        status.set_text(f"{(t - first) / 20:4.1f} s   {who}{end_note}")
        badge.set_visible(bool(kind[t] == 1))
        return []

    for out, stride, writer in ((path, every, PillowWriter(fps=20 / every)),
                                (path.replace(".gif", ".mp4"), 2, FFMpegWriter(fps=10, bitrate=1800))):
        frames = list(range(first, last + 1, stride)) + [last] * int(40 / stride)  # hold the end for 2 s
        FuncAnimation(fig, frame, frames=frames, blit=False).save(out, writer=writer, dpi=72)
        print("wrote", out)
    plt.close(fig)


def pick(s, test, after=10000):
    """The first episode from step `after` on that passes test(episode), for a replay."""
    for e in range(len(s.first)):
        if s.first[e] >= after and s.outcome[e] != "unfinished at the end" and test(e):
            return e
    raise ValueError(f"no episode for the replay in {s.spec.name}")


def main():
    style.setup()
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    can = load_all()
    lift = load_lift()
    by = {(s.spec.person, s.spec.method): s for s in can}
    for person in PEOPLE:
        training_gif([by[(person, "no asking")], by[(person, "asking")]], "can",
                     f"{person}, Can: each 2,000-step block's hand paths over the scene", 2000,
                     f"{FIGURES}/10_scene_training_{person.lower()}.gif")
    training_gif(lift, "lift", "Ben, Lift: each 1,000-step block's hand paths over the scene", 1000,
                 f"{FIGURES}/10_scene_training_lift.gif", {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"})

    def episode_has(s, e, *, request=None, takeover=None, outcome=None, early_takeover=None):
        sl = slice(s.first[e], s.end[e] + 1)
        ok = True
        if request is not None:
            ok &= bool(s.asked[sl].any()) == request
        if takeover is not None:
            ok &= bool(s.human[sl].any()) == takeover
        if outcome is not None:
            ok &= s.outcome[e] == outcome
        if early_takeover is not None:
            ok &= bool(s.human[s.first[e]:s.first[e] + 20].any()) == early_takeover
        return ok

    william = by[("William", "asking")]
    e = pick(william, lambda e: episode_has(william, e, request=True, takeover=True, outcome=SUCCESS)
             and william.asked[william.takeover_start[(william.takeover_start >= william.first[e]) & (william.takeover_start <= william.end[e])]].any())
    replay_gif(william, e, "can", f"William, asking (step {william.first[e]:,}): the robot asks, he takes over, hands back, and the robot finishes",
               f"{FIGURES}/11_replay_william_asking_request_answered.gif")
    david = by[("David", "asking")]
    e = pick(david, lambda e: episode_has(david, e, request=True, takeover=False, outcome=SUCCESS))
    replay_gif(david, e, "can", f"David, asking (step {david.first[e]:,}): the robot asks, nobody steps in, and it recovers on its own",
               f"{FIGURES}/11_replay_david_asking_request_left_alone.gif")
    ben = by[("Ben", "no asking")]
    e = pick(ben, lambda e: episode_has(ben, e, early_takeover=True, outcome=SUCCESS))
    replay_gif(ben, e, "can", f"Ben, no asking (step {ben.first[e]:,}): he takes over within the first second of the episode",
               f"{FIGURES}/11_replay_ben_no_asking_early_takeover.gif")
    rd = next(s for s in lift if s.spec.method == "Reward-DAgger-style")
    e = pick(rd, lambda e: episode_has(rd, e, request=True, takeover=True, outcome=SUCCESS), after=3000)
    replay_gif(rd, e, "lift", f"Ben, Lift, Reward-DAgger-style (step {rd.first[e]:,}): the robot asks, he takes the episode over and finishes it",
               f"{FIGURES}/11_replay_lift_reward_dagger_handover.gif")


if __name__ == "__main__":
    main()
