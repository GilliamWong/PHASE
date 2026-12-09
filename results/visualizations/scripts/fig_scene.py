"""Figures 8 and 9: the intervention data seen through the simulator's cameras. Figure 8 checks the projection of
stored positions onto the rendered frames; figure 9 draws every episode's hand path over the scene (robot steps grey,
request steps aqua, the person's steps in the method's colour), no asking beside asking for each person (Can) and
the four methods side by side (Lift).  numpy, matplotlib and Pillow; needs render_scenes.py's frames.
  python results/visualizations/scripts/fig_scene.py
Writes results/visualizations/figures/8_projection_check.png, 9_scene_paths_can_<person>.png, 9_scene_paths_lift.png,
and data/scene_summary.txt (the numbers the titles and the README quote).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import scene
import style
from live_sessions import DATA, ENDED_WITH_T, FIGURES, PEOPLE, SUCCESS, TIME_LIMIT, load_all, load_lift
from scene import check_projection, dimmed, draw_paths, load_view, project

VIEW_NAMES = {"person": "the person's view (live window)", "birdview": "from above", "sideview": "from the side"}
VIEWS = {"can": ("person", "birdview"), "lift": ("person", "sideview")}


def crop_box(sessions, task, view, margin=40):
    """A square-ish pixel box holding 99% of the hand positions of the task's sessions, plus a margin."""
    _, camera, record = load_view(task, view)
    pts = np.concatenate([project(s.hand, camera) for s in sessions] + [project(np.array([record["object_start"]]), camera)])
    lo, hi = np.percentile(pts, 0.5, axis=0) - margin, np.percentile(pts, 99.5, axis=0) + margin
    size = camera["size"]
    return max(lo[0], 0), min(hi[0], size), max(lo[1], 0), min(hi[1], size)


def show(ax, image, box):
    ax.imshow(image, extent=(0, image.shape[1], image.shape[0], 0), zorder=0)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[3], box[2])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def mark_events(ax, s, camera, ring=True):
    """Takeover starts (dots in the method's colour) and failed episodes' ends (x: ended with T; square: time limit)."""
    starts = project(s.hand[s.takeover_start], camera)
    ax.scatter(starts[:, 0], starts[:, 1], s=13, color=style.METHOD_COLORS[s.spec.method], edgecolor=style.SURFACE,
               lw=0.5 if ring else 0, alpha=0.85, zorder=6)
    for outcome, marker, color in ((ENDED_WITH_T, "X", style.INK), (TIME_LIMIT, "s", style.INK_2)):
        ends = s.end[s.outcome == outcome]
        if len(ends):
            p = project(s.hand[ends], camera)
            ax.scatter(p[:, 0], p[:, 1], s=34, marker=marker, color=color, edgecolor=style.SURFACE, lw=0.7, zorder=7)


def legend_handles(methods):
    handles = [Line2D([], [], color="#7a7a7a", lw=1.5, label="hand path, robot in control"),
               Line2D([], [], color=style.REQUEST, lw=2, label="request showing")]
    handles += [Line2D([], [], color=style.METHOD_COLORS[m], lw=2, label=f"person in control ({m})") for m in methods]
    handles += [Line2D([], [], marker="o", ls="", color=style.INK_2, markeredgecolor=style.SURFACE, label="takeover start (dot in the same colour)"),
                Line2D([], [], marker="X", ls="", color=style.INK, markeredgecolor=style.SURFACE, markersize=8, label="hand where an episode ended with T"),
                Line2D([], [], marker="s", ls="", color=style.INK_2, markeredgecolor=style.SURFACE, label="hit the time limit")]
    return handles


def projection_check(can_sessions, lift_sessions):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6))
    panels = (("can", "person"), ("can", "birdview"), ("lift", "person"), ("lift", "sideview"))
    goal_points = np.concatenate([s.nxt[s.end[s.outcome == SUCCESS]][:, s.layout.object] for s in can_sessions])
    lift_points = np.concatenate([s.nxt[s.end[s.outcome == SUCCESS]][:, s.layout.object] for s in lift_sessions])
    for ax, (task, view) in zip(axes, panels):
        image, camera, record = load_view(task, view)
        sessions = can_sessions if task == "can" else lift_sessions
        box = crop_box(sessions, task, view, margin=60)
        show(ax, image, box)
        check = check_projection(record)[view]
        rest = project(goal_points if task == "can" else lift_points, camera)
        ax.scatter(rest[:, 0], rest[:, 1], s=5, color=style.REQUEST, alpha=0.5, lw=0, zorder=3)
        obj, hand = project(np.array([record["object_start"], record["hand_start"]]), camera)
        ax.scatter(*obj, s=260, facecolor="none", edgecolor=style.ASKING, lw=2, zorder=5)
        ax.scatter(*hand, s=200, marker="+", color=style.NO_ASKING, lw=2.5, zorder=5)
        cent = camera["centroids"]
        for key in ("object", "fingers"):
            if cent[key]:
                ax.scatter(cent[key][0], cent[key][1], s=14, color=style.INK, zorder=6)
        name = "can" if task == "can" else "cube"
        ax.set_title(f"{task.capitalize()}, {VIEW_NAMES[view]}", color=style.INK, pad=26)
        ax.text(0, 1.01, f"{name} start: {check['object_vs_its_pixels_px']} px from its pixels' centre\n"
                f"robosuite's projection: within {max(check['vs_robosuite_px']):.1f} px",
                transform=ax.transAxes, fontsize=8.5, color=style.INK_2, va="bottom")
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=style.ASKING, markersize=12, markeredgewidth=2,
                      label="projected object start (can or cube)"),
               Line2D([], [], marker="+", ls="", color=style.NO_ASKING, markersize=12, markeredgewidth=2.5, label="projected hand start (gripper site)"),
               Line2D([], [], marker="o", ls="", color=style.INK, markersize=4, label="centre of the object's / fingers' visible pixels (segmentation render)"),
               Line2D([], [], marker="o", ls="", color=style.REQUEST, markersize=4,
                      label="projected object at the end of every successful episode (Can: should fall in the bin; Lift: above the table)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(top=0.78, bottom=0.17, wspace=0.05)
    fig.suptitle("The stored positions land where the simulator draws them", x=0.01, y=0.99, ha="left", fontsize=14, fontweight="semibold")
    fig.text(0.01, 0.92, "Every episode starts from the same placement, and a fresh env's first state equals each session's first stored "
             "state exactly, so one rendered frame per task is the scene behind every path.", ha="left", va="top", fontsize=10,
             color=style.INK_2)
    path = f"{FIGURES}/8_projection_check.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def human_line(s):
    owned = int(s.person_owned.sum())
    extra = f" ({owned:,} with the handed-over steps)" if owned != int(s.human.sum()) else ""
    n_out = {k: int((s.outcome == k).sum()) for k in (SUCCESS, ENDED_WITH_T, TIME_LIMIT)}
    return (f"{len(s.takeover_start)} takeovers, {int(s.human.sum()):,} human steps{extra}; {len(s.first)} episodes: "
            f"{n_out[SUCCESS]} succeeded, {n_out[ENDED_WITH_T]} T, {n_out[TIME_LIMIT]} time limit")


def framed_axes(boxes, cols, panel_width, top_in=1.25, title_in=0.55, gap_in=0.15, bottom_in=0.75):
    """A figure whose panel rows keep their crop boxes' aspect ratios; returns the figure and a rows x cols array of axes."""
    heights = [panel_width * (b[3] - b[2]) / (b[1] - b[0]) for b in boxes]
    fig_h = top_in + title_in + sum(heights) + gap_in * (len(heights) - 1) + bottom_in
    fig_w = panel_width * cols + 0.5 + 0.06 * (cols - 1)
    fig = plt.figure(figsize=(fig_w, fig_h))
    axes = np.empty((len(boxes), cols), object)
    y = fig_h - top_in - title_in
    for r, h in enumerate(heights):
        for c in range(cols):
            left = 0.5 + c * (panel_width + 0.06)
            axes[r, c] = fig.add_axes([left / fig_w, (y - h) / fig_h, panel_width / fig_w, h / fig_h])
        y -= h + gap_in
    return fig, axes, fig_h


def paths_figure(sessions, task, title, subtitle, path, order_names=None):
    views = VIEWS[task]
    cols = len(sessions)
    boxes = [crop_box(sessions, task, view) for view in views]
    fig, axes, fig_h = framed_axes(boxes, cols, 6.4 if cols == 2 else 4.3)
    for r, view in enumerate(views):
        image, camera, _ = load_view(task, view)
        box = boxes[r]
        for c, s in enumerate(sessions):
            ax = axes[r, c]
            show(ax, dimmed(image), box)
            draw_paths(ax, s, camera)
            mark_events(ax, s, camera)
            if r == 0:
                order = order_names[s.spec.order] if order_names else ("ran first" if s.spec.ran_first else "ran second")
                ax.set_title(f"{s.spec.person}, {s.spec.method} ({order})", color=style.INK, pad=30)
                ax.text(0, 1.01, human_line(s), transform=ax.transAxes, fontsize=8.5, color=style.INK_2, va="bottom", wrap=True)
            if c == 0:
                ax.text(-0.02, 0.5, VIEW_NAMES[view], transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, color=style.INK_2)
    methods = [s.spec.method for s in sessions]
    fig.legend(handles=legend_handles(methods), loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, y=1 - 0.15 / fig_h, ha="left", va="top", fontsize=14, fontweight="semibold")
    fig.text(0.01, 1 - 0.6 / fig_h, subtitle, ha="left", va="top", fontsize=10, color=style.INK_2)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def scene_facts(can_sessions, lift_sessions):
    """The numbers the scene figures' titles and the README quote: data/scene_summary.txt."""
    lines = ["Projection check (pixels; frames are 720 px): this projection vs robosuite's for the object and hand start; "
             "object start vs its visible pixels' centre; hand start vs the fingers' visible pixels' centre"]
    for task in ("can", "lift"):
        _, _, record = load_view(task, "person")
        lines.append(f"  {task}: a fresh env's first state vs the sessions' first stored state, largest difference "
                     f"{record['reset_obs_vs_stored_first_obs_max_abs_diff']}; object/hand entries vs the simulator's body/site "
                     f"positions {record['object_obs_vs_body_xpos']:.1e} / {record['hand_obs_vs_eef_site']:.1e} m")
        for view, check in check_projection(record).items():
            lines.append(f"    {view}: {check}")
    lines.append("Can: where episodes ended with T, and the carry route")
    for s in can_sessions:
        e = np.flatnonzero(s.outcome == ENDED_WITH_T)
        bin_side = s.can[s.end[e], 1] > 0
        mid = s.held & (np.abs(s.can[:, 1]) < 0.15)  # the can held, about halfway from its start to the bin
        lines.append(f"  {s.spec.person} {s.spec.method}: T endings {len(e)}, can on the bin side {int(bin_side.sum())} "
                     f"(still lifted {int((bin_side & s.lifted[s.end[e]]).sum())}), can lying over {int(s.can_lying[s.end[e]].sum())}; "
                     f"hand x halfway through the carry: person {np.median(s.hand[mid & s.human, 0]) * 100:.0f} cm, "
                     f"robot {np.median(s.hand[mid & ~s.human, 0]) * 100:.0f} cm")
    lines.append("Lift (Ben, in the order he ran them): episodes, outcomes, takeovers, human steps, median episode length, "
                 "median hand travel per episode")
    for s in lift_sessions:
        done = range(len(s.first) - 1)  # the last episode is unfinished
        travel = np.median([np.abs(np.diff(s.hand[s.first[e]:s.end[e] + 1], axis=0)).sum() for e in done])
        lines.append(f"  {s.spec.order}. {s.spec.method}: {len(s.first)} episodes, {int((s.outcome == SUCCESS).sum())} succeeded, "
                     f"{int((s.outcome == ENDED_WITH_T).sum())} T, {int((s.outcome == TIME_LIMIT).sum())} time limit; "
                     f"{len(s.takeover_start)} takeovers, {int(s.human.sum()):,} human steps ({int(s.person_owned.sum()):,} with "
                     f"handed-over steps); {np.median(s.length[:-1]):.0f} steps per episode; {travel:.2f} m"
                     + (f"; {len(s.request_start)} requests" if s.asked is not None else ""))
    open(f"{DATA}/scene_summary.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# Takeaways, from scene_facts' numbers.
CAN_TITLES = {
    "William": "William: without asking, 21 of his 24 T endings came with the can on the bin side (crosses on the right); "
               "with asking, 7 of 14",
    "David": "David: most of his T endings came with the can knocked over near its start (24 of 42 without asking, 21 of 29 with)",
    "Ben": "Ben: without asking his takeovers start under the arm, and his carries swing about 8 cm wider, a route the robot copied",
}


def main():
    style.setup()
    can = load_all()
    lift = load_lift()
    projection_check(can, lift)
    scene_facts(can, lift)
    by = {(s.spec.person, s.spec.asking): s for s in can}
    for person in PEOPLE:
        paths_figure([by[(person, False)], by[(person, True)]], "can", CAN_TITLES[person],
                     "Every episode's hand path over the rendered scene (the arm and the can are drawn at their start). Grey: the "
                     "robot; aqua: a request showing; orange or blue: the person.", f"{FIGURES}/9_scene_paths_can_{person.lower()}.png")
    order_names = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    paths_figure(lift, "lift", "Lift, Ben: help is a short stroke down to the cube; in the Reward-DAgger-style session the "
                 "hand wanders (2.6 m per episode, against about 0.55 m)",
                 "Every episode's hand path over the rendered scene (the arm and the cube at their start), 10,000 steps per "
                 "session, in the order Ben ran them.", f"{FIGURES}/9_scene_paths_lift.png", order_names)


if __name__ == "__main__":
    main()
