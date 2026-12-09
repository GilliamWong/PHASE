"""The rendered scenes (render_scenes.py) and the projection of stored world positions onto them, with numpy only;
and the drawing of a session's hand paths over a scene.

Projection: a MuJoCo camera looks along its own -z axis, with x to the right and y up in the image; cam_xmat's
columns are those axes in world coordinates. A world point p sits at d = R^T (p - camera position) in the camera's
frame, and lands at column W/2 + f d_x / (-d_z), row H/2 - f d_y / (-d_z) of the frame as render_camera returns it
(MuJoCo's buffer flipped upright), with f = (H/2) / tan(fovy/2) in pixels. render_scenes.py stores robosuite's own
projection of two points per view; check_projection() compares the two.
"""
import json

import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

import style

SCENE = "results/visualizations/data/scene"


def load_view(task: str, view: str) -> tuple:
    """The frame (H x W x 3, uint8) and the camera record of one task's view."""
    record = json.load(open(f"{SCENE}/{task}_cameras.json"))
    return np.asarray(Image.open(f"{SCENE}/{task}_{view}.png").convert("RGB")), record["views"][view], record


def project(points: np.ndarray, camera: dict) -> np.ndarray:
    """World points (..., 3) in metres -> pixel (column, row) in the camera's frame (..., 2)."""
    rotation, position = np.array(camera["xmat"]), np.array(camera["pos"])
    d = (np.asarray(points, float) - position) @ rotation  # = R^T (p - position), row-wise
    size = camera["size"]
    f = (size / 2) / np.tan(np.radians(camera["fovy"]) / 2)
    depth = -d[..., 2]
    return np.stack([size / 2 + f * d[..., 0] / depth, size / 2 - f * d[..., 1] / depth], axis=-1)


def check_projection(record: dict) -> dict:
    """Per view: pixel distances of this projection from robosuite's (object start, hand start), and from the centroids
    of the object's and the fingers' visible pixels."""
    out = {}
    starts = np.array([record["object_start"], record["hand_start"]])
    for view, camera in record["views"].items():
        mine = project(starts, camera)
        theirs = np.array(camera["robosuite_pixels_object_hand"], float)[:, ::-1]  # robosuite gives (row, column)
        cent = camera["centroids"]
        out[view] = dict(
            vs_robosuite_px=np.linalg.norm(mine - theirs, axis=1).round(2).tolist(),
            object_vs_its_pixels_px=round(float(np.linalg.norm(mine[0] - np.array(cent["object"][:2]))), 1) if cent["object"] else None,
            hand_vs_finger_pixels_px=round(float(np.linalg.norm(mine[1] - np.array(cent["fingers"][:2]))), 1) if cent["fingers"] else None,
        )
    return out


def dimmed(image: np.ndarray, amount: float = 0.45) -> np.ndarray:
    """The frame blended toward white, so drawn paths stand out."""
    return (image * (1 - amount) + 255 * amount).astype(np.uint8)


def greyed(image: np.ndarray, amount: float = 0.3) -> np.ndarray:
    """The frame in grey, blended toward white: for GIFs, whose 256-colour palettes otherwise go to the photograph and
    wash out the drawn colours."""
    grey = image @ np.array([0.299, 0.587, 0.114])
    return np.repeat((grey * (1 - amount) + 255 * amount)[..., None], 3, axis=2).astype(np.uint8)


def path_segments(s, camera: dict, steps=None) -> tuple:
    """Pixel segments between consecutive steps of the same episode, and each segment's kind: 0 robot, 1 request
    showing (robot in control), 2 the person's step (in control, or the episode handed over to them)."""
    steps = np.arange(len(s.ep) - 1) if steps is None else np.asarray(steps)
    steps = steps[(steps + 1 < len(s.ep))]
    steps = steps[s.ep[steps] == s.ep[steps + 1]]
    pixels = project(s.hand, camera)
    segments = np.stack([pixels[steps], pixels[steps + 1]], axis=1)
    kind = np.zeros(len(steps), int)
    if s.asked is not None:
        kind[s.asked[steps]] = 1
    kind[s.person_owned[steps]] = 2
    return segments, kind, steps


def draw_paths(ax, s, camera: dict, steps=None, alpha=(0.07, 0.35, 0.14), widths=(0.8, 1.3, 1.1)):
    """Hand paths: robot steps grey, request steps aqua, the person's steps in the method's colour."""
    segments, kind, _ = path_segments(s, camera, steps)
    colors = ("#7a7a7a", style.REQUEST, style.METHOD_COLORS[s.spec.method])
    for k in (0, 1, 2):
        m = kind == k
        if m.any():
            ax.add_collection(LineCollection(segments[m], colors=colors[k], alpha=alpha[k], linewidths=widths[k],
                                             capstyle="round", zorder=2 + k))
