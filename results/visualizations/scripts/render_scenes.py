"""Renders each task's scene once, at the start placement every episode of the live sessions shares (--fixed_start,
seed 42), from the simulator's cameras, and saves each camera's pose and field of view so that stored positions can
be projected onto the frames later with numpy alone (scene_views.py). Uses the simulator (no torch).

Run from the repository root, with no live session open (the script checks and refuses otherwise):
  python results/visualizations/scripts/render_scenes.py
Writes results/visualizations/data/scene/<task>_<view>.png and <task>_cameras.json.

Views: "person" is the main camera as the live window shows it (rlpd/live.py LiveHuman._frame_main_view: agentview
raised 0.25 m along its up direction, pulled back 0.3 m along its backward direction, 60 degree field of view);
"agentview" is the task's camera unchanged; "birdview" looks straight down. The env is built as rlpd.train.make_env
builds it (RobomimicEnv with the session's settings; the episode-statistics wrapper it adds does not matter here).
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, ".")  # the repository root, for rlpd
from rlpd.env import RobomimicEnv, download_dataset, read_env_args
from rlpd.live import MAIN_CAMERA, MAIN_FOVY, MAIN_PULL_BACK, MAIN_RAISE

OUT = "results/visualizations/data/scene"
SIZE = 720  # pixels, square (render_camera's frames are square)
# One session per task supplies the settings (every session of a task shares them) and the first stored state.
TASKS = {
    "can": "results/william_run_results/sessions/live_norot_fixed_can_bcall_v2_can_mh_s42_20261208-163112",
    "lift": "results/ben_run_results/lift_sessions/live_norot_fixed_lift_bcall_v2_lift_ph_s42_20261208-213439",
}
# Where the object and the hand are in the flattened observation (rlpd/env.py OBS_KEYS; rlpd/phase.py features).
LAYOUT = {"can": dict(obs=23, object=slice(7, 10), hand=slice(14, 17)),
          "lift": dict(obs=19, object=slice(0, 3), hand=slice(10, 13))}
OBJECT_BODY = {"can": "Can_main", "lift": "cube_main"}


def live_session_running() -> bool:
    """Is a live keyboard session (rlpd.train with gate=live) running on this machine?"""
    command = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { $_.CommandLine -match "
               "'rlpd\\.train' -and $_.CommandLine -match 'gate=live' } | Measure-Object | ForEach-Object { $_.Count }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, check=True)
    return int(out.stdout.strip() or 0) > 0


def first_stored_obs(folder: str, size: int) -> np.ndarray:
    sys.path.insert(0, os.path.dirname(__file__))
    from live_sessions import read_buffer
    return read_buffer(folder)[0, :size]


def camera_record(env, name: str) -> dict:
    sim = env.sim
    cam = sim.model.camera_name2id(name)
    return dict(pos=np.array(sim.data.cam_xpos[cam]).tolist(), xmat=np.array(sim.data.cam_xmat[cam]).reshape(3, 3).tolist(),
                fovy=float(sim.model.cam_fovy[cam]), size=SIZE)


def pixel_centroids(env, name: str, task: str) -> dict:
    """Centroids (column, row) of the object's and of the fingers' visible pixels, from a segmentation render (flipped
    like render_camera's frames), to check the projection against."""
    sim = env.sim
    seg = sim.render(width=SIZE, height=SIZE, camera_name=name, segmentation=True)[::-1]
    geom_ids = seg[..., 1] if seg.ndim == 3 else seg
    body_of_geom = sim.model.geom_bodyid
    names = [sim.model.body_id2name(b) or "" for b in range(sim.model.nbody)]
    object_geoms = [g for g in range(sim.model.ngeom) if names[body_of_geom[g]] == OBJECT_BODY[task]]
    finger_geoms = [g for g in range(sim.model.ngeom) if "finger" in names[body_of_geom[g]].lower()]
    out = {}
    for key, geoms in (("object", object_geoms), ("fingers", finger_geoms)):
        rows, cols = np.nonzero(np.isin(geom_ids, geoms))
        out[key] = [float(cols.mean()), float(rows.mean()), int(len(rows))] if len(rows) else None
    return out


def record_view(env, task: str, view: str, camera: str, record: dict) -> dict:
    """Saves the frame and returns the camera's pose, field of view, the segmentation centroids, and robosuite's own
    projection of the object's and the hand's start (to check scene_views.py's projection against)."""
    from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
    Image.fromarray(env.render_camera(camera, SIZE)).save(f"{OUT}/{task}_{view}.png")
    matrix = get_camera_transform_matrix(env.sim, camera, SIZE, SIZE)
    points = np.array([record["object_start"], record["hand_start"]])
    return dict(camera_record(env, camera), camera=camera, centroids=pixel_centroids(env, camera, task),
                robosuite_pixels_object_hand=project_points_from_world_to_camera(points, matrix, SIZE, SIZE).tolist())


def main():
    if live_session_running():
        sys.exit("a live session is running: not rendering now")
    os.makedirs(OUT, exist_ok=True)
    for task, folder in TASKS.items():
        config = json.load(open(folder + "/config.json"))
        env = RobomimicEnv(read_env_args(download_dataset(config["dataset"])), config["horizon"], config["success_reward"],
                           render_mode="rgb_array", rotation=config["rotation"],
                           fixed_start_seed=config["seed"] if config["fixed_start"] else None,
                           give_up_penalty=config["give_up_penalty"], rotation_actions=config["rotation_actions"])
        obs, _ = env.reset(seed=config["seed"])
        layout = LAYOUT[task]
        stored = first_stored_obs(folder, layout["obs"])
        sim = env.sim
        object_pos = np.array(sim.data.body_xpos[sim.model.body_name2id(OBJECT_BODY[task])])
        eef_pos = np.array(sim.data.site_xpos[env._env.robots[0].eef_site_id["right"]])
        record = dict(
            task=task, settings_from=folder,
            reset_obs_vs_stored_first_obs_max_abs_diff=float(np.abs(obs - stored).max()),
            object_obs_vs_body_xpos=float(np.abs(obs[layout["object"]] - object_pos).max()),
            hand_obs_vs_eef_site=float(np.abs(obs[layout["hand"]] - eef_pos).max()),
            object_start=obs[layout["object"]].tolist(), hand_start=obs[layout["hand"]].tolist(),
            cameras=[sim.model.camera_id2name(c) for c in range(sim.model.ncam)], views={},
        )
        views = [v for v in ("agentview", "birdview", "frontview", "sideview") if v in record["cameras"]]
        for view in views:
            record["views"][view] = record_view(env, task, view, view, record)
        # The live window's main view.
        cam = sim.model.camera_name2id(MAIN_CAMERA)
        rotation = np.array(sim.data.cam_xmat[cam]).reshape(3, 3)
        sim.model.cam_pos[cam] += MAIN_RAISE * rotation[:, 1] + MAIN_PULL_BACK * rotation[:, 2]
        sim.model.cam_fovy[cam] = MAIN_FOVY
        sim.forward()
        record["views"]["person"] = record_view(env, task, "person", MAIN_CAMERA, record)
        json.dump(record, open(f"{OUT}/{task}_cameras.json", "w"), indent=1)
        print(task, {k: record[k] for k in ("reset_obs_vs_stored_first_obs_max_abs_diff", "object_obs_vs_body_xpos", "hand_obs_vs_eef_site")},
              "views", list(record["views"]))
        env.close()


if __name__ == "__main__":
    main()
