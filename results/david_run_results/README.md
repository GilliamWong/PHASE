# David's live Can sessions

Your sessions go in `sessions/` here. They repeat William's pair (see `../william_run_results/README.md`) with a
different intervener, so they must use exactly the same code and settings.

## Before you start

1. Get the code: `git fetch origin` and `git checkout phase-dev3` (the sessions were defined at tag
   `live-v2-2026-12-08`; later commits on the branch must not change these settings).
2. Set up the environment as in `SETUP.md` ("Install"). The first run downloads the Can dataset.
3. Run everything from the repository root.
4. Practice the controls first (about 3 minutes; this run is not part of the results and is not committed):

```
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --bc_per_cloned_row --gripper_intended --max_steps=3000 --checkpoint_interval=3000 --eval_episodes=1 --run_name=practice --log_dir=practice_runs
```

## Controls

| Key | Does |
|---|---|
| W / S | move away from / toward the camera |
| A / D | move left / right on the main view |
| R / F | move up / down |
| Shift (hold) | move faster |
| Space | close / open the gripper |
| E or Enter | hand control back to the robot (it also comes back by itself when you let go of the keys) |
| T or Backspace | give up on this episode (it ends as a failure) |
| P | pause |
| 1 - 4 | playback speed of the robot's steps: **do not press these** (stay at real time) |

Pressing a movement key or Space takes over from the robot. The status line turns red while you control.
The gripper cannot be turned.

## The two sessions, in this order

Suggested order for you: **asking first, then no asking** (the order alternates between people, so that
practice does not favour one method). Take a break between them; close the window to end a session early.

Asking:

```
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --bc_per_cloned_row --gripper_intended --ask_stall=30 --ask_drop=0.5 --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_stuck_v2 --log_dir=results/david_run_results/sessions
```

No asking:

```
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --bc_per_cloned_row --gripper_intended --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_bcall_v2 --log_dir=results/david_run_results/sessions
```

In the asking session the robot shows a red "Help me!" box when it thinks it is stuck. Answer it, or ignore it,
as you judge; you can also take over without being asked.

## Rules (the same in both sessions)

1. Run to 30,000 steps (about 25-30 minutes). There is usually a weak stretch around 2,000-8,000 steps: keep
   going.
2. Real-time playback the whole time (do not press 1-4).
3. Take over when you judge the robot is stuck or about to fail; hand back when you are done.
4. Press T only when the can cannot be recovered (out of reach, or lying where the gripper cannot take it), not
   because the robot is slow.
5. Do not pause for long inside a session.

## Afterwards

Each session creates a folder in `sessions/` with its settings, training log, every step (`buffer/`) and
checkpoints. Only the last checkpoint (`step_0030000.pt`) is committed; `results/.gitignore` leaves the others on
your machine (if a session stopped early, add its last checkpoint with `git add -f`). Then:

```
git add results/david_run_results
git commit -m "David's live Can sessions"
git push origin phase-dev3
```

To compare your two sessions:

```
python results/william_run_results/analysis/scripts/live_efficiency.py results/david_run_results/sessions "live_*"
python results/william_run_results/analysis/scripts/pair_analysis_np.py results/david_run_results/sessions/<no-asking session> results/david_run_results/sessions/<asking session> "no asking" "asking"
```
