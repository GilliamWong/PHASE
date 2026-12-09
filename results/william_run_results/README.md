# William's live Can sessions (December 8, 2026)

Two 30,000-step sessions on Can, run one after the other with the same settings except asking:
first **no asking** (16:31), then **asking** (17:05). The intervener was William, at the keyboard.

## Code and settings

- Code: branch `phase-dev3`, tag `live-v2-2026-12-08`.
- Task: `can/mh` demos, no gripper rotation, the same start position every episode (seed 42), 400-step episodes.
- Learning: RLPD with every human step cloned (constant-strength cloning), half of each batch from the dataset demos.
- The robot's action is four numbers: position and gripper. While training, the robot sends its intended gripper
  command (open or closed) rather than a noisy sample; the arm still explores.
- Asking: the robot shows "Help me!" when its own critic's value of its state has not improved for 30 steps, or
  has fallen 0.5 below its best for 3 steps. A request stays up for at least 20 steps unless answered. These
  thresholds were chosen by replaying the rule on the no-asking session's critic
  (`analysis/outputs/ask_threshold_replay_on_no_asking.txt`).

Commands, run from the repository root:

```
# no asking
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --bc_per_cloned_row --gripper_intended --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_bcall_v2 --log_dir=D:/599J_runs

# asking
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --bc_per_cloned_row --gripper_intended --ask_stall=30 --ask_drop=0.5 --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_stuck_v2 --log_dir=D:/599J_runs
```

Rules followed in both sessions: real-time playback throughout, run to 30,000 steps, end an episode (T) only when
the can cannot be recovered.

## Results

| | No asking | Asking |
|---|---|---|
| Human steps in 30,000 | 4,445 | **2,310** (-48%) |
| Episode success, steps 20,000-30,000 | 87% | **91%** |
| Episode success per 10,000 steps | 61 / 90 / 87% | 84 / 94 / 91% |
| Takeovers | 66 | 51 |
| Episodes ended by the person | 24 | 14 |
| First success with no takeover | step 4,763 | step 2,589 |
| Robot drops per 1,000 steps holding the can | 1.7 | 0.8 |
| No-person success at 20 / 22 / 24 / 26 / 28 / 30k (30 episodes each) | 93 / 93 / 83 / 97 / 80 / 87% | 87 / 87 / 97 / 90 / 73 / 73% |
| No-person time to success | 9.9-11.1 s | 8.6-9.1 s |

Asking: 90 requests (42, 26, 22 per 10,000 steps); 51% answered by a takeover, 14% by ending the episode, 34%
left alone; 92% of takeovers came within 40 steps after a request.

How long the robot takes (successful episodes with no takeover, mean seconds per 10,000 steps):
no asking 13.3 / 11.5 / 10.8 s, asking 12.0 / 10.0 / 9.1 s. After 20,000 steps: reach and lift 5.9 s against
4.8 s, carry and place 5.0 s against 4.3 s.

Takeovers (median length in steps per 10,000 steps): no asking 70 / 42 / 40, asking 36 / 40 / 28; whole session
52 against 36 (20 steps = 1 s). About 85% of takeovers start before the can is lifted, in both sessions.

Takeover overlap (places within 5 cm): takeovers with another near them 52% (no asking) and 55% (asking); average
number of near takeovers 1.3 and 2.2; help needed again near the same place within 20 episodes 23% and 35%;
55% of the asking takeovers start near some no-asking takeover. Asking concentrated the help in fewer places,
with shorter takeovers that were repeated more often.

## RLIF on Can (penalty 10), Dec 9

`sessions/live_norot_fixed_can_rlif10_v2_can_mh_s42_20261209-031543`, same start and settings, run after the two
sessions above. 124 episodes, 94 successes, 23,278 human steps (78% of all steps; a takeover in every episode):
4.0 successes per 1,000 human steps, against 21.8 (no asking) and 53.7 (asking). No-person success at 20 / 22 / 24 /
26 / 28 / 30k: 0% at every checkpoint (`checkpoint_eval_30ep_no_person.csv`). See `../BASELINES.md` for the setup.

## What these two sessions do not establish

- One pair: two earlier no-asking sessions (older settings) differed from each other by about 2,000 human steps.
- Order: asking ran second, when the intervener had more practice. The next pair should run asking first.
- The intervener knew which session was which (a visible request cannot be hidden).
- One start position.
- The asking robot was less reliable on its own at the last two checkpoints (73% against 80-87%); with 30
  episodes per checkpoint that is within noise.

## Contents

- `sessions/<session>/`
  - `config.json`: every setting of the run.
  - `events.out.tfevents.*`: the TensorBoard training log (`tensorboard --logdir sessions`).
  - `buffer/step_*.pt`: every step of the session (state, action, reward, who acted, ...), one file per 2,000
    steps (concatenate them in order); the analysis scripts read them with numpy.
  - `checkpoints/step_0030000.pt`: the final networks and optimizer states. Only the last checkpoint is in git;
    the other 15 (every 2,000 steps) are on William's machine in `D:/599J_runs/<session>/checkpoints`.
  - `checkpoint_eval_30ep_no_person.csv`: rollouts of the saved policy with no person (from `final_eval.py`).
  - Asking session only: `asks.npy` and `asks.csv`, one row per step (step, rule fired, request showing, unused,
    person in control).
- `analysis/scripts/`: the analysis scripts (run from the repository root; see each file's first lines).
- `analysis/outputs/`: their output on these two sessions.
- `audit_log_2026-12-08.md`: the day's audit of the live setup and the problems found and fixed. Its commands
  for the earlier settings are superseded by the ones above.

| Output | Script | What it shows |
|---|---|---|
| `comparison_table.txt` | `live_efficiency.py sessions "live_*"` | Human steps, success, takeovers, first untouched success |
| `comparison_with_earlier_sessions.txt` | `live_efficiency.py` | The same for every live Can session (older settings) |
| `pair_analysis.txt` | `pair_analysis_np.py NO_ASKING ASKING` | Time to complete, takeover length and place, overlap |
| `takeover_overlap.txt` | `intervention_overlap_np.py` (with `RUNS_DIR`) | Repeat, recurrence and rescue rates of takeovers |
| `drops.txt` | `drop_count_np.py` (with `RUNS_DIR`) | Real drops of the can by the robot |
| `drops_by_intent.txt` | `drop_true.py SESSION` | Drops split by what the policy intended (needs all checkpoints) |
| `pickup_and_release.txt` | `who_does_what_np.py` (with `RUNS_DIR`) | Who picks the can up; where each side lets go |
| `audit_checks.txt` | `live_audit.py SESSION` | Checks that the session ran as configured |
| `action_noise.txt` | `noise_check.py SESSION 30000` | How noisy the robot's actions are |
| `ask_threshold_replay_on_no_asking.txt` | `ask_retune.py SESSION` | The asking rule replayed with other thresholds (needs all checkpoints) |
| `checkpoint_eval_30ep_no_person.csv` (per session) | `final_eval.py SESSION 30 STEP` | Success and time with no person (needs that checkpoint) |

`RUNS_DIR` is the folder holding the session folders, for example
`RUNS_DIR=results/william_run_results/sessions python results/william_run_results/analysis/scripts/drop_count_np.py "live_*"`.

In `drops_by_intent.txt`, "opened only through noise" cannot happen in these sessions (the gripper command sent
is the intended one); those cases are drops where the policy had changed since the checkpoint before the drop.
