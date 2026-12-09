# Baselines: RLIF and Reward-DAgger-style

Both run in the same live setup as our two methods: Can (`can/mh` demos), no gripper rotation, the same start
position every episode, 400-step episodes, a four-number action (position, gripper), the robot's intended gripper
command, the same networks, update rate (10 updates per step), batch size and fixed temperature as our sessions.
Only the parts that define each method differ. Code: branch `phase-dev3`.

## RLIF

Luo, Dong, Zhai, Ma and Levine, "RLIF: Interactive Imitation Learning as Reinforcement Learning", ICLR 2024
([arXiv 2311.12996](https://arxiv.org/abs/2311.12996)). The person's decision to intervene is the reward; the
robot learns by reinforcement learning (RLPD, as in the paper) to avoid needing it.

As in the paper:
- The robot's transition just before each takeover gets reward -1; every other transition gets 0
  (`--rlif_penalty=1`).
- The task's success reward is not used; the demos' rewards are all 0 (`--success_reward=0`).
- Every transition is stored, the person's included. Nothing is cloned.
- Off-policy actor-critic with demos in half of each batch (RLPD).
- The person takes over whenever they judge it necessary and hands back by letting go, as in the paper's
  real-robot setup (a 3D mouse there, the keyboard here).

Our choices where the paper is silent or differs:
- Ending an episode with T is treated as an intervention: the robot's step at which the person gives up gets -1.
  If the person is already in control, the takeover itself was charged.
- A success still ends the episode.
- The update rate and temperature are those of our other sessions (the paper used RLPD with an update rate of 4
  on its real robot and does not state the temperature), so the methods differ only in what defines them.
- Rhea's standalone RLIF (branch `rlif`) runs the paper's simulated rounds with simulated supervisors; this version
  runs inside our training loop so it can be used live and with the same settings as everything else. Both put the
  -1 on the robot's transition before the takeover and zero the demos' rewards.

## Reward-DAgger-style

Li, Korkmaz and Biyik, "Reward-DAgger: Robot-Gated Interactive Imitation Learning with General-Purpose
Progress-Based Reward Models", 2026 ([arXiv 2610.04054](https://arxiv.org/abs/2610.04054)). A progress model
scores how far the task has come; when the score stops rising, the robot asks for help; a person who takes over
finishes the episode; the policy is cloned from demos and the corrections.

As in the paper:
- The request rule (Eqs. 2-4): over the last `short` steps, the rank correlation of progress with time is below
  `tau_short` and progress has dropped at least `drop_min` below the window's best; or over the last `long` steps
  the rank correlation is below `tau_long`.
- The rule's settings are calibrated by the paper's procedure on robot rollouts: a failed rollout should trigger it,
  a successful one not; among the settings within 0.02 of the best balanced accuracy, the one that triggers
  earliest on failures (see "Calibration" below).
- Robot-gated: the person can take over only while the robot asks (`--live_robot_gated`); T works at any time.
- Once the person takes over, the robot does not act again in that episode (`--takeover_to_end`).
- Pure cloning (no reinforcement learning in the policy: `--actor_rl_weight=0`), each batch 30% demos and 70% of
  the person's corrections (`--bc_demo_fraction=0.3`).

Adapted, because our setup has no camera images:
- **The progress model.** The paper uses Robometer-4B, a large pretrained model that reads camera images and the
  task's instruction. Here a small network is trained once, on the 300 Can demos before any live step, to predict
  how far through its demo a state is (0 at the start, 1 at the end) from the task's features (can-minus-gripper
  position, gripper width, can position; no orientation). It is frozen afterwards, as Robometer is during a run.
  How well it separates failures from successes is reported under "Calibration", next to our own asking rule on
  the same rollouts.
- **Cloning.** The paper fine-tunes a diffusion policy (or a vision-language-action model) in rounds; here the same
  small network as our other methods is trained continuously while the session runs.
- **Holding still.** The paper's expert is a policy that never pauses. When a person who has taken over lets go of
  the keys, the arm holds still and those steps are stored as the robot's, not cloned, so that keyboard pauses do
  not become actions to imitate.

When presenting, call it "Reward-DAgger-style" and list these adaptations.

## Calibration of the request rule

Script and output: `baselines/calibrate_progress_gate.py`, `baselines/gate_calibration_can.txt` (rollout data in
`baselines/gate_calibration_can_william_noask.npz`). The rollouts: 150 episodes of William's no-asking session's
policies (10 from each 2,000-step checkpoint) with no person, 98 successful and 52 failed, the paper's count of
150. The progress model tracks real progress on the successful ones (median rank correlation with time 0.95).

| Request rule on the same 150 rollouts | Balanced accuracy | Failures flagged | Successes left alone | When it fires on failures |
|---|---|---|---|---|
| Reward-DAgger-style, calibrated (50, -0.9, 0.0, 175, 0.1) | 0.95 (0.95 cross-validated) | 98% | 92% | after 55% of the 400-step time limit |
| Reward-DAgger-style, the paper's settings (75, -0.9, 0.05, 225, 0.0) | 0.91 | 83% | 99% | after 76% |
| Our asking rule (stall 30, drop 0.5) | 0.73 | 100% | 47% | earlier |

The stand-in is not a weak substitute: on these rollouts it separates failures from successes better than our own
rule, which also fires during many episodes the robot then completes. It fires later, though: on failing rollouts, after about half of
the 400-step time limit.

Lift (`baselines/gate_calibration_lift.txt`): 150 rollouts of Ben's no-asking Lift policies (30 from each of its five
checkpoints), 121 successful and 29 failed; the progress model's median rank correlation with time on successes 0.98.

| Request rule on the same 150 Lift rollouts | Balanced accuracy | Failures flagged | Successes left alone | When it fires on failures |
|---|---|---|---|---|
| Reward-DAgger-style, calibrated (50, -0.9, 0.0, 225, 0.3) | 0.98 (0.91 cross-validated) | 100% | 95% | after 51% of the time limit |
| Reward-DAgger-style, the paper's settings | 0.90 | 83% | 97% | after 66% |
| Our asking rule (stall 30, drop 0.5) | 0.78 | 100% | 56% | earlier |

With only 29 failures the Lift calibration is less certain (cross-validated folds range from 0.71 to 1.00).

## Commands

Run from `C:\Users\willi\Desktop\599J-phase-dev3` with the environment activated; replace `NAME` with the person
(william, david, rhea, ben). 30,000 steps each, with the same rules as the other sessions (real time, T only when
the can cannot be recovered).

RLIF (take over whenever you judge it necessary; there is no help box):

```
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --gripper_intended --success_reward=0 --rlif_penalty=1 --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_rlif_v2 --log_dir=results/NAME_run_results/sessions
```

Reward-DAgger-style (you can take over only when the robot asks; once you take over, finish the episode yourself):

```
python -m rlpd.train --dataset=can/mh --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --no-rotation --no-rotation_actions --fixed_start --gate=live --gripper_intended --bc_weight=1.0 --bc_loss=mse --bc_per_cloned_row --actor_rl_weight=0 --bc_demo_fraction=0.3 --progress_gate --progress_gate_short=50 --progress_gate_tau_short=-0.9 --progress_gate_drop=0.0 --progress_gate_long=175 --progress_gate_tau_long=0.1 --takeover_to_end --live_robot_gated --max_steps=30000 --checkpoint_interval=2000 --eval_episodes=1 --run_name=live_norot_fixed_can_rewarddagger_v2 --log_dir=results/NAME_run_results/sessions
```

The comparison table (`live_efficiency.py`) labels them "RLIF" and "Reward-DAgger-style".

## Variant: Reward-DAgger-style with the person's own earlier interventions as demos (added Dec 9)

On Can at seed 42 Reward-DAgger-style collapsed for William (9 of 141 episodes succeeded; 0-3% with no person): the
arm locked up reaching for the can near the box's edge before the robot asked, a T teaches a cloning-only learner
nothing, and the dataset demos it clones turn the gripper, which a rotation-off robot cannot. A rerun without the
demos (`--bc_demo_fraction=0`) showed the same behaviour at 10,000 steps.

`--bc_demo_sessions FOLDER [FOLDER ...]` clones the human steps of earlier sessions as the 30% demo share instead
(the dataset demos still train the critic and the progress model). Used with seed 133, whose can starts 0.9 cm from
the middle of the box (seed 42: 12.3 cm off centre). Two cautions when comparing: the earlier sessions' human steps
(6,756 for William's two Can sessions) are free data no other method got, so add them to its human time or present
it separately; and seed 133 is a different start from every other Can session, so asking and no asking should be run
at seed 133 too for a like-for-like comparison.

## RLIF and the reward scale (found Dec 9, after the Lift sessions)

Every method uses the same fixed entropy temperature (0.01), chosen for our methods, whose success reward is 10.
RLIF's only reward is -1 per intervention, so its values sit around -0.4 (others about +7) and the pull toward
random actions is 10-20 times stronger relative to its learning signal. In all three people's RLIF Lift sessions the
policy's entropy rose steadily (William -2.8 to +1.1, Ben -2.5 to +0.8, David -1.1 to +1.3 over 10,000 steps), while it
fell or stayed low under every other method; its critic still ranks states near the cube above those far from it, so
the direction of learning is right but swamped by noise.

The paper uses RLPD without stating its temperature (RLPD's default tunes it automatically, which would avoid this).
`--rlif_penalty=10` is equivalent to the paper's -1 with a ten-times-smaller temperature and puts RLIF's signal on
the other methods' scale; everything else stays identical. Ben's and David's RLIF Lift sessions (penalty 1) cannot be
repeated: report them as RLIF under the shared settings, which disadvantage it, next to William's rerun with
penalty 10 (his sixth Lift session, so practice favours it) and a simulated comparison of the two penalties.

Update, Dec 9: the Lift rerun with penalty 10 was not run. William instead ran RLIF on Can with penalty 10
(`live_norot_fixed_can_rlif10_v2_can_mh_s42_20261209-031543`; a penalty-1 Can session was stopped at 4,800 steps):
124 episodes, 94 successes, 23,278 human steps (78% of all steps; every episode had a takeover), so 4.0 successes
per 1,000 human steps against 21.8 without asking and 53.7 with asking. With no person, the saved policy succeeded
in 0 of 30 episodes at every checkpoint from 20k to 30k steps. Its critic overestimated: the logged Q values stayed
between about -2 and +4 although every reward was 0 or -10. Even on the shared reward scale, RLIF did not learn the
task here.
