# Setup

This code base started from [ikostrikov/rlpd](https://github.com/ikostrikov/rlpd)
(JAX) and is now a PyTorch port of it, trimmed to what this project uses. It
runs on the GPU on native Windows and on Linux (tested on an RTX 5070 Ti).

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/). Torch comes from PyTorch's
CUDA index; pick the CUDA version your driver supports (`nvidia-smi` shows it;
RTX 50-series cards need cu128 or newer).

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv -r requirements.txt
.venv\Scripts\activate
python scripts/setup_robosuite.py
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

The same commands work on Linux or WSL2 (`source .venv/bin/activate`).
`scripts/setup_robosuite.py` writes robosuite's settings file and, on Windows,
works around two robosuite bugs (a DLL it expects in its own folder, and a
Linux-only rendering backend it forces). Rerun it after reinstalling robosuite.

### Tests

```bash
python -m pytest tests
```

The env tests need the Lift and Can datasets in the Hugging Face cache (a
training run downloads them) and skip otherwise; the CUDA graph test needs a GPU.

## Running experiments

```bash
python -m rlpd.train --dataset=lift/ph
tensorboard --logdir runs
```

The defaults are RLPD's settings, except the update-to-data ratio: 10 critics
with LayerNorm, 2 of them in each target's min, batches that are half
demonstrations, half online data, and 10 critic updates per environment step
(Q-OIL's setting for every method; RLPD's is `--utd_ratio=20`, about twice as
slow). Every field of `TrainConfig` (`rlpd/train.py`), `AgentConfig`
(`rlpd/agent.py`) and `HumanConfig` (`rlpd/human.py`) is a flag, e.g.
`--utd_ratio=20`, `--hidden_dims 256 256`, `--save_video`, `--no-cuda_graph`;
`python -m rlpd.train --help` lists them.

Speed: on an RTX 5070 Ti, a Lift step takes about 4.5 ms in robosuite (CPU)
and 6.6 ms for the update at UTD 10 (12.7 ms at 20). The loop launches each
update before stepping the env, so the two overlap; each update therefore
trains on transitions up to the previous step. Matrix multiplies use TF32 by
default, which makes updates about 25% faster at reduced precision and
changes a run's exact numbers, not the algorithm; `--no-tf32` gives full
float32. Evaluations of
failing episodes are slow (up to `--eval_episodes` × 400 env steps), so keep
`--eval_interval` coarse and save checkpoints more often with
`--checkpoint_interval` if needed.

Each run gets its own new folder,
`runs/[<run_name>_]<task>_<quality>_s<seed>_<date>-<time>/` (`--run_name` is an
optional label, e.g. `--run_name=qoil_b0.25`), and nothing in it is
overwritten. It holds:

- the TensorBoard logs and `config.json` (every setting);
- `videos/`, one evaluation episode per evaluation (with `--save_video`);
- `checkpoints/step_<step>.pt`, the agent and optimizer state every
  `--checkpoint_interval` steps (with `--checkpoint_model`);
- `buffer/step_<step>.pt`, the online transitions added since the previous
  save (with `--checkpoint_buffer`). Concatenating the files in step order
  rebuilds the buffer up to that step.

`<step>` matches the x-axis in TensorBoard. TensorBoard shows `training/*` (losses, Q, entropy,
temperature every `--log_interval` steps; return, length and success per
episode) and `evaluation/*` (mean return, length and success over
`--eval_episodes` deterministic episodes every `--eval_interval` steps).

Tasks and demonstrations come from [Robomimic](https://robomimic.github.io/)
(robosuite 1.5 versions of its low-dim datasets). `--dataset=<task>/<quality>`
picks one, e.g. `lift/ph` (200 proficient-human demos) or `can/mh` (300
multi-human demos). It downloads on first use to the Hugging Face cache, and
the environment is built from the env config stored in the file.

The MDP, shared by the env and the demos:

- Observations: Robomimic's standard low-dim keys (`object`,
  `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`), concatenated.
- Reward: `--success_reward` (default 10) on the success step, 0 otherwise.
  Success ends the episode, so demos are cut at their first success.
- Episodes are truncated after `--horizon` steps (default 400, as in Robomimic).

`--offline_ratio` sets the fraction of each batch drawn from the demos
(default 0.5); `--offline_ratio=0` trains purely online and does not load the
demos. `--num_demos=N` uses only the dataset's first N demos.

## Interventions and Q-OIL

With no intervention flags set, training is plain RLPD. Two independent
groups of flags add interventions and learning from them.

**A synthetic human** (`HumanConfig`, `rlpd/human.py`) takes over from the
learner during training, following Q-OIL's simulated human. `--corrector`
names the checkpoint of the agent that acts during takeovers (its mean
action; `--no-corrector_deterministic` samples from its policy instead), for example a partly trained RLPD run's
`checkpoints/step_<step>.pt`. The gate decides when to take over:

`--stochastic_correctors I ...` lists correctors (indices into `--corrector`) that
sample from their policy while the rest give their mean, so a mixed-quality
human can pair the mean-acting RL corrector with sampling operator clones
(`--no-corrector_deterministic` makes every corrector sample).

- `--gate=random` (default): each step with probability `--intervention_rate`.
- `--gate=progress` (Q-OIL's PAM): also with probability
  `--stall_intervention_prob` (0.599) when `V(s_t) - V(s_{t-k})` is below
  `--progress_threshold` (-0.158), with `k = --progress_window` (12) and `V`
  from the critic in `--progress_reference`. On our reward-10 critics the
  paper's threshold (for a 0-1 value scale) is -1.58.
- `--gate=region`: a human steps in when the robot leaves the area they
  demonstrated in, and hands back once it is on their route again. One of
  the correctors supervises each episode. They take over after
  `--region_patience` (3) consecutive steps farther than `--region_multiple`
  (4) from their demos' states, and hand back once within
  `--region_return_multiple` (2.5), after lingering up to `--linger_steps`
  (0) more steps. Distances are in spacings between different demos' states
  (PHASE's cross-demo spacing). `--region_filters MASK ...` gives each
  corrector its own operator's demos as its region (the multi-human
  datasets' masks), so the humans disagree about the route; without it every
  region is the run's demos. With `--finish_after_handbacks N`, a supervisor
  who has handed back N times in an episode does not hand back again, and
  gives up for the episode if that takeover has not ended it within
  `--max_takeover_steps`. The value trigger fires late: on Can a fully
  trained corrector rescued about 40% of its takeovers, against 80-100% when
  taking over at 2.6-4 spacings.
- `--gate=value`: a human who judges how the task is going, not where the
  robot is, so nothing about them comes from the demos (or PHASE's D_good).
  The critic in `--progress_reference` scores each state. They take over
  once the score has been more than `--value_drop` (1) below the episode's
  best for `--value_patience` (3) steps, or has set no new best for
  `--value_stall` steps (0 is off), and hand back once it is more than
  `--value_regain` (0) above the best at the takeover (negative: never, they
  finish the task). A takeover that has not got there within
  `--max_takeover_steps` ends; with `--value_give_up` the human then fails
  the episode, as a person does with a state they cannot rescue. With
  `--value_idle_steps=N` they keep control for N more steps without moving
  the arm before handing back, as a person does who waits before letting go.

`--pause_prob=p` makes a human at the keyboard (see `--keyboard_correctors`
below) stop the arm on a share p of their steps, as a person does while
thinking; the steps are recorded as their actions.

- `--takeover_outcome_signals standing` (with `--bc_weighting=takeover_outcome`
  and `--phase`): grades each takeover by how much it raised the robot's
  local success rate: of the robot's own past states near a state, the
  share from which it went on to succeed without further help (failures:
  its states after the last takeover of a failed episode). Unlike `progress` it credits a rescue that
  starts near D_good; unlike `success` it ignores what happens after the
  handback. A state's reading can only rise when the robot is left alone
  near it and succeeds, so it is used to weight cloning, not shown as the
  live gauge (stepping in whenever it reads low would keep it low).
- `--bc_weighting=need` (needs `--phase`): every human action is cloned with
  weight 1 minus the robot's recent local success rate at its state, so
  cloning fades where the robot has become competent and returns where it
  starts failing. `--recall_weight=w` (0 is off) also clones the robot's
  own actions from the unaided final stretch of its successful episodes,
  each with w times how far the recent rate at its state has fallen below
  the all-time one. `--bc_normalize_weights` rescales the human weights to
  average 1 (matched cloning amount). Logged: `training/bc_mean_weight`
  (human actions) and `training/robot_bc_share` (recalled actions' share).
  The full method of PHASE_Algorithmic_Contribution.md is `--bc_weighting=need
  --recall_weight=1 --ask_threshold=0.5 --give_up_penalty=5`.
- `--ask_predictor` (with `--ask_stall` or `--ask_drop`, and `--phase`): a
  predictor of near-term trouble, learned online (`rlpd/trouble.py`), shares
  the decision to ask with the stuck rule. A robot step is "trouble" if
  within `--ask_horizon` (40) steps a human takes over or the episode fails
  in the robot's hands, otherwise "fine". Each score is given before its
  outcome is known. In every `--ask_silent_every`-th (4th) episode it has
  no say, and only those episodes' steps enter its record: elsewhere its
  own warning brings the takeover that would count as the warning having
  been right. From the last 2,000 such steps it earns two powers
  separately: it makes the robot ask early once the steps it scored highest
  (among those where the stuck rule had not fired) were trouble at least
  60% of the time and clearly more often than usual, and it drops the stuck
  rule's request once the steps it scored lowest (among those where the
  rule had fired) were trouble at most 5% of the time (never once the robot
  has set no new best for three times `--ask_stall` steps). Where it has no
  say the stuck rule decides. Logged per episode: `training/early_warnings`,
  `vetoed_requests`, `predictor_silent`, `predictor_ranking` (0.5 is chance),
  `predictor_warns`, `predictor_clears`; `asks.npy` in the run folder has one row per step
  (step, stuck rule fired, asked, predictor's score, human in control).
  For a simulated human use `--ask_response=agree`: they step in on their
  own judgement, or sooner when the robot asks and their own score has set
  no new best for `--ask_agree_steps` (5) steps, and ignore other requests.
- `--give_up_terminal`: an episode the supervisor ends (T in a live session,
  a simulated human's give-up or refusal) is stored as a real failed ending:
  the robot's last own step of it becomes a termination, so the critic
  values that action at 0 (a success is worth 10). Without it such an
  episode is stored like one cut short by the time limit and teaches the
  critic nothing. A human's own actions are never marked. Not the same as
  `--give_up_penalty`, which subtracts a reward and made learning worse.
- `--ask_hold=N` (20): a request stays up for at least N steps or until a
  human takes over. `--bc_weighting=recall --recall_weight=w`: besides every
  human action, the robot's own actions from unaided successes are cloned
  where it has recently failed nearby. `--intervention_ratio=r`: that
  fraction of every batch comes from the steps around interventions.
- `--ask_schedule=SESSION` (a session folder or its `asks.npy`): a yoked control for asking. The
  request shows at exactly the steps it showed in that session, so timing, length and
  frequency match, but it no longer depends on the robot's state.
- `--gripper_intended`: while training, the robot sends its intended gripper
  command (+1 close or -1 open, the side its policy's mean is on) instead of a
  noisy sample; the arm still explores.
- `--no-rotation_actions` (with `--no-rotation`): the policy's action is four
  numbers (position, gripper) instead of seven; keyboard, corrector and demo
  actions are cut to the same four. Without it the robot's unused rotation
  outputs are stored as noise next to the keyboard's exact zeros.
- `--bc_per_cloned_row`: the cloning term is averaged over the cloned rows, so
  its strength stays at `--bc_weight` instead of fading as robot steps
  accumulate (with `--phase` it otherwise scales with the human share of the batch).
- `--offline_ratio=0 --intervention_ratio=0.5 --intervention_lead=0` (with
  `--phase`): no demos in the batches; half of every batch is the session's own
  human steps. For tasks the demos do not match (Can with `--no-rotation`).
- `--ask_repeat_boost=B` (0, off; needs asking and `--phase`): when a request
  starts, the earlier takeover that began nearest to that state, if within
  `--ask_repeat_radius` (6) widths of the robot's record, has its actions'
  cloning weight raised by B, to at most 4. Logged per episode as
  `training/boosted_takeovers`. Tried live only; not validated in simulation.
- `--ask_stall=N` / `--ask_drop=d` (0 is off): the robot asks for help when
  it is stuck, judged by its own critic's value of the states it passes
  through since the episode began or control came back to it: no new best
  for N steps, or more than d below the best for `--ask_patience` steps.
  This is the test the simulated supervisor applies to the expert's critic.
  `--ask_penalty=c` takes c off the reward of the robot's step that led to
  each request. How a simulated human responds is `--ask_response`: `gate`
  (steps in while asked and only if their own judgement agrees), `obey`
  (answers every request), `either` (when asked or on their own judgement);
  `--value_refuse=v` makes them fail the episode instead of rescuing a
  state the expert's critic scores below v (1.0 refuses 38% of rescues that
  ended in a give-up and 2% of those that worked). `--ask_probe_every=N`:
  the robot does not ask in every Nth episode. Logged per episode:
  `training/requests`, `asked`, `asked_fraction`, `asked_unanswered`, `probe`.
- `--ask_threshold=t` (0 is off; needs `--phase`): the robot asks for help
  while the recent reading of its local success rate (evidence halves every
  `--standing_half_life` episodes, 50) has been below t for `--ask_patience`
  (3) steps. A simulated human then starts a takeover only while asked, and
  still only when their own trigger fires, so a needless request is declined
  and a robot that does not ask is left alone. A live human sees "ROBOT ASKS
  FOR HELP" and answers by rescuing it, leaving it, or failing the episode.
  Logged per episode: `training/asked`, `asked_fraction`, `asked_unanswered`.
- `--give_up_penalty=p` (0 is off): the step at which a supervisor, live or
  simulated, gives up on an episode gets reward -p, so the critic hears that
  the state was judged not worth rescuing (success pays 10).
- `--leave_cost=c` (0 is off; needs `--phase`): a charge in the critic's
  reward for being far from D_good: c per step for every epsilon the state
  reached lies beyond `--leave_margin` (2) epsilons, up to `--leave_cap` (5).
  Not refunded on the way back, unlike shaping, so time spent outside costs
  and returning is cheaper than staying out; D_good grows with the robot's
  successes, so a new route is charged only until it has worked.
- `--critic_return_floor=w` (0 is off): for every human action whose episode
  went on to succeed, each critic is penalised (weight w) for valuing the
  action below the discounted return that was then collected. It uses the
  human steps a label rule leaves uncloned without pulling the actor toward
  them. Not with shaping (`--shaping_scale` must be 0), `--bonus` or
  `--meta_shaping`: the returns are of the task reward alone.

- `--live_gauge NEAR FAR` (with `--gate=live` and `--phase`): shows the
  robot's distance from D_good as a bar on the main view, in spacings between
  different demos' states, and advises in the status line: step in beyond
  FAR, let go once within NEAR. Advice only: failures near the demos (a
  fumbled grasp) still need the person's own judgement. `1.0 3.0` matches
  where one person stepped in and handed back unprompted.
- `--fixed_start`: every training and evaluation episode starts from the
  same object placement (the one `--seed` draws) instead of a new random one,
  as in Q-OIL's runs. An easier task, not comparable with random placements.
  The evaluation episodes are then identical (the policy acts with its mean),
  so each evaluation reads 0 or 1: `--eval_episodes=1` saves the time.
- `--no-rotation`: the gripper cannot be turned, by the learner or by any
  human, as in Q-OIL's data collection (position and gripper only): the env
  ignores the rotation entries of every action and holds the orientation the
  episode started with (within about 9 degrees under random motion). Runs
  with and without rotation are different tasks and are not comparable;
  correctors trained with rotation need retraining without it. Replayed
  without their rotation commands, 29 of 30 lift/ph, 30 of 30 can/ph and 20
  of 30 can/mh demos still succeed.

- `--gate=live`: you are the intervener (no `--corrector`). A window shows
  the training robot from the main camera and from the wrist camera, which
  looks down the gripper; any movement key or Space takes over, Enter hands
  back, and the run records your steps as interventions like a synthetic
  human's. Keys: W/S away/toward the main camera, A/D left/right, R/F
  up/down, Space gripper, Shift faster, P pause, 1-4 how fast the robot's
  own steps play (x0.5, x1, x2, x4 of real time; x1 at first), T or
  Backspace gives up on the episode (it ends there as a failure). Control
  returns to the robot as soon as you let go (after 0.2 s without keys:
  `--live_idle_handback` steps at 20 per second; 0 turns that off; a Space
  press keeps control 0.8 s longer, so the fingers can close), or at
  once with E or Enter. You do not turn the gripper, so an episode in which the robot
  has tilted it is one to give up on; with `--live_level` it is turned back
  to point straight down while you control, and those rotation commands are
  recorded as yours. The gripper stays closed or open as the robot left it
  until Space. Your steps run in real time. A live run always saves
  its agent and buffer (as `--checkpoint_model --checkpoint_buffer`), every
  `--checkpoint_interval` steps and when it ends. Example (Lift, cloning
  every action of yours):

  ```
  python -m rlpd.train --dataset=lift/ph --num_demos=20 --utd_ratio=10 --init_temperature=0.01 --temp_lr=0 --gate=live --phase --bc_weight=1.0 --bc_loss=mse --label_rule=all --shaping_scale=0 --max_steps=40000 --checkpoint_interval=2000 --run_name=live_bcall
  ```

  Closing the window (or Ctrl-C) ends the run after saving; `--resume_from`
  continues it later.

A takeover lasts until the episode ends with probability
`--full_takeover_prob` (0.5), otherwise for a uniform number of steps in
[`--min_takeover_steps`, `--max_takeover_steps`] (10 to 40). Intervention
transitions are flagged in the replay buffer; evaluation is always autonomous.
The human is active from the first step, as in Q-OIL's Algorithm 1. Updates
start after `--start_training` (200) random-action steps, the only "training
starts" value the paper gives; this repo used 5,000 before.
`--demos_as_interventions` counts the warm-start demos as interventions:
they get the bonus and start the BC buffer (the paper does not say whether
its D_int includes them).

**Q-OIL** (`AgentConfig`) learns from the flagged transitions:

- `--bonus=b` adds `b` to the reward of intervention transitions;
- `--optimistic_critic` trains a second critic ensemble on reward + bonus,
  bootstrapping from the task critic's targets, and has the actor maximize it.
  Without it, the bonus enters the single critic (the paper's no-decoupling
  ablation);
- `--bc_weight=λ` adds a BC term, weighted by λ, over intervention
  transitions sampled from their own buffer (Q-OIL's D_int). `--bc_loss`
  picks its form, which the paper does not give: `log_prob` (default),
  `-E[log π(a | s)]`, or `mse`, `E[Σ_i (tanh(μ_i(s)) - a_i)²]` on the mean
  action.

On a deterministic corrector, `log_prob` keeps rising as the policy's std
shrinks, so its gradient grows during training and λ does not fix BC's
strength: in our fixed-temperature Lift BC+RL run, BC's gradient was about
20 times the critic's and the policy's entropy fell to about -10. `mse` is
bounded and leaves the std to the entropy term. `--bc_log_prob_cap=c`
keeps the log-likelihood form but counts each sample's `log π(a | s)` only
up to `c`, so BC stops pulling once the human's action is likely enough;
`c = 3.5` (minus the target entropy) stops it narrowing the policy past
what the entropy term holds it to.
The same λ means a different strength under each form (MSE BC can become
nearly negligible once the mean is close), so compare forms at matched
`actor_grad_norm_bc / actor_grad_norm_q`, or over a few λ, not at equal λ.

The tanh policy's log-density is infinite at actions of exactly ±1, which a
corrector's gripper (and other saturated dimensions) can produce, so BC first
clamps intervention actions to within `--bc_action_eps` (1e-5) of ±1 (for
`--bc_loss=log_prob`; `mse` needs no clamp). For
those actions, eps sets BC's pre-tanh target (`atanh(1 - eps)`, about 6.1)
and so the size of its gradient; it also adds a constant, `log(2 eps)`, to
the BC loss. The paper does not say how it handles ±1, so before drawing
conclusions from BC's strength, check `intervention_clamped_fraction` and, if
it is not small, repeat the comparison at a few eps (e.g. 1e-3, 1e-5, 1e-7).

These need `--corrector`. The paper's Q-OIL is

```bash
python -m rlpd.train --dataset=lift/ph --num_demos=20 --utd_ratio=10 \
    --corrector=runs/<corrector run>/checkpoints/step_<step>.pt \
    --bonus=0.025 --optimistic_critic --bc_weight=0.1
```

with `--bonus=0 --no-optimistic_critic` giving BC+RL and also
`--bc_weight=0` giving HIL (interventions in the buffer only). The paper fixes
the temperature but gives no value for these tasks; `--init_temperature=0.01
--temp_lr=0` fixes it at 0.01, the value its VLA table gives. Use that for
BC runs: with a learned temperature, BC narrows the policy, the temperature
rises about 20 times to widen it again, and BC+RL on Lift fell from 0.49 to
0.32 average success.

Extra TensorBoard metrics:

- per episode: `intervention_steps`, `intervention_fraction`,
  `total_intervention_steps`, and `intervention_clamped_fraction` (overall
  and `_dim<j>` per action dimension): the share of all intervention actions
  so far that BC clamps;
- every `--log_interval` steps: `batch_intervention_fraction` (the share of
  intervention transitions in critic batches), `actor_q` (the Q the actor
  maximizes), `bc_loss` (the unweighted BC term) and, with the optimistic
  critic, `optimistic_q` and the mean optimistic-minus-task gap on
  intervention (`gap_intervention`) and other (`gap_other`) transitions;
- every `--log_interval` steps, `actor_grad_norm_q`, `actor_grad_norm_entropy`
  and `actor_grad_norm_bc`: the norm of each weighted actor-loss term's
  gradient over the actor's weights, on a fresh batch. These compare how hard
  each term pushes the policy; unlike loss values, they ignore constants such
  as BC's `log(2 eps)`.

## PHASE

`--phase` (`PhaseConfig`, `rlpd/phase.py`) labels each intervention when it
ends and trains on the labels, as in `PHASE_Algorithmic_Contribution.md`. It
needs `--corrector` and demos in the batches, and has features for Lift, Can
and Square (`TASK_FEATURES` in `rlpd/phase.py`): the object relative to the
gripper, the gripper's width, and the object relative to the goal (Lift's
cube height; Can's can position, since its target bin is fixed; Square's nut
position and its rotation about the vertical axis as cos and sin of 4 times
the yaw, since the peg is fixed and its hole square). For example, on the figure 10 `cap100` setup:

```bash
python -m rlpd.train --dataset=lift/ph --num_demos=20 --utd_ratio=10     --init_temperature=0.01 --temp_lr=0     --corrector=<corrector checkpoint> --gate=progress     --progress_reference=<reference checkpoint> --progress_threshold=-1.58     --intervention_rate=0 --full_takeover_prob=0 --max_takeover_steps=100     --phase --bc_weight=1.0 --bc_loss=mse --shaping_scale=1.0 --epsilon_multiple=2.0
```

- An intervention is a maximal run of human-controlled steps. Its states are
  compared with D_good (the demo states, plus the robot-controlled states
  after the last handback of each successful episode) in Lift's features:
  cube-minus-end-effector vector, gripper width and cube height, each
  standardized over the demo states.
- epsilon is `--epsilon_multiple` times a median nearest-neighbor distance
  between demo states, set by `--epsilon_reference`: `demo_spacing` (the
  default; the nearest other demo state, usually the same demo's next step)
  or `cross_demo` (the nearest state of a different demo, i.e. how far apart
  separate good routes run). Logged as `phase/epsilon`, `phase/demo_spacing`
  and `phase/cross_demo_spacing`. 2 demo spacings equal 1.3 cross-demo
  distances on Lift but only 0.57 on Can, where they labeled 81% of a HIL
  run's interventions as never returning (so PHASE cloned 89% of human
  steps); `--epsilon_reference=cross_demo --epsilon_multiple=1.3` keeps
  Lift's epsilon (within 1%) and gives Can 50% no-return, 31% splits and 19%
  on-route.
- With the default `--label_rule=first_return` (the write-up's rule): if the
  takeover state is within epsilon of D_good, or no later state is, every
  action is cloned. Otherwise the actions before the first state within
  epsilon are cloned, and the states from it to the handback become shaping
  centers. On Lift, about 90% of such splits leave D_good again after that
  first return, so over half of the centers end up farther than epsilon from
  it. Two options change this:
  - `--label_rule=per_state` clones each action taken farther than epsilon
    from D_good and makes each later state within epsilon a center;
  - `--label_rule=recover_and_finish` clones as the first-return rule does,
    and in a takeover that ends with the task's success also its last
    `--finish_steps` actions (0, the default: all of them): the recovery and
    the finish, not what the human did in between;
  - `--on_route_shape_only` (first-return rule only) shapes interventions
    whose takeover state is within epsilon (centers s_1..s_K) instead of
    cloning them.
  - Controls that ignore D_good: `--label_rule=all` clones every action and
    shapes toward every state after the takeover (the write-up's BC-all +
    shape-all; add `--shaping_scale=0` for BC-all alone), and
    `--label_rule=random` clones each action with probability
    `--random_bc_fraction` and shapes toward the other steps' states, to
    match another rule's amount of BC without its placement.
  `--hysteresis_steps=m` makes a run of fewer than m consecutive states on
  one side of epsilon count as the side before it, so brief touches of
  D_good, or brief excursions from it, do not switch the labels (1, the
  default, is off). The takeover state is never a center.
  - Oracle controls, which use ground truth a real system would not have, to
    measure what choosing what to clone could gain at best. They only remove
    BC labels the rule gave (typically from `--label_rule=all`):
    `--oracle_correctors I ...` clones only the actions of those correctors
    (indices into `--corrector`), i.e. chooses whose takeovers to copy;
    `--oracle_advantage` clones only the human actions that the reference
    critic (`--progress_reference`) values above the learner's own mean
    action in that state, i.e. chooses which steps to copy. That label is
    decided once, when the action is taken, against the learner as it then
    was. `--bc_weighting=reference_advantage` (no `--phase` needed) is the
    stronger version: it judges every human action again at each update
    against the learner's current mean action, so cloning stops where the
    learner has caught up; the share kept is `training/bc_mean_weight`. The
    reference critic was not trained on the humans' actions, so its
    judgment of them is an extrapolation.
- BC (`--bc_weight`, `--bc_loss`; the write-up's form is `mse`) runs on the
  BC-labeled rows of the actor's own minibatch and is averaged over the whole
  minibatch, so its effective weight is λ times the labeled share
  (`training/batch_bc_fraction`). The same λ is therefore much weaker than
  Q-OIL's, which samples a full batch of interventions.
- Shaping adds `F = γ mask Φ(s') - Φ(s)` to the critic's reward, with
  `Φ(s) = c max_i exp(-|f(s) - f(s_i)|² / 2σ²)` over the centers,
  `c = --shaping_scale` and `σ = --kernel_width_multiple × ε` (logged as
  `training/shaping`, `training/shaping_abs`). The write-up ties σ to ε
  (multiple 1). On Lift that made Φ rise from 0 to c within a few control
  steps: with `c = 1`, the critic's loss was about 9 times HIL's, its Q
  overshot the largest possible return and the policy's entropy fell from
  about -3.5 to -7, in shaping-only runs as in full PHASE.

Per intervention, `phase/` logs the cumulative label mix (`on_route_fraction`,
`split_fraction`, `no_return_fraction`, `bc_step_fraction`), the number of
centers it added (`shaped_states`), each split's `switch_fraction` (the first
return's step over K), Φ at the takeover state, and the
sizes of D_good and the support. The replay buffer's last column holds the BC
labels.

### Advantage-weighted BC

`--bc_weighting=advantage` (with `--bc_weight` > 0) clones every human
action, weighted by how much better the critic rates it than the policy's
own action: weight `min(exp(A / --bc_temperature), --bc_weight_max)` with
`A = mean_i(A_i) - --bc_agreement_k * std_i(A_i)` over the critic ensemble's
members, recomputed at every update (as in AWAC; a hard Q-filter as the
temperature goes to 0). BC thus fades where the learner's own action is rated
as good, and actions the critics disagree on count as worse. It runs on the
actor's own minibatch, so its strength is diluted like PHASE's; with
`--phase`, PHASE's labels then only choose shaping centers. Logged as
`training/bc_mean_weight` and `training/bc_upweighted_fraction` (over the
batch's intervention rows). The weights are not normalized, so the total
amount of BC can fall well below cloning every intervention (early on, the
critics disagree and the penalty lowers them); `--bc_normalize_weights`
rescales them to average 1 over the intervention rows, a matched-amount
control that only changes which actions get the BC. `training/bc_weight_std`
logs the weights' spread over those rows.

`--bc_eligibility=labels` (with `--phase`) restricts advantage or meta
weighting to PHASE's BC-labeled (recovery) actions instead of every human
action, so the critic can only veto or boost the actions PHASE would clone.

`--bc_weighting=meta` learns the weights instead. A small network (the
allocator, `--meta_hidden_dims`) maps each intervention row's state, human
action and the critic ensemble's advantage of it (mean and spread) to a
weight in (0, `--bc_weight_max`), starting at 1. At each update it takes one
meta-gradient step (`--meta_lr`): a virtual actor step on the weighted BC
loss (`--meta_inner_lr`) should raise the critic's value of the policy's
mean action on held-out states (the first critic minibatch); logged as
`training/meta_objective`. Because the allocator never changes the critic's
targets, it cannot raise that value by changing them; it learns which human
actions are worth imitating for the critic's judgment of the policy.

`--allocator_inputs=takeover` (with `--bc_weighting=meta`) makes the allocator
judge whole takeovers instead of single steps. A takeover is a maximal run of
human-controlled steps; the allocator then sees only its first state, its
handback state and the log of its length, nothing about the single row and
nothing from the critic, so every action of a takeover gets the same weight
and the meta-gradient pools over them. Rows of a takeover still in progress
are not cloned until it ends. The buffer stores each takeover's two states
and length on its rows.

`--bc_weighting=takeover_outcome` weighs human actions with no critic and no
learned allocator, by how their takeover turned out. Each action's weight is
exp(score / `--outcome_beta`), clipped to [1 / `--bc_weight_max`,
`--bc_weight_max`], where the score sums the z-scores, among the batch's
human actions whose episode has ended, of the signals in
`--takeover_outcome_signals` (default both): `success`, whether the episode
went on to succeed, and `progress`, how much nearer to D_good the takeover's
handback state is than its first state (needs `--phase`, e.g. with
`--label_rule=all --shaping_scale=0`). Actions whose episode is still running
weigh 1. With `--bc_normalize_weights` the weights average 1, so the rule only
moves a fixed cloning budget toward the takeovers that turned out well.
Logged as `training/takeover_scored_fraction` and
`training/takeover_success_fraction`.

`--bc_weighting=success` is the hard version of that rule's success signal:
a human action is cloned (weight 1) only if its episode went on to succeed,
and not at all otherwise or while the episode is still running. On option 1
about a tenth of the human steps qualify, since most come from takeovers that
ran to the time limit. `training/bc_mean_weight` is the share cloned. Its
budget control is PHASE's random labels, which clone a fixed random share of
the human actions: `--phase --label_rule=random --random_bc_fraction=F
--shaping_scale=0`.

`--task_critic_num_qs N` (with meta weighting) trains a second, small critic
ensemble of N members on the task reward only, with its own target network,
and grades the meta step with it instead of the shaped critic. Learned shaping
changes the main critic's targets, so graded by that critic it can raise its
own objective by inflating Q: with the scale allowed up to 10, one run's Q
reached 65 (returns cannot exceed 10) and its policy collapsed. The task
critic cannot be inflated that way. With N = 2 it adds about a fifth to the
update's cost.

`--meta_shaping` (with `--bc_weighting=meta --phase --shaping_scale=1`) also
learns where and how strongly to shape: full PHASE with both choices learned.
A second small network gives each state a scale c(s) in (0,
`--shaping_scale_max`), starting at `--shaping_scale_init` (0.2, the value
tuned by hand), and the potential becomes c(s) * Phi(s). It depends on the
state only, so it is still a potential and keeps the optimal policy. The meta
step first takes a virtual critic step on the shaped TD loss, then a virtual
actor step on that critic's Q plus the weighted BC, and the outer objective is
the current critic's value of the result; it trains both networks. No
task-only critic is needed: potential shaping shifts every action's value at a
state by the same Phi(s), so the shaped critic ranks actions as a task critic
would. The allocator also sees Phi(s) and the row's PHASE label, so it can
learn PHASE's clone-far, shape-near split instead of having it imposed. Every
intervention row may be cloned, whatever its label. With
`--shape_all_interventions` every intervention state after the takeover is
also a shaping center, so c(s) decides where shaping counts among all of
them, and neither side of the split comes from the rule. Logged
as `training/shaping_scale_mean` and `_std` (over the critic minibatch's
states). The extra virtual critic step costs about a third more compute.

Two more ways to use human data without trusting human actions.
`--actor_human_state_fraction` draws that share of the actor's Q and entropy
states from human-visited states, so the policy learns to act well where the
human took it (no BC). `--bc_weighting=idm` trains an inverse-dynamics model
on the robot's own and the demos' k-step windows (`--idm_horizon`, 5) and
clones the action it infers for reaching where the human was k steps later,
instead of the human's action (`--no-idm_targets` clones the human's action
on the same rows, the control). `--bc_weighting=progress` (with `--phase`,
typically `--shaping_scale=0 --shape_all_interventions`) clones no human
action at all: it clones the robot's own actions whose transition raised the
closeness to the human-visited states by more than `--progress_margin`, a
self-imitation of moves toward where humans went, with the reward unchanged.
`--progress_with_bc_labels` clones the BC-labeled human actions as well (all
of them under `--label_rule=all`), each with weight 1: human cloning plus the
self-imitation. `--support_on_success` (a PHASE option) lets a takeover's
states join the human-visited set only once their episode has gone on to
succeed, so the robot's moves are judged against human states that led to
success rather than every state a human visited.
`--bc_progress` (with `--bc_weighting=meta`) lets the allocator weigh those
robot actions alongside the human ones, seeing which kind each row is.
`--progress_target` sets what a move must get closer to: `human` (every
human-visited state, which includes where takeovers start, often stuck
spots), `good` (D_good) or `either`. With `--bc_progress` the allocator also
sees each row's change in closeness to both, so it can learn which progress
is worth cloning.

## Running on Colab

`scripts/colab_driver.sh` runs a job list on a Colab GPU VM through the
[`colab` CLI](https://pypi.org/project/google-colab-cli/) (in WSL), then
brings the run folders back and stops the VM:

```bash
git archive --format=tar.gz -o pkg/code.tgz HEAD rlpd scripts tests requirements.txt SETUP.md
tar -czf pkg/assets.tgz runs/<corrector run>/checkpoints/step_<step>.pt ...   # every checkpoint the jobs name
bash scripts/colab_driver.sh <session> L4 jobs.txt <runs at once> pkg pkg/out
```

Each line of `jobs.txt` is `run_name|seed|flags`, with the flags of
`python -m rlpd.train`. On the VM, `scripts/colab_vm.sh` installs the
requirements (keeping Colab's torch), runs the jobs with one simulator core
each, and packs the new run folders and their logs into `results.tgz`, which
the driver downloads to `pkg/out` when every job has finished (or partially,
on a failure or after `MAX_HOURS`, 12 by default). Packing runs in the
background on the VM, since a large batch takes longer than one `colab exec`
may last. The driver stops the VM only once the archive is downloaded and
passes `gzip -t`; if that keeps failing it leaves the VM running and logs
`RESULTS NOT DOWNLOADED`, so a session left running deliberately holds results.

## Evaluating checkpoints

Training's evaluations use few episodes (10 gives a standard error of up to
0.16 on a success rate). To pick checkpoints, for example correctors of a
given success rate, re-evaluate them:

```bash
python -m scripts.evaluate_checkpoints runs/<run> --steps 40000 42000 44000
```

Each checkpoint runs its deterministic policy for `--episodes` (100)
episodes from the same initial states (`--seed`, 1000), on the CPU in
`--workers` (4) processes. Results, with standard errors, go to
`runs/<run>/checkpoint_eval_<episodes>ep_seed<seed>.csv`; steps already in
that file are skipped, so a rerun with more `--steps` only adds the new ones.
Without `--steps` it evaluates every checkpoint. `--stochastic` samples
actions instead of taking the mean (results get a `_stochastic` suffix), as a
corrector run with `--no-corrector_deterministic` acts.

## Operator-cloned humans

The Robomimic multi-human (MH) datasets label each demo by the person who
teleoperated it (`better_operator_1` ... `worse_operator_2`, 50 demos each,
with `_train`/`_valid` splits). `scripts/train_operator_bc.py` behavior-clones
one operator (or a group such as `better`) into an RLPD actor by
log-likelihood, so it can stand in for that person as `--corrector`:

```bash
python -m scripts.train_operator_bc --dataset=lift/mh --filter=better_operator_1
python -m scripts.evaluate_checkpoints runs/operator_bc_better_operator_1_lift_mh --stochastic --episodes=50 --workers=2
```

It trains on the CPU and saves checkpoints every `--checkpoint_interval`
(10,000) steps; pick one by its success with sampled actions, since
validation log-likelihood is dominated by a few saturated gripper actions.
The MH and PH datasets use the same environment configuration.
`--filter=all` pools every operator's demos into one policy; where operators
solve a step differently, its mean action averages them.

`--corrector` takes several checkpoints (`--corrector a.pt b.pt ...`); each
takeover is then by one of them picked uniformly at random, e.g. a random
operator from the MH population, and training logs each one's cumulative
human steps as `training/corrector<i>_steps`. With one checkpoint, runs are
unchanged.

`--keyboard_threshold=t` and `--hold_steps=k` turn any corrector into a
keyboard-style teleoperator: arm axes become -1, 0 or +1 (0 where the
corrector's |action| is below t), the gripper becomes -1 or +1, and each
command is held for k steps before the human decides again. Both are off by
default. They apply to every corrector, or with `--keyboard_correctors I ...`
only to the listed ones (indices into `--corrector`), for a population in
which some humans are clumsier at the controls than others.

`scripts/evaluate_takeovers.py` calibrates a corrector where it actually
acts: an early learner checkpoint runs until the progress gate fires, the
corrector controls the rest of the episode, and the share of takeovers it
rescues is reported. On Lift, operator clones rescued 0.02-0.40 of takeovers
from these states, far below their success from fresh starts (0.34-0.66),
while the RL corrector rescued 0.47 (0.64 from fresh starts): clones of clean
demos recover poorly.

## Saved runs

Git holds each run's metrics under `runs/<run>/`: `config.json`, the
TensorBoard log, `train.log` (the run's console output, for runs trained by
a job queue) and any checkpoint-evaluation CSVs or evaluation videos, so
`tensorboard --logdir runs` and `python -m scripts.summarize_runs runs/<glob>`
work on a fresh clone. Checkpoints and replay buffers (about 0.5 GB per run)
are in the private Hugging Face dataset
[gilliamwong/qoil-runs](https://huggingface.co/datasets/gilliamwong/qoil-runs),
laid out the same way. After `hf auth login` with an account that can read
it, download one run's files, or everything, into `runs/`:

```bash
hf download gilliamwong/qoil-runs --repo-type dataset --local-dir runs --include "<run>/*"
hf download gilliamwong/qoil-runs --repo-type dataset --local-dir runs
```

Run folders are named `<run_name>_<task>_<quality>_s<seed>_<start time>`.
The figure 10 sweep's runs start with `f10_<takeover rule>_<method>`, where
the rule is `full` (half of takeovers last until the episode ends, otherwise
10-40 steps) or `cap100` (every takeover lasts 10-100 steps); all use the
progress gate with `--progress_threshold=-1.58`, `--intervention_rate=0`
and a temperature fixed at 0.01. Each run's `config.json` has its full
configuration.

## Code layout

| File | Contents |
| --- | --- |
| `rlpd/agent.py` | `AgentConfig`; the tanh-Gaussian actor; the critic ensemble; `RLPDAgent.update` (critic, actor and temperature losses, with Q-OIL's optional optimistic critic, bonus and BC term); loading checkpoints; `capture_cuda_graph` |
| `rlpd/data.py` | `TransitionBuffer` (replay buffer on the GPU, with an intervention flag and a BC label per transition); Robomimic demo loading; `sample_mixed` (the 50/50 demo/online batches) |
| `rlpd/env.py` | `RobomimicEnv`, a robosuite task as a Gymnasium env with the sparse success reward; dataset download |
| `rlpd/phase.py` | `PhaseConfig`; PHASE's task features, D_good and shaping support (`FeatureSet`), labeling rule and potential (see [PHASE](#phase)) |
| `rlpd/human.py` | `HumanConfig` and `SyntheticHuman`: the gate and the corrector that take over during training |
| `rlpd/train.py` | `TrainConfig` and flags, the training loop, evaluation, logging |
| `scripts/train_operator_bc.py` | Behavior-clones one Robomimic MH operator into an actor that can act as `--corrector` (see [Operator-cloned humans](#operator-cloned-humans)) |
| `scripts/evaluate_checkpoints.py` | Re-evaluates a run's saved checkpoints on many episodes (see [Evaluating checkpoints](#evaluating-checkpoints)) |
| `scripts/aggregate_runs.py` | One row per experiment (all seeds of a run name): success averaged over training, from the 100-episode checkpoint re-evaluation when present, with a 95% CI over seeds. `python -m scripts.aggregate_runs "runs/f10_*"` |
| `scripts/analyze_meta_weights.py` | Where a meta-weighted run clones and shapes: from its final checkpoint and saved buffer, the allocator's BC weight by PHASE label and by distance to D_good (rebuilt from the buffer), and the learned shaping scale by Phi(s). `python -m scripts.analyze_meta_weights "runs/<glob>"` |
| `scripts/imitation_analysis.py` | At the states where the human acted (from a run's saved buffer), how far each checkpoint's mean action is from the corrector's and from a converged expert's: closer to the corrector than to the expert means imitation. `python -m scripts.imitation_analysis runs/<glob> --expert <checkpoint>` |
| `scripts/summarize_runs.py` | One row per run from its TensorBoard logs: success averaged over training (Q-OIL's Fig. 10 metric), steps to 80% success, intervention share, critic gap and actor gradient norms. Compare runs with the same `--max_steps` and `--eval_interval`. `python -m scripts.summarize_runs runs/pilot_*` |

The critic ensemble's members are computed together: each layer of all ten
members is one batched matrix multiply (`EnsembleCritic.forward`), with the
same Q-values as running them one by one, up to rounding. Members kept as
separate `nn.Sequential`s, so checkpoints are unchanged. Run one after
another, ten runs sharing a Colab L4 trained at less than half the speed.
The earlier option to run members on separate CUDA streams was as fast but
was removed: runs sharing that L4 (driver 580, torch 2.14.1) crashed with
illegal memory accesses inside the graphed update, and the streams were the
main suspect.

### The CUDA graph, and what it means for new losses

On a GPU, the whole update (sampling the batch, the `--utd_ratio` critic
steps, the actor and temperature steps) is recorded once as a CUDA graph and
replayed every step. That removes Python and kernel-launch overhead, which
dominate with networks this small: at 20 critic steps, about 12 ms per update
instead of about 50 ms run normally.

A recording replays the same GPU work every time, so code inside
`RLPDAgent.update` and `sample_mixed` must:

- keep every tensor's shape fixed. Data that grows (for example a set of
  states for reward shaping) goes in a preallocated, fixed-capacity tensor
  with its fill level stored on the GPU, as `TransitionBuffer` does;
- never read values back to the host (`.item()`, `.cpu()`, `if tensor:`,
  data-dependent shapes such as boolean-mask indexing);
- keep host-side numbers that change between steps (such as a decaying loss
  weight) in GPU tensors updated in place, not Python floats, which are frozen
  into the recording.

Recording fails loudly on host reads. Debug new code with `--no-cuda_graph`,
then turn the graph back on; `tests/test_agent.py` checks that replays match
updates run normally.

## Changes from upstream RLPD

- JAX/Flax → PyTorch. One update from the same weights, batch and random draws
  matches the JAX version to float32 precision (with `--no-tf32`); the random
  streams differ, so runs are not bit-identical.
- `gym` 0.23 → `gymnasium` 1.x. Environments use the five-value `step` API;
  only true terminations (not time-limit truncations) zero the bootstrap mask.
- D4RL → Robomimic. Training takes `--dataset` (a Robomimic task/quality),
  builds the robosuite environment from the dataset, and logs success rate.
- wandb → TensorBoard, with the same metric names; videos are mp4 files in
  the run folder.
- Removed what this project does not use: the pixel pipeline (DrQ, V-D4RL),
  RLPD's ablation options (critic dropout, weight decay, ResNet critic,
  p-norm), and the separate SAC and RLPD configs. The defaults are RLPD; the
  old SAC config is `--num_qs=2 --num_min_qs=2 --hidden_dims 256 256
  --no-critic_layer_norm --backup_entropy --utd_ratio=1 --offline_ratio=0`.
  The removed parts are in the upstream repository if needed.
- Added: a synthetic human that intervenes during training, and Q-OIL's
  bonus, optimistic critic and BC term, all off by default (see
  [Interventions and Q-OIL](#interventions-and-q-oil)).
