# PHASE: Algorithmic Contribution

Version 2 · December 7, 2026 · William Gong

This version replaces the November 11 write-up (intervention splitting: clone the recovery, shape the
rest). That method did not survive testing; the reasons are in "What the first version taught us". The
old text is in this file's git history.

**Status (December 7, evening):** the first tests of version 2 are in. Two of its parts lost and are
dropped, one is replaced, and the goal is restated. Read "Where the method stands" first; the sections
after it describe the method as first tested and are kept for the record.

## Where the method stands

**Goal.** Not to beat cloning every human action on success: across seven kinds of simulated human
nothing has, and anything that copies less starts behind. The goal is efficiency of learning per
intervention: reach a given success level with as little human time as possible, with the robot
deciding when it needs help.

**What the first tests settled**

| Part of version 2 as first written | Verdict | Evidence |
|---|---|---|
| Clone human actions by need (less where the robot already succeeds) | Dropped | Alone it needs 11-25% more human steps to reach 80% success than clone everything |
| Recall of the robot's own past successes | Not tested in effect | It never switched on: its share of the cloning weight was 0.00 throughout |
| Ask where the record reads low | Replaced | The robot asks in nearly every episode, during 30-90% of its steps, because every state reads low until it succeeds alone most of the time |
| Penalty and blame when the human gives an episode up | Open | Two seeds only; no clear effect either way |
| Log-likelihood cloning | Optional | Halves action noise and cuts late human effort, but needs more human steps to reach 80-90% |

**The method now**

1. Clone every human action (squared error for now).
2. **The robot asks when it is stuck.** It applies to its own critic's value the test the supervisor
   applies to theirs: no new best for 20 steps, or more than 1.0 below the best for 3 steps, counted
   since the episode began or since control came back to it (`--ask_stall`, `--ask_drop`).
3. **The human answers requests** (`--ask_response=obey`), and fails the episode instead when they
   judge the state hopeless (`--value_refuse`). A failed episode is penalised and blamed on the robot.
4. Optional: each request costs the robot a small penalty on the step that led to it
   (`--ask_penalty`). This is RLIF's signal with the task reward kept and the robot choosing when.

In 16,000-step checks with the releaser (one run each, not a result): asking when stuck gives 1.2-1.4
requests per episode at 32-37 human steps each, with the human controlling 41-43% of steps. Asking
where the record reads low, with a human who answers every request, gives the human 94% of steps.

**Corrected December 8: asking when stuck does not beat clone everything in simulation.** The 22-34%
saving reported on December 7 came from a bug in the simulated supervisor, not from asking. On the
same code, asking reaches 80% success on 2-6% fewer human steps than clone everything and uses 11-12%
fewer human steps over 120,000 steps, at equal or slightly lower success; a supervisor who simply
waits longer before stepping in does as well or better without the robot asking. See "Correction and
same-code results" under the results.

What the data does support: clone everything remains the strongest simple method; a supervisor who
declines hopeless rescues needs a quarter to a third less human time to reach 80%; supervisor
patience matters about as much again when the supervisor finishes the task. All three are about how
the supervisor behaves, none about a signal the robot produces.

Live sessions with a real person (not affected by the bug) are mixed: the first asking session used
27% fewer human steps than the clone-everything session with higher success; the second was worse.

## The method as first tested, in one paragraph

The robot keeps a record of where it succeeds on its own, at two speeds: recently and over its whole
history. From that record it manages its own supervision. Where it recently succeeds, it acts alone
and nothing is cloned, so RL is free to improve. Where it used to succeed and now fails, it re-learns
from its own past successful actions. Where it has never managed, it asks the human for help. The
human answers a request in one of three ways (rescue it, let it carry on, or fail the episode) and
each answer teaches the robot something different. Human rescues are cloned in proportion to how
much the robot needed them at each state.

## The competence record

For a state $s$, the robot's **local success rate** is: of the robot's own past states near $s$, the
share from which it went on to succeed without further help.

$$
c(s) = \frac{G(s)}{G(s) + B(s) + a}, \qquad
G(s) = \sum_{g \in \mathcal{G}} w_g\, k(s, g), \quad
B(s) = \sum_{b \in \mathcal{B}} w_b\, k(s, b), \quad
k(s, x) = \exp\!\Big(-\frac{\lVert f(s) - f(x) \rVert^2}{2\sigma^2}\Big)
$$

- $f$ is PHASE's task feature map, standardised on the demos; $\sigma$ is one cross-demo spacing (the
  median distance from a demo state to the nearest state of a different demo).
- $\mathcal{G}$ (successes): the robot's states after the last takeover of an episode that succeeded,
  and the final state of every success.
- $\mathcal{B}$ (failures): the robot's states after the last takeover of an episode that failed
  (timed out, or failed by the human).
- **Takeovers are half a failure.** The robot's states before a takeover each count as 0.5 of a
  failure: the human judged it needed help, but nobody saw what it would have done. The 0.5 is
  measured: the simulated supervisors step into about half the episodes that would have succeeded
  alone. If the human then gives the episode up, those states count as full failures.
- $a$ is one imagined failure everywhere, so a state far from the whole record reads 0.
- The demos are not in the record. It measures what the robot can do, not what a human can.

Two readings come from the same sets with different weights $w$:

- $c_{\text{past}}(s)$: all evidence counts equally (the formula above).
- $c_{\text{recent}}(s)$: evidence fades with age, halving every $H$ episodes, and the imagined failure
  is replaced by the all-time reading, so a state with no recent evidence reads as it always has:
  $c_{\text{recent}} = (G_r + a\,c_{\text{past}}) / (G_r + B_r + a)$, with $G_r$, $B_r$ the faded masses.
- Why not 0 or 1: at 1, stepping in whenever the reading is low keeps it low for good. At 0, a spot
  where the human always rescues reads as if the robot never failed there, so it stops asking and
  the rescues there get little cloning weight.

A state near the demos where the robot keeps failing reads low (a fumbled grasp beside the can). A
state far from everything reads 0. Both are cases distance to the demos gets wrong.

## What the robot does with the record

| Reading at the current state | What happens |
|---|---|
| $c_{\text{recent}}$ high | It carries on alone. No cloning at this state. |
| $c_{\text{past}}$ high, $c_{\text{recent}}$ low (it has regressed) | Its own past successful actions from near here are cloned again. It also asks, for as long as the recent reading stays low. |
| Both low (it has never managed here) | It asks the human for help. |

The human may still step in unasked. A request is an offer, not a gate.

## What the human's answer teaches

| Answer to a request | Effect |
|---|---|
| Rescue (take over, then hand back or finish) | The rescue's actions are cloned, each weighted by need: $1 - c_{\text{recent}}(s_t)$ at the state it was taken in. |
| Let it carry on | If the robot then succeeds, that is ordinary success evidence and the reading rises. This is what stops the record confirming its own warnings. |
| Fail the episode, outright or after trying to rescue it | The step gets a negative reward (`--give_up_penalty`) and the robot's states that led there join the failures. The robot is blamed: it is the only thing that moves the object, so an unrecoverable state is one it caused. |

Assumptions about the human, to be checked against live sessions:

- They fail episodes they judge not worth rescuing. In two keyboard sessions the user gave up on
  22-33% of episodes.
- A rescue is the human's judgement that the state was recoverable. It is not assumed to succeed:
  early in those sessions most give-ups followed a rescue attempt (13 of 15 and 18 of 19 in the first
  10,000 steps).

## The learning objective

RL is unchanged (RLPD: SAC with a critic ensemble, demos in every batch) and stays on throughout.
Two cloning terms are added to the actor's loss, and one term to the reward:

$$
\mathcal{L}_{\text{actor}} = \mathcal{L}_{\text{RL}}
+ \lambda \,\mathbb{E}_{\text{human rows}}\big[(1 - c_{\text{recent}}(s))\,\ell_{\text{BC}}(s, a^h)\big]
+ \lambda_{\text{self}} \,\mathbb{E}_{\text{robot rows of successes}}\big[(c_{\text{past}}(s) - c_{\text{recent}}(s))_+\,\ell_{\text{BC}}(s, a^r)\big]
$$

$$
r = 10 \cdot \mathbb{1}[\text{success}] - p \cdot \mathbb{1}[\text{human fails the episode at this step}]
$$

- Cloning fades state by state as the robot becomes competent, and returns where it regresses.
- $\ell_{\text{BC}}$ is squared error on the policy's mean or the log-likelihood; which one is an open
  question (see "Action noise").

## Knobs

| Knob | Meaning | Starting value |
|---|---|---|
| $\sigma$ | Width of "near", in cross-demo spacings | 1 |
| $a$ | Imagined failures everywhere | 1 |
| Takeover weight | How much of a failure a takeover counts as | 0.5 (`--standing_takeover_weight`) |
| Half-life $H$ of $c_{\text{recent}}$ | How fast old evidence fades, in episodes | 50 (`--standing_half_life`) |
| Ask threshold and patience | The robot asks once $c_{\text{recent}}$ has been below the threshold for that many steps | 0.5 and 0.8 being compared; 3 steps (`--ask_threshold`, `--ask_patience`) |
| $\lambda$, $\lambda_{\text{self}}$ | Weights of the two cloning terms | 1 and 1 (`--bc_weight`, `--recall_weight`, with `--bc_weighting=need`) |
| $p$ | Penalty when the human fails an episode | 5 (success pays 10) |

## How it is scored

Every earlier comparison had a teacher who was better than the robot at every state, free unlimited
help, and success measured at a fixed number of environment steps. Under those conditions copying
the teacher more always wins. The scoring is therefore:

- **Steps and human steps to reach a success level.** For each run, the first evaluation at which
  mean success over the trailing 20,000 steps reaches 80% (and 90%), and the human-controlled steps
  up to then. Less human time for the same level is the goal; environment time is reported beside it.
- **Requests per episode and human steps per request**, for arms where the robot asks.
- **Success over the whole run and the last 50,000 steps**, as a check that nothing was lost.
- **Baseline:** clone every human action, with a supervisor who decides for themselves when to step in.

## Build plan

| Stage | Contents | State |
|---|---|---|
| 1 | Two-speed record; the robot asks where it reads low; supervisors that respond to requests; request display in the live window | Built and tested Dec 7 (results below): asking keeps success but is not selective |
| 2 | Cloning by need; recall of own past successes; penalty and blame on give-ups | Built and tested Dec 7 (results below): behind clone everything |
| 3 | The robot asks when stuck (own critic); human answers every request, refuses hopeless states; optional cost per request | Built Dec 7 (commit `1107c66`, 209 tests pass); 16,000-step checks only |

Code is on branch `phase-dev2`, local commits only. Flags are documented in `SETUP.md`.

## What the first version taught us

All numbers are mean evaluation success over the whole run / over the last 50,000 steps, 4 seeds,
Can with rotation on and random placement unless stated. "Clone everything" clones every human
action with weight 1.

### Rules that drop human steps lose

| Simulated human | Clone everything | Outcome rule | Recovery only (v1 labels) | No cloning |
|---|---|---|---|---|
| Steps in near the demos, expert hands | 0.73 / 0.94 | 0.78 / 0.97 | 0.64 / 0.91 | 0.40 / 0.75 |
| Same, half the humans unreliable | 0.59 / 0.87 | 0.62 / 0.89 | n/a | 0.43 / 0.76 |
| Same, half the humans keyboard-clumsy | 0.65 / 0.86 | 0.70 / 0.92 | 0.55 / 0.80 | 0.27 / 0.57 |
| Steps in near the demos, never hands back | 0.81 / 0.97 | 0.81 / 0.96 | 0.59 / 0.90 | n/a |
| Finisher (value trigger) | 0.83 / 0.97 | 0.84 / 0.96 | 0.71 / 0.92 | 0.41 / 0.72 |
| Releaser (value trigger) | 0.78 / 0.94 | 0.79 / 0.96 | 0.70 / 0.93 | 0.34 / 0.72 |
| Releaser who pauses on 30% of steps | 0.74 / 0.91 | 0.73 / 0.93 | n/a | n/a |
| Finisher who pauses on 30% of steps | 0.75 / 0.93 | 0.73 / 0.91 | n/a | n/a |
| Releaser who idles 20 steps before each hand-back | 0.68 / 0.89 | 0.66 / 0.89 | 0.64 / 0.87 | n/a |

- Version 1's shaping added nothing on top of its labels (0.01-0.03 lower over the whole run in the
  first three settings).
- The allocator (learned per-step weights) beat clone-everything only with unreliable humans (0.66
  against 0.59). It was 0.69 +- 0.05 with the releaser, 0.81 with the finisher and 0.70 +- 0.04 with
  the pausing releaser, against 0.78, 0.83 and 0.74 for clone everything.
- The outcome rule grades whole takeovers by episode success and by distance gained toward the demos,
  at a matched cloning amount. It never lost to clone-everything and never clearly beat it.

- With a releaser who idles 20 steps before each hand-back, recovery only clones 68% of human steps
  and skips most of the idle ones, and still does not win (0.64 / 0.87 against 0.68 / 0.89). Idling
  costs every rule about 0.10 and the human share of steps ends at 40% instead of 24%.
- Pauses cost both rules 0.04-0.07 with either human, and steps per success at the end rise from 71
  to 93 with the finisher: the robot inherits the teacher's pace.
- Version 1's shaping on top of clone everything hurts: 0.65 / 0.90 and 0.74 / 0.89 against
  0.78 / 0.94 and 0.83 / 0.97.

### The finish is not special

With the finisher, cloning the recovery plus the last 15 steps scored 0.77; the recovery plus 15 steps
scattered through the takeover scored 0.81. Both clone 69% of human steps (recovery only: 57%). More
copying helps; where it sits in the takeover does not.

### Distance to the demos is the wrong yardstick for credit

On two live sessions (first 30,000 steps each), cloning weight per human step relative to clone
everything:

| Takeover graded by | Pick-up rescues | Carry rescues | Takeovers that began within 2 spacings of the good states |
|---|---|---|---|
| Episode succeeded | 1.00 / 0.95 | 0.99 / 1.26 | 0.98 / 1.29 |
| Ended nearer the good states | 1.06 / 1.07 | 0.24 / 0.65 | 0.27 |
| Both (the outcome rule) | 1.04 / 1.01 | 0.45 / 0.94 | 0.46 / 0.57 |
| Rise in local success rate (earlier definition: the 20 states before each takeover as full failures) | 0.99 / 0.92 | 1.07 / 1.37 | 0.92 / 0.78 |

A third of the takeovers began near the good states, and a distance-based grade barely counts them.

### Action noise

The robot's intended action changes by 0.02-0.08 per step, as smoothly as a person's. Its sampled
action sits 0.3-0.5 from the intended one (scale -1 to 1): 0.49 at 4,000 steps and 0.31 at 60,000 in
live sessions, 0.30 at 20,000 in simulation. All runs so far clone with squared error, which trains
only the mean. Q-OIL clones with the log-likelihood, which also narrows the spread. The direct test
(results below) confirms it: the noise halves.

## Live sessions (the user at a keyboard, rotation off)

| Session | Task | Rule | Steps | Human share of steps | Untouched episodes that succeed | Notes |
|---|---|---|---|---|---|---|
| Dec 7, 02:26 | Lift, random placement | Clone everything | 40,001 | 45% falling to 11% | all | 67% of takeovers handed back; robot then succeeds 88% |
| Dec 7, 13:19 | Can, fixed start | Clone everything | 60,001 | 45% falling to 1% | 86-89% from 20,000 steps | 22% of episodes given up; 49% of hand-backs led to success |
| Dec 7, 14:05 | Can, fixed start | Outcome rule | 30,001 | 35% falling to 1% | 77% in 20,000-30,000 | 4,827 human steps against 8,125 for the same stretch of the session above |

- The user supervises by recover-and-release, and changes strategy within a session: once the robot
  mostly succeeds, they fail slow episodes instead of rescuing them.
- A value-based trigger (no new best expert-critic value for 1 second, or clear lost ground) fires
  before the user's takeover in 87% of the Lift episodes they touched and in 22% of those they left
  alone. "More than 3 spacings from the demos" fires in 85% and 52%.
- Q-OIL was collected with rotation off and with every episode starting from the same object
  placement. Both are options here (`--no-rotation`, `--fixed_start`). With a fixed start the robot was
  reliable by 20,000-30,000 steps.

## Results for version 2

### Correction and same-code results (December 8)

**The bug.** From commit `0ea501d` (December 7, 18:23) to `b81f527`, `--value_refuse=0` did not mean
"never": the test was a bare `value < value_refuse`, so every simulated supervisor ended the episode
without a rescue wherever the expert critic scored the state below zero. In clone-everything runs
that is 59-64 episodes per 120,000 steps (none in the morning's code), each replacing a futile
takeover of up to 150 steps. Fixed in `51ec632`; runs from that window are reproduced with
`--value_refuse=1e-6`. Found by comparing the saved steps of an old and a new baseline run.

**What is comparable.** Runs from before 18:23 on December 7 (`famX_bcall`, `famX_outcome` and the
rest of that day's grid) must not be compared with runs made since. Runs made since are comparable
with each other: `bcallnew`, `wait30`, `wait45`, `stucknew`, `bcall2x`, `stuckgu`, `agree`,
`agreepred`, `bcallgu`, `recall`, `focus`, `stuckobey`, `stuckref`, `stuckpen`. The table that follows
this section ("Asking when stuck, December 7") compares across the window: its asking rows are
right, its clone-everything rows are the morning's supervisor who always attempts a rescue.

Thousands of environment steps / thousands of human steps, Can, 120,000 steps, same code:

| Arm | Hands back, to 80% | Hands back, to 90% | Finishes, to 80% | Finishes, to 90% |
|---|---|---|---|---|
| Clone everything, supervisor always attempts (morning code, 4 seeds) | 75 / 36.0 | 120 / 50.5 | 52 / 29.1 | 65 / 33.8 |
| Clone everything, supervisor declines hopeless states (4 seeds) | 55 / 25.0 | 79 / 31.7 | 45 / 23.4 | 85 / 36.3 |
| + supervisor waits 30 steps, not 20 (2 seeds) | 50 / 21.0 | 85 / 30.7 | 42 / 19.6 | 78 / 29.1 |
| + supervisor waits 45 steps (2 seeds) | 82 / 30.0 | 110 / 34.2 (1 of 2) | 40 / 17.7 | 50 / 20.6 |
| Asking when stuck, human answers or declines (3 seeds) | 62 / 24.4 | 82 / 30.5 (2 of 3) | 50 / 22.0 | 78 / 30.9 (2 of 3) |
| Cloning weight doubled (4 seeds) | 49 / 22.7 | 75 / 30.5 | 46 / 22.3 | 62 / 27.6 |
| Intervention sampling (4 seeds) | 50 / 22.8 | 69 / 28.4 | 41 / 20.7 | 54 / 24.9 |
| Asking + termination penalty of 5 (4 seeds) | 76 / 29.8 | 103 / 37.1 (3 of 4) | 50 / 22.6 | 59 / 25.1 |
| Stuck rule, human ignores needless requests (4 seeds) | 65 / 27.4 | 100 / 37.3 | 45 / 23.3 | 59 / 27.4 |
| The same + trouble predictor, first version (4 seeds) | 54 / 26.2 | 76 / 33.2 | 44 / 25.1 | 65 / 33.6 |

- Asking against clone everything on matched seeds at 120,000 steps: 37.2k against 41.6k human steps
  (hands back) and 40.7k against 46.1k (finishes); success over the last 50,000 steps 0.90 against
  0.91 and 0.89 against 0.93.
- Declining hopeless rescues is the large effect: 36.0k to 25.0k and 29.1k to 23.4k human steps to 80%.
- The termination penalty makes asking slower and ends lower (0.85 against 0.87; 0.89 against 0.95).
- Doubling the cloning weight, intervention sampling and the predictor add nothing clear over the
  same-code baseline. Recall and the penalty on plain cloning (150,000-step runs) are level with it.

**Other things tried on December 8 and dropped.** A separate value function for "what a human rescue
is worth" ranked takeover outcomes at 0.53-0.61 in simulation and 0.50 on a live session (0.5 is
chance). Using the human's recorded next action in the critic's target was rejected by design: it
makes the robot's own value read high at rescue states and turns the RL term into a second cloning
signal (branch `phase-follow-targets`). A hand-back signal ("I've got it!") was built, tried in one
live session, ignored 98% of the time, and removed.

**Live sessions, December 8.** Second asking session (30,000 steps): 5,030 human steps, success
67 / 64 / 68% per 10,000 steps against 66 / 76 / 85% in the first. Real drops while the robot held
the can: 37 against 18. By the last third 15 of 16 drops were releases the policy intended, a median
of 9 cm short of the put-down point; the person ended those episodes, which taught the robot nothing
(a given-up episode was stored like one cut short by the time limit). The person completes the
put-down in under 1% of takeovers, so the robot has no cloned example of it. Across sessions about
a quarter of real drops (29 of 113) came from action noise alone; in simulation log-likelihood
cloning lowers gripper commands flipped against the policy's intent from 16.4% to 9.2% of holding
steps and real drops from 2.66 to 1.83 per 1,000. Open: `--give_up_terminal` (an episode the
supervisor ends becomes a real failed ending for the critic) and `--bc_loss=log_prob`, both untested
live.

### Asking when stuck (December 7, late evening)

*Read with the correction above: the clone-everything rows here are the morning's supervisor, who
always attempts a rescue, so the saving shown is mostly the effect of declining hopeless rescues.*

Clone everything in every arm; the robot asks when its own value estimate has set no new best for 20
steps or has lost ground; the simulated human answers every request. 4 seeds, 120,000 steps.
Cells: thousands of environment steps / thousands of human steps to reach that evaluation success.

| Arm | Releaser, to 80% | Releaser, to 90% (inside 120,000 steps) | Finisher, to 80% | Finisher, to 90% |
|---|---|---|---|---|
| Clone everything, supervisor decides alone | 75 / 36.0 | 2 of 4 seeds, at about 45 | 52 / 29.1 | 65 / 33.8 |
| Asks when stuck, human answers | 60 / 24.0 | 3 of 4 seeds, 98 / 33.9 | 42 / 20.1 | 73 / 29.4 (3 of 4) |
| + human refuses hopeless states | 70 / 24.8 | 3 of 4 seeds, 102 / 31.5 | 45 / 19.1 | 64 / 24.4 |
| + penalty of 1 per request | 69 / 25.4 | 4 of 4 seeds, 92 / 31.0 | 54 / 22.7 | 79 / 28.4 |

At 120,000 steps:

| Arm | Releaser: success whole / last 50k | Releaser: human steps | Finisher: success whole / last 50k | Finisher: human steps |
|---|---|---|---|---|
| Clone everything, supervisor decides alone | 0.68 / 0.88 | 50,300 | 0.74 / 0.92 | 52,700 |
| Asks when stuck, human answers | 0.67 / 0.90 | 38,600 | 0.76 / 0.92 | 42,000 |
| + human refuses hopeless states | 0.66 / 0.87 | 35,100 | 0.79 / 0.95 | 37,600 |
| + penalty of 1 per request | 0.64 / 0.90 | 36,900 | 0.73 / 0.90 | 38,200 |

- Human time to 80% falls by 22-34% in every asking arm, and total human steps by 20-30%.
- Requests settle at about 0.3 per episode, at 50-75 human steps each.
- Refusal saves a little more human time at no cost in success. The per-request penalty adds nothing
  clear.
- The releaser's 90% column is cut off by the 120,000-step runs; it is read as seeds that got there.

One live session (Can, fixed start, rotation off, 30,000 steps, the user at the keyboard):

| | Clone everything | Outcome rule | Asks when stuck |
|---|---|---|---|
| Human steps | 8,125 | 4,827 | 5,971 |
| Episodes succeeding, per 10,000 steps | 49 / 67 / 79% | 50 / 67 / 77% | 66 / 76 / 85% |
| Untouched episodes succeeding, 20-30k | 86% of 42 | 77% of 61 | 95% of 39 |
| Robot's own pick-up attempts that lift | 29 / 74 / 87% | 60 / 75 / 89% | 68 / 93 / 98% |
| Episodes given up | 39 of 127 | 50 of 153 | 29 of 136 |

In that session 72% of the user's takeovers followed a request; in the last 10,000 steps they answered
about half the requests, so late on the stuck rule asks too often. 73% of their steps came before the
can was first lifted. An offline check on this session: a small model trained only on earlier steps
predicts trouble within the next 40 steps with a ranking score of 0.73-0.78 at 5-15k steps and
0.86-0.91 after 20k (0.5 is chance), which is the case for the learned predictor now being built.

### First tests (December 7, afternoon and evening)

Simulated releaser and finisher on Can, clone everything in every arm unless stated, 4 seeds.
Cells: thousands of environment steps / thousands of human steps to reach that evaluation success.

| Arm | Releaser, to 80% | Releaser, to 90% | Finisher, to 80% | Finisher, to 90% |
|---|---|---|---|---|
| Clone everything, supervisor decides alone (baseline) | 75 / 36 | 120 / 51 | 52 / 29 | 65 / 34 |
| Outcome rule (version 1 era, matched cloning amount) | 59 / 30 | 100 / 44 | 46 / 28 | 65 / 36 |
| + asks where the record reads below 0.5 | 76 / 36 | 112 / 47 | 48 / 27 | 84 / 40 |
| + asks where the record reads below 0.8 | 79 / 37 | 115 / 48 | 46 / 26 | 68 / 35 |
| + asks (0.5) + penalty on give-ups (2 seeds) | 72 / 36 | 142 / 57 | 55 / 30 | 95 / 45 |
| Cloning by need only (runs of 100,000 steps) | 80 / 40 | 1 of 4 seeds | 66 / 36 | 77 / 41 (3 of 4) |
| Full method as first written (need + recall + asks 0.5 + penalty) | 95 / 47 | 192 / 79 (3 of 4) | 80 / 45 | 115 / 58 (3 of 4) |
| Log-likelihood cloning | 81 / 44 | 116 / 56 | 61 / 34 | 76 / 40 |
| Clone everything + version 1 shaping | 108 / 57 | 166 / 77 | 71 / 44 | 122 / 66 |

Success, whole run / last 50,000 steps:

| Arm | Releaser | Finisher | Seeds, at step |
|---|---|---|---|
| Clone everything | 0.72 / 0.90 | 0.78 / 0.95 | 4, at 145,000 |
| + asks (0.5) | 0.69 / 0.90 | 0.79 / 0.92 | 4, at 145,000 |
| + asks (0.8) | 0.68 / 0.90 | 0.79 / 0.95 | 4, at 145,000 |
| Clone everything | 0.70 / 0.90 | 0.76 / 0.94 | 4, at 135,000 |
| Full method | 0.58 / 0.80 | 0.68 / 0.86 | 4, at 135,000 |
| Clone everything | 0.64 / 0.85 | 0.70 / 0.90 | 4, at 100,000 |
| Cloning by need only | 0.56 / 0.80 | 0.66 / 0.83 | 4, at 100,000 |
| Clone everything | 0.78 / 0.94 | 0.83 / 0.97 | 4, at 200,000 |
| Full method | 0.67 / 0.87 | 0.74 / 0.88 | 3 and 1, at 200,000 |
| Log-likelihood cloning | 0.69 / 0.95 | 0.83 / 0.98 | 4, at 200,000 |
| Clone everything + version 1 shaping | 0.65 / 0.90 | 0.74 / 0.89 | 4, at 200,000 |

What these show:

- **Asking where the record reads low costs nothing but saves almost nothing.** The supervisor in
  these runs stepped in only while asked and only if their own judgement agreed, so help could only
  shrink. Success held; human steps to 80% changed by between +2% and -9%. The robot asked in about every episode.
- **Cloning by need is behind.** Human actions were cloned at 74-88% of full weight, and that alone
  costs 11-25% more human steps to reach 80%.
- **The full method as first written is behind on every measure**: 32-53% more human steps to 80%,
  and about 0.10 lower success. Need-weighting explains part of the gap; recall contributed nothing.
- **Log-likelihood cloning** halves the sampling noise (0.11-0.16 against 0.29 at 200,000 steps) and
  lowers the human share of steps in the last quarter from 24-26% to 13-18%, but needs 18-21% more
  human steps to reach 80%.
- **Version 1's shaping hurts**, with either human.

Caveats on these runs:

- **Out-of-memory crashes.** With 10 runs on a 32 GB GPU, thirteen of the 28 asking and full-method runs
  crashed between 135,000 and 190,000 steps. Their logs to the crash are kept
  (`D:\599J_colab\partial_2026-12-07`), which is why some rows are read at 135,000 or 145,000 steps.
  New code uses about 3.1 GB per run by 150,000 steps; use at most 8 runs per pod.
- **Record definitions differ between arms.** In the asking runs a takeover was no evidence in the
  robot's record. In the full-method and need-only runs every takeover counted as half a failure, and
  the blame for a give-up reached only the single state at the give-up (fixed since).
- **Other results of the day** (pausing and idling humans, the allocator) are in "What the first
  version taught us".

## Related work

- **RLIF** (Luo et al., 2024): a negative reward on the action that led to a takeover, no task reward.
  Here the task reward is kept and only human-failed episodes are penalised.
- **RaC** (Hu et al., 2025): operators are instructed to rewind to a familiar state, then finish the
  sub-task; both parts are cloned. Here "familiar" is measured, and the robot says when it needs it.
- **ThriftyDAgger** (Hoque et al., 2021): the robot requests help when a state is novel or its
  estimated chance of success is low, in imitation learning. Here the same kind of estimate also sets
  how hard to clone, inside RL.
- **Self-imitation learning** (Oh et al., 2018): clone own past actions whose return beat the value
  estimate. The recall rule is this, switched on only where the robot has regressed.
- **Q-OIL, IWR, Sirius, SiLRI, HIL-SERL**: weighting or bonuses for human actions inside RL or BC. The
  closest on "where to imitate" is SiLRI.

What would be new: one outcome record, kept by the robot about itself, deciding when to ask, how hard
to clone the human, and when to fall back on its own past.

## Open questions

- Does asking save human steps, or does the robot waste environment steps failing before it asks?
- How fast should recent evidence fade, given that the policy changes every update?
- The observation has the object's pose and the gripper's, but not the arm's joint angles: some
  broken-robot states look the same as healthy ones.
- Does cloning by need beat clone-everything on anything but human effort and speed? No rule has yet.
- The recall rule pulls toward an older policy; it needs a cap.
