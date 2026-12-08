# PHASE: Algorithmic Contribution

Version 2 · December 7, 2026 · William Gong

This version replaces the November 11 write-up (intervention splitting: clone the recovery, shape the
rest). That method did not survive testing; the reasons are in "What the first version taught us". The
old text is in this file's git history.

**Status:** design settled on December 7; stage 1 is being built. Results are added to the last
sections as they come in.

## The method in one paragraph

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
the teacher more always wins, so any rule that copies less loses by construction. The scoring below
is chosen to break that.

- **Success against human steps used**, not only against environment steps.
- **Requests**: how many, and the share the human answered with "carry on".
- **Steps per success at the end** (speed), with a teacher who is competent but slow.
- **Learning speed and where it converges**, whole run and last 50,000 steps.
- **Control:** matched cloning amount, so a difference is due to where cloning goes.
- **Baseline to beat:** clone every human action, with a supervisor who decides for themselves when
  to step in.
- **Ablations:** no asking; no recall of own past; no need weights; no penalty.

## Build plan

| Stage | Contents | Scored on | State |
|---|---|---|---|
| 1 | Two-speed record; the robot asks; a simulated supervisor that answers requests (rescue, carry on, fail); request display in the live window | Human steps for the same success | built Dec 7 (commit `f9df360`, 203 tests pass); first simulated test launched Dec 7 |
| 2 | Cloning by need; recall of own past successes; penalty on human-failed episodes and blame in the record | Learning speed, convergence, speed | built Dec 7 (205 tests pass, 12,000-step check clean); first simulated test launched Dec 7 |

Already in the code (branch `phase-dev2`, local): the all-time record and its use as a takeover-level
grade (`--takeover_outcome_signals standing`, commit `51673e2`); `--give_up_penalty` (`204641c`);
the distance gauge `--live_gauge` (`32bbd56`); `--fixed_start` (`600c513`); the value-gate
simulated humans with give-up, pauses and idling (`c10352b`, `3faf4d8`).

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

Nothing yet. Tables go here per stage, with the scoring above.

Stage 1 as built: the robot asks while its recent reading is below the threshold. It does not yet
tell "regressed" from "never managed"; that needs stage 2's recall. A simulated supervisor keeps
judging by its own trigger but starts a takeover only while asked, so a needless request is declined
and a robot that does not ask is left alone. First test: clone everything with asking at thresholds
0.5 and 0.8, releaser and finisher, against clone everything with a supervisor who decides alone
(0.78 / 0.94 and 0.83 / 0.97, with the human taking about 35% and 37% of steps).

### Running on December 7 (to be filled in)

All with the simulated releaser and finisher on Can, 4 seeds, 200,000 steps unless stated.

| Test | Question | Result |
|---|---|---|
| **Full method** (`--bc_weighting=need --recall_weight=1 --ask_threshold=0.5 --give_up_penalty=5`) | Does it match clone-everything's success with fewer human steps, or learn faster? | pending (due about 18:10) |
| Stage 1: clone everything + asking, threshold 0.5 and 0.8. These runs use an earlier record in which a takeover was no evidence at all | Does asking cut human steps at the same success? | pending (due about 17:45) |
| Asking + penalty when the human fails an episode (2 seeds) | What does the penalty add? | pending (due about 17:45) |
| Pausing finisher: clone everything, outcome rule | Does selection beat clone-everything with noisy hands? | No. Clone everything 0.75 / 0.93, outcome rule 0.73 / 0.91 (4 seeds each). Pauses cost both about 0.07 against the clean finisher, and steps per success at the end rise from 71 to 93. |
| Idling releaser (20 idle steps before each hand-back): clone everything, recovery only, outcome rule | Does recovery-only win when the data holds what it was built to drop? | No. Clone everything 0.68 / 0.89, outcome rule 0.66 / 0.89, recovery only 0.64 / 0.87 (4 seeds each), although recovery only clones 68% of human steps and skips most of the idle ones. Idling costs every rule about 0.10 against the plain releaser and the human share of steps ends at 40% instead of 24%. |
| Log-likelihood against squared-error cloning (clone everything) | Success and action noise | Sampling noise at 200,000 steps falls from 0.29 to 0.11-0.16, and the human share of steps in the last quarter from 24-26% to 13-18%. Success: finisher 0.83 / 0.98 against 0.83 / 0.97; releaser 0.69 / 0.95 against 0.78 / 0.94, so it starts slower with the releaser and ends level. |
| Clone everything plus v1 shaping | Does shaping help on top of clone-everything? | No, it hurts: releaser 0.65 / 0.90 against 0.78 / 0.94; finisher 0.74 / 0.89 against 0.83 / 0.97 (4 seeds each), with more human steps in every quarter. |

Not yet run (needs funding, about $2.60 per 8 runs): cloning by need alone with a supervisor who
decides for themselves, which is the ablation that says whether need-weighting itself helps; the
full method without recall; the full method without the penalty.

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
