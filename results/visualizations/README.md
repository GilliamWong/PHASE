# How people intervened, with and without asking (live Can sessions, December 8)

Figures and numbers that explain why the asking sessions needed less human help than the no-asking sessions. Six
sessions: William, David and Ben each ran one no-asking and one asking session (30,000 steps each, Can, same
settings otherwise; see `../william_run_results/README.md`). Everything here is read from the saved steps, the
request logs (`asks.npy`) and the checkpoints; no session folder was changed.

Colours in every figure: **orange = no asking, blue = asking, aqua = a request ("Help me!") showing**, light grey =
the robot in control.

## Run

From the repository root, in this order:

```
python results/visualizations/scripts/critic_values.py   # torch on the CPU; needs all 16 checkpoints per session
python results/visualizations/scripts/tables.py          # data/takeovers.csv, requests.csv, summary.txt
python results/visualizations/scripts/fig_maps.py        # figure 1
python results/visualizations/scripts/fig_gifs.py        # figure 2
python results/visualizations/scripts/fig_kinds.py       # figure 3
python results/visualizations/scripts/fig_requests.py    # figure 4
python results/visualizations/scripts/fig_why_asked.py   # figure 5
python results/visualizations/scripts/fig_calibration.py # figure 6 (and data/calibration.txt)
python results/visualizations/scripts/fig_competence.py  # figure 7 (and data/competence.txt)
```

Only `critic_values.py` needs torch; its output (`data/critic_values/`) is saved, so the other scripts run with numpy
and matplotlib alone (safe while a live session is open). William's checkpoints are read from `D:/599J_runs`.

## Definitions

- **Takeover**: a run of consecutive steps with the person in control (as in `pair_analysis_np.py`). Its place is
  the hand (gripper) position at its first step. 20 steps = 1 s.
- **Episode outcome**: success (reward 10), ended with T (shorter than 400 steps, no success), time limit (400
  steps). The last episode of each session is cut off at 30,000 steps and counted as unfinished.
- **Can lifted / held / real drop**: `drop_true.py`'s definitions. Lifted: more than 4 cm above its start height.
  Held: lifted, and the hand within the session's usual holding distance + 2 cm. Real drop: the robot held it, and
  within 8 steps it is more than 6 cm farther from the hand than usual (not the put-down of a success).
- **Can lying over**: its axis more than 45° off vertical while not lifted.
- **Put-down point**: the median resting place of the can at the end of successful episodes, all sessions pooled
  (x 17.6, y 35.1 cm; the can starts at x 16.8, y -35.2 cm).
- **Task phase** at a step (exclusive): *placing* the can is within 10 cm (sideways) of the put-down point;
  *carrying* the can is held; *grasping* the hand is within 5 cm of the can's centre; *reaching* otherwise.
- **The robot's critic value**: its own critic's value of the state (ensemble-mean Q of its mean action), from the
  checkpoint saved at the start of each 2,000-step block (as `ask_retune.py`). The live rule used the critic of that
  very step, so this is an approximation: the replayed rule agrees with the logged one on 96-97% of robot steps.
- **The asking rule** (`rlpd/human.py` StallTest, `rlpd/train.py`): *stalled* = the value has set no new best for 30
  steps; *regression* = it has been more than 0.5 below its best for 3 steps in a row. The test restarts at each
  episode start and whenever control comes back from the person. A request stays up at least 20 steps unless a
  takeover answers it.
- **Kinds of takeover** (judged from the steps before its first step, inside its episode; a takeover can have
  several; thresholds were set by hand, not fitted):
  - *stalled* / *regression*: the replayed asking rule fired in the 20 steps (1 s) before. Same rule for both modes.
  - *can dropped*: a real drop by the robot in the 40 steps before.
  - *can knocked or tipped*: the can is lying over, or it slid 3 cm or more sideways in the 40 steps before while
    nobody held it.
  - *hand moving away*: the can is not held and the hand-to-can distance grew by 2 cm or more over the last 10 steps.
  - *carry not progressing*: the robot held the can for the last 20 steps, outside the placing zone, and brought it
    less than 2 cm closer to the put-down point.
  - *early in the episode*: the takeover began in the episode's first 40 steps (2 s).
  - *resumed after handing back*: it began within 20 steps (1 s) of the person's previous takeover in the episode.
  - *none detected*: none of the above.
- **A request's answer**: a takeover within 40 steps of its start, else the episode ended with T within 40 steps,
  else left alone. (The earlier `william_run_results` README counted T within 60 steps: 14% instead of 11% here.)
- **Request before a takeover**: a request showed at some step in the 40 steps up to and including the takeover's
  first step. **Request in a failed episode**: one showed at any step of it.

## Figures

**1. Where takeovers started** (`figures/1_takeover_map_top.png`, `1_takeover_map_side.png`). Hexagon maps (3-cm
cells) of the hand position at each takeover's start, from above and from the side, no asking beside asking for
each person, with the robot's own late successful paths in grey. In every session most takeovers start around the
can before it is lifted (75-86%). Asking did not move help much in space; it changed when and for how long people
helped. The one clear spatial difference is Ben's no-asking cluster at the hand's starting point: 45 takeovers
(4,394 human steps) with the hand still within 4 cm of where it starts, against 15 (1,540) with asking.

**2. Takeover places over training** (`figures/2_takeovers_over_training_<person>.gif`). One frame per 2,000 steps;
older points fade; asking panels also show where requests started (aqua rings); below, each session's human steps
so far. William's asking curve flattens early (1,668 human steps in the first 10k against 2,984); Ben's two curves
run together until about 14k steps and then split (5,644 against 3,651 human steps in 10-20k).

**3. Kinds of takeover** (`figures/3_takeover_kinds.png`, `3_takeover_phase_and_request.png`). Counts and the human
steps they cost, per person and pooled. Pooled, no asking -> asking: takeovers 350 -> 391, human steps 25,096 ->
19,632. Help shifted toward moments the robot flags (stalled 89 -> 135 takeovers, regression 59 -> 89) and away
from early-episode takeovers (90 -> 70; 9,029 -> 5,837 human steps), tipped-can rescues (40 -> 28; 2,509 -> 1,229)
and unexplained ones (64 -> 59; 4,083 -> 2,463). Reaching is the phase at two thirds of all takeovers in both modes
(233 -> 257); human steps spent in carrying and placing fell from 5,271 to 2,393. With asking, 55% of takeovers
(214 of 391) began while a request was showing: William 86%, David 50%, Ben 50%.

**4. When and where the robot asked** (`figures/4_raster_<person>.png`, `4_request_map.png`). One row per episode,
one column per step: robot, person, request showing, and failures on the right. William: 86% of his asking
takeovers answered a request, and he touched 7% of episodes after 20k steps (17% without asking). David: about the
same total help, but with asking it came early and then stopped (he touched 14% of episodes after 20k steps, 38%
without). Ben: without asking he took control in the first second of 68 of 134 episodes; with asking in 25 of 116.
The map: requests start mostly at the can and on the way to it; Ben answered 83% of his 151 requests with a
takeover, William 51% of 90, David 40% of 132.

**5. Why the robot asked** (`figures/5_why_the_robot_asked.png`). The robot's critic value through four typical
episodes per person (from step 10,000 on, median length in each case): request answered and episode saved; request
left alone and the robot recovered; request then T; a failure with no request. Requests sit where the value goes
flat for 30 steps or drops sharply (the can falling shows as a drop of several points). William had no failed
episode without a request.

**6. How well-calibrated the requests were** (`figures/6_request_calibration.png`, numbers in
`data/calibration.txt`). Requests came before nearly every failed episode (William 14/14, David 30/33, Ben 32/34),
but many needed no help: the robot then succeeded with nobody touching after 26% of William's and 33% of David's
requests (8% of Ben's). Requests per 1,000 robot steps: 3.3, 5.4, 8.3. People who answered did so quickly: median
13, 19 and 13 steps (0.7-0.9 s) from the request to the takeover. Replaying the same rule on the no-asking sessions,
it would have been showing before 67% (William), 56% (David) and 19% (Ben) of their takeovers, against 92%, 71% and
61% with asking: without asking, Ben in particular stepped in before the robot had shown any sign of trouble. Over
training, the share of William's and David's requests left alone grew (David: 52% of requests in 20-30k were
followed by an untouched success).

**7. Competence by task phase** (`figures/7_competence_map.png`, numbers in `data/competence.txt`). Takeovers and
requests per phase per 5,000 steps, with each block's success rate (and the share of untouched successes) on top.
Reaching draws the most help everywhere. William's and David's help fades out by 20-30k steps (William asking: 4
takeovers after 20k; David asking: 9); Ben kept helping in every phase to the end (33 takeovers in the last 5k steps
with asking, 27 without), and his robot almost never succeeded untouched (at most 21% in a block).

## Findings

1. **Asking saved human time by shortening help, not by needing it less often.** Pooled, takeovers rose 12% (350 ->
   391) while human steps fell 22% (25,096 -> 19,632). The median takeover got shorter for all three: William 52 ->
   36 steps, David 41 -> 31, Ben 65 -> 37. Per person, human steps: William 4,445 -> 2,311 (-48%), David 5,881 ->
   5,595 (-5%), Ben 14,770 -> 11,726 (-21%).
2. **With asking, people stepped in when the robot signalled trouble, and quickly.** 55% of asking takeovers began
   with a request showing (William 86%), most within a second of it. Takeovers on a stalled or regressing robot rose
   (pooled 89 -> 135 and 59 -> 89).
3. **Without asking, much of the help was pre-emptive or spent on rescues, mostly Ben's.** Ben took control in the
   first second of half his no-asking episodes (68 of 134; 25 of 116 with asking), often before the robot had moved,
   and the can lay over in 82 of 134 episodes (57 of them tipped while he was in control; 14 of 116 with asking).
   These two kinds cost him about 7,100 and 2,000 human steps.
4. **The places did not change much.** 75-86% of takeovers start before the lift, around the can, in both modes.
5. **The rule is sensitive but not specific.** It came before 91-100% of failed episodes, but a quarter to a third
   of William's and David's requests were followed by the robot succeeding alone. People treated requests
   differently: Ben answered 83% with a takeover, David 40%.
6. **The time course differed by person.** William's help faded faster with asking; David's total barely changed but
   was front-loaded with asking; Ben helped heavily all session in both modes.
7. Episode success was higher in every asking session (William 80% -> 89%, David 50% -> 72%, Ben 63% -> 70% of all
   episodes, helped or not). With no person, the saved policies at 30k steps succeeded 87% -> 73% (William), 63% ->
   90% (David), 13% -> 40% (Ben) of 30 rollouts (`checkpoint_eval_30ep_no_person.csv`).

Context: on 150 no-person rollouts of William's no-asking policies, the asking rule (stall 30, drop 0.5) came before
every failure but also fired in about half of the successful rollouts (true-negative rate 0.47, balanced accuracy
0.73), while a demo-trained progress model with Reward-DAgger's two-window rank-correlation rule reached 0.95 but
fired later (mean trigger at 0.55 of the 400-step horizon on failing rollouts);
`results/baselines/gate_calibration_can.txt` and `gate_calibration_can_william_noask.npz`. That matches finding 5.

## Caveats

- **One pair per person**, three people. Differences within a person can come from the person's state that day.
- **Session order**: William ran no asking first; David and Ben ran asking first, so practice favoured their no-asking
  sessions (which still needed more help), but fatigue may have hurt them. Ben's no-asking session also shows a
  change of style that asking cannot explain by itself: the can lay over in 82 episodes, mostly tipped while he
  controlled, yet 52 of those still succeeded (it was picked up lying down).
- **The people knew which mode they were in** (a request cannot be hidden), and they could wait for the request.
- **Kinds are heuristics** with hand-set thresholds; "none detected" (59-64 pooled) is the part they do not explain.
  Without asking, the replayed rule restarts after every takeover, so it cannot fire when a person steps in within
  the first 1.5 s; its low coverage of Ben's no-asking takeovers is partly that.
- **Critic values are approximate** (block-start checkpoints): the replayed request starts fall within 10 steps of
  a logged one for 69-77% of logged requests. Figures 5 and 6 draw the logged requests for the asking sessions.

## Data notes

- Human steps here are counted over the first 30,000 saved steps and differ by up to 9 steps from the training-log
  table (Ben asking 11,726 here, 11,717 in the log, which counts finished episodes only). Takeover counts (66/51,
  102/103, 182/237) match or are close to the existing tables; 2-10 takeovers per session in David's and Ben's
  sessions run across an episode boundary and are counted once, as before.
- Two episodes last a single step and ended with T (William no asking at step 9,951; David no asking at 27,610),
  probably a repeated key press; they count as ended with T.
- The can-from-hand vector in the observation (entries 0-2) differs from the difference of the world positions by up
  to 10-19 cm at some steps; the observation's vector is used, as in `drop_true.py`, so drop counts match `drops.txt`.
- Ben's two Lift sessions and the older seven-number-action sessions are not included.

## Files

- `figures/`: the figures above.
- `data/takeovers.csv`: every takeover (place, phase, kinds, request showing, steps since the request).
  `data/requests.csv`: every request (place, phase, answer, what followed). `data/summary.txt`, `calibration.txt`,
  `competence.txt`: the numbers quoted here. `data/critic_values/`: the robot's critic value per step.
- `scripts/live_sessions.py` (loading, shared definitions), `asking_rule.py` (the rule replayed), `events.py`
  (takeovers and requests with their kinds and phases), `style.py` (colours, map layout), and one script per figure.
