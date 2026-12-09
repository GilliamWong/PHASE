# How people intervened, with and without asking (live Can sessions, December 8)

Figures and numbers that explain why the asking sessions needed less human help than the no-asking sessions. Six
sessions: William, David and Ben each ran one no-asking and one asking session (30,000 steps each, Can, same
settings otherwise; see `../william_run_results/README.md`). Everything here is read from the saved steps, the
request logs (`asks.npy`) and the checkpoints; no session folder was changed. Figures 8-11 show the same data
through the simulator's cameras, for Can and for Ben's four Lift sessions.

Colours in every figure: **orange = no asking, blue = asking, aqua = a request ("Help me!") showing**, light grey =
the robot in control; in the Lift scene figures, magenta = RLIF and violet = Reward-DAgger-style.

## Run

From the repository root, in this order:

```
python results/visualizations/scripts/critic_values.py   # torch on the CPU; needs every session's checkpoints
python results/visualizations/scripts/tables.py          # data/takeovers.csv, requests.csv, summary.txt
python results/visualizations/scripts/fig_maps.py        # figure 1
python results/visualizations/scripts/fig_gifs.py        # figure 2
python results/visualizations/scripts/fig_kinds.py       # figure 3
python results/visualizations/scripts/fig_requests.py    # figure 4
python results/visualizations/scripts/fig_why_asked.py   # figure 5
python results/visualizations/scripts/fig_calibration.py # figure 6 (and data/calibration.txt)
python results/visualizations/scripts/fig_competence.py  # figure 7 (and data/competence.txt)
python results/visualizations/scripts/render_scenes.py   # the simulator: data/scene/ (frames and cameras)
python results/visualizations/scripts/fig_scene.py       # figures 8 and 9 (and data/scene_summary.txt)
python results/visualizations/scripts/fig_scene_gifs.py  # figures 10 and 11
python results/visualizations/scripts/handback.py        # figure 12 (and data/handbacks.csv, handback_values.txt)
python results/visualizations/scripts/fig_matched.py     # figure 13 (and data/matched_takeovers.txt)
```

Only `critic_values.py` needs torch, and only `render_scenes.py` the simulator (both refuse to run while a live
session is open); their outputs (`data/critic_values/`, `data/scene/`) are saved, so the other scripts run with numpy,
matplotlib and Pillow alone. William's checkpoints are read from `D:/599J_runs`.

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

## Through the camera: figures 8-11

The same data drawn over the rendered scene. Every episode of these sessions starts from the same placement
(`--fixed_start`, seed 42), so one frame per task is the scene behind every path. `render_scenes.py` builds the env
as `rlpd.train.make_env` does (RobomimicEnv with the session's settings: no rotation, four-number actions, fixed
start), resets it, and renders 720 x 720 frames from the task's cameras: **the person's view** (the live window's main
view: agentview raised 0.25 m, pulled back 0.3 m, 60° field of view, as in `rlpd/live.py`), **from above**
(birdview) and, for Lift, **from the side** (sideview; Can has no side camera). `render_camera` flips MuJoCo's
upside-down buffer, so row 0 is the top of the picture. The stored hand (gripper site) and object positions are then
projected with a pinhole model from each camera's position, orientation and field of view (`scene.py`). Numbers in
`data/scene_summary.txt`.

**8. Projection check** (`figures/8_projection_check.png`). A fresh env's first state equals every session's first
stored state exactly (largest difference 0), and the observation's object and hand entries equal the simulator's
body and gripper-site positions (within 2e-8 m), which also confirms Lift's layout (cube 0:3, hand 10:13). The
projection agrees with robosuite's `project_points_from_world_to_camera` within 0.55 px in every view; the projected
object start lies 0.5-1.1 px from the centre of the object's visible pixels in a segmentation render (10 px in Can's
front view, where the bin's wall hides the can's lower half); the projected hand start lies 2-11 px from the centre of
the fingers' visible pixels (the finger bodies sit above the grip point). The cans of all successful episodes
project into the target compartment of the bin, in both views.

**9. Every episode's hand path over the scene** (`figures/9_scene_paths_can_<person>.png`,
`9_scene_paths_lift.png`). Robot steps faint grey, request steps aqua, the person's steps in the method's colour,
takeover starts as dots, failed episodes' ends as crosses (T) and squares (time limit). William: without asking,
21 of his 24 T endings came with the can on the bin side (12 with it still up, caught on the bin's dividers); with
asking, 7 of 14. David: most T endings came with the can knocked over near its start (24 of 42 without asking, 21 of
29 with). Ben: without asking his takeovers start under the arm, and his carries swing wider toward the front (hand 25
cm out halfway through the carry, against 18 cm with asking); the robot's own carries in that session follow the same
wide route (26 cm), since every human step is cloned. Lift: in the asking, no-asking and RLIF sessions help is a short
stroke down onto the cube (2,403, 4,600 and 5,496 human steps; 121, 113 and 107 successes); in the Reward-DAgger-style
session the hand wanders (2.6 m per episode against about 0.55 m, 237 steps per episode against 64-72), so only 43
episodes (36 successes) fit in 10,000 steps, with 1,265 human steps (1,552 counting the steps the arm held still after
a handover).

**10. Training over the scene** (`figures/10_scene_training_<william|david|ben>.gif`, `10_scene_training_lift.gif`).
One frame per 2,000 steps (Lift: 1,000): that block's paths, the previous block faded, takeover starts, failures, and
the human steps so far. Shown in grey, because a GIF's 256 colours would otherwise go to the photograph.

**11. Single episodes replayed** (`figures/11_replay_*.gif`, with an `.mp4` copy of each for slides). The hand's
trail coloured by who controls it, the hand and the object now, and a "Help me!" badge while a request shows, at
real time: William (asking) answering a request and handing back; David (asking) leaving a request alone while the
robot recovers; Ben (no asking) taking over in the first second; Lift Reward-DAgger-style, a request followed by a
handover. Nothing is simulated again: the arm and the object in the picture stay at their start, and a ring marks
where the object is.

Lift caveats: one session per method, all by Ben, run in the order asking, no asking, RLIF, Reward-DAgger-style
(10,000 steps each), so practice and fatigue are mixed with the methods; RLIF and Reward-DAgger-style also change
the learning (RLIF: a penalty instead of cloning; Reward-DAgger-style: cloning only, no RL update of the actor). The
Can RLIF and Reward-DAgger-style sessions are still to come.

## Hand-backs and the robot's value: figures 12-13

**The question.** Do people hand control back when the robot's own value is higher than when they took over? Tested
on every takeover, not only on examples (`handback.py`, numbers in `data/handback_values.txt`, one row per hand-back
in `data/handbacks.csv`). For a takeover whose first step is t0 and whose last human step is t1, the hand-back is step
t1 + 1, if it is still in the same episode (takeovers that end their episode have none and are counted apart). The
value is the robot's own critic (ensemble-mean Q of its mean action, from the block-start checkpoint, as in
`critic_values.py`). It is evaluated on the state the person leaves, after their actions, so V(hand-back) measures
how well the robot expects to do from where it was handed back. Per hand-back: dV = V(hand-back) - V(takeover start);
where both values fall among all robot-step values of the same 2,000-step block (same checkpoint, same point in
training); and whether the robot then finished the episode with no further takeover.

**12. Result** (`figures/12_handback_values.png`). It holds in all six Can sessions, more weakly with asking:

| Can | hand-backs | value higher at hand-back | median dV | percentile at takeover -> hand-back | robot then finished alone |
|---|---|---|---|---|---|
| William, no asking | 54 | 94% | +1.46 | 37% -> 56% | 65% |
| William, asking | 48 | 58% | +0.10 | 39% -> 45% | 77% |
| David, no asking | 81 | 73% | +0.24 | 48% -> 60% | 23% |
| David, asking | 89 | 67% | +0.19 | 38% -> 48% | 28% |
| Ben, no asking | 151 | 72% | +0.33 | 22% -> 40% | 30% |
| Ben, asking | 211 | 70% | +0.15 | 25% -> 38% | 25% |
| pooled, no asking | 286 | 76% | +0.43 | 30% -> 53% | 35% |
| pooled, asking | 348 | 68% | +0.16 | 31% -> 42% | 33% |

Every session's dV is above zero by a Wilcoxon signed-rank test (p from 0.002 for William asking to 5e-13 for Ben no
asking), and the result is the same on the 97% of hand-backs that fall in the same 2,000-step block as their takeover
(same checkpoint for both values). People take over at low values (around the 30th percentile of the robot's own
steps at that point in training) and hand back nearer the middle. With asking the rise is smaller: people hand back
sooner, at a lower value, and the robot then finishes alone about as often. A higher value at hand-back does go with a
better outcome: pooled, the robot finished with no further takeover after 39% of hand-backs whose value rose, against
22% when it did not (no asking; 38% against 21% with asking). In the asking sessions, takeovers that answered a
request and those that did not rose equally often (68% and 67%).

Two cautions. The value rises with task progress, so a person who moves the task forward raises it whatever they
intend; the test shows that hand-backs come after progress, not that people watch the robot's value. And the robot
alone raises its value over windows of the same length too (median +0.84 to +1.00 pooled), more than the takeovers
do in 58-75% of cases; those windows come mostly from moments the robot was doing well, so they are context, not a
counterfactual.

**13. Matched takeovers, no asking beside asking** (`figures/13_matched_<kind>_<person>.gif`, each with an `.mp4`).
For each person, two panels synchronized at the takeover's first step: the scene replay (the person's view) above a
strip with the robot's value over the same seconds, the takeover shaded in the mode's colour, requests in aqua, the
hand-back marked, and a moving cursor; from 3 s before the takeover to 3 s after the hand-back (or the episode's
end). Two kinds: *handed back, robot finished* (the person hands back and the robot succeeds with no further
takeover) and *last takeover, then T* (the last takeover of an episode the person ended with T). **Selection rule**,
the same for every session: among takeovers of that kind that start between steps 10,000 and 20,000 and not at an
episode's first step, the one whose length is nearest the median length of those candidates (earliest on a tie). The
picks and their candidate counts are in `data/matched_takeovers.txt`. William's no-asking session has no T episode
in steps 10,000-20,000, so its T example comes from step 6,247 (the rule applied to the whole session). In William's
handed-back pair, for example, the no-asking takeover starts at value 0.19 after a fall and hands back at 1.63; the
asking one starts at 0.89 just after a request and hands back at 1.57.

**Lift** (`figures/12_handback_values_lift.png`). Critic values were computed for Ben's four Lift sessions and
William's four (Reward-DAgger-style, RLIF, no asking, asking, in that order; computed at 23:33 once no live session
was running). Reward-DAgger-style sessions are left out of the hand-back test: once a person takes an episode over it
stays theirs, so there is no hand-back. RLIF's critic learns from -1 per takeover and no success reward, so its dV is on
another scale (compare its percentiles, not its dV). The value is higher at hand-back in five of six sessions:

| Lift | hand-backs | value higher at hand-back | median dV | percentile at takeover -> hand-back | robot then finished alone |
|---|---|---|---|---|---|
| Ben, asking (1st) | 60 | 58% | +0.02 | 40% -> 46% | 53% |
| Ben, no asking (2nd) | 89 | 64% | +0.51 | 54% -> 69% | 53% |
| Ben, RLIF (3rd) | 128 | 69% | +0.05 (RLIF scale) | 49% -> 69% | 47% |
| William, RLIF (2nd) | 47 | 79% | +0.08 (RLIF scale) | 43% -> 91% | 51% |
| William, no asking (3rd) | 16 | 50% | -0.00 | 72% -> 71% | 50% |
| William, asking (4th) | 30 | 67% | +0.17 | 29% -> 68% | 77% |

Wilcoxon p ranges from 0.004 to 2e-8 where the value rose; William's no-asking Lift session (16 hand-backs, p = 1)
shows no rise: there he took over when the robot's value was already high (72nd percentile) and handed back at the
same level. As on Can, the robot more often finished alone after a hand-back whose value had risen (e.g. Ben no
asking 60% against 41%; William asking 85% against 60%).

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
- Lift appears only in figures 8-12 (Ben's four sessions; William's four only in figure 12, which picks up any
  finished session under `results/william_run_results/lift_sessions`); the older seven-number-action sessions are not
  included.
- Lift: success is read from the terminal flag (mask 0), since the RLIF sessions give no success reward; in the
  other sessions it coincides exactly with the reward of 10. Ben's asking Lift session was closed at step 10,029; its
  first 10,000 steps are used. In the Reward-DAgger-style session the request log marks every step after a takeover
  as asked (the episode is the person's); those steps are drawn as the person's, not as requests.

## Files

- `figures/`: the figures above.
- `data/takeovers.csv`: every takeover (place, phase, kinds, request showing, steps since the request).
  `data/requests.csv`: every request (place, phase, answer, what followed). `data/summary.txt`, `calibration.txt`,
  `competence.txt`, `scene_summary.txt`, `handback_values.txt`, `matched_takeovers.txt`: the numbers quoted here.
  `data/handbacks.csv`: every hand-back with its values. `data/critic_values/`: the robot's critic value per step
  (Can and Lift). `data/scene/`: the rendered frames per task and view, and each camera's pose and field of view
  (`<task>_cameras.json`, with the checks of figure 8).
- `scripts/live_sessions.py` (loading, shared definitions), `asking_rule.py` (the rule replayed), `events.py`
  (takeovers and requests with their kinds and phases), `style.py` (colours, map layout), `scene.py` (projection onto
  the frames, path drawing), `render_scenes.py` (the frames), and one script per figure.
- `scripts/fig_takeover_swarm.py`: the slide-6 GIF of every Can takeover at once, no asking beside asking
  (writes `results/slides/figures/13_all_takeovers*`).
