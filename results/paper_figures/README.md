# Candidate figures for the paper

Possible visuals for the Results and Analysis sections, made from the live sessions of Dec 8–9
(`results/*_run_results`, metrics from `results/slides/headline.csv` and each session's TensorBoard log and
`checkpoint_eval_30ep_no_person.csv`). Nothing here is in the paper yet; we pick from these.

Operators are anonymized: A = William, B = David, C = Ben. Sessions: 30k steps on Can, 10k on Lift, one per
operator and method. On Can, RLIF and Reward-DAgger-style were run by A only; fixed-time requests by C on Lift only.

Regenerate from the repository root:

```
python results/paper_figures/scripts/make_all_analyses.py   # all_metrics.csv, curves, heatmap, cost_vs_outcome, bars
python results/paper_figures/scripts/make_results_figs.py   # ratio_vs_baseline, efficiency_plane, timing_control
```

## The figures (`candidates/`, each as .pdf and .png)

| Figure | What it shows |
|---|---|
| `curve_untouched_vs_human` | Robot-alone successes (training episodes with no human step) against cumulative human steps, all methods. Robust to "the human carried the robot". |
| `curve_success_vs_human` | All successful training episodes against cumulative human steps, all methods. |
| `ratio_heatmap_rail_vs_human` | RAIL / human decides on ten metrics, per operator and task (green = RAIL better). |
| `ratio_vs_baseline` | Each method relative to human decides, per human step and per training step (geometric mean, operators as markers). |
| `efficiency_plane` | Every session as a point: successes per training step (x) against successes per human step (y). |
| `cost_vs_outcome` | Human steps spent against success of the final policy with no person present. |
| `timing_control` | Human decides vs. fixed-time requests vs. RAIL (Lift, operator C). |
| `curve_rolling_success` | Training success rate (last 20 episodes) over training steps. |
| `curve_rolling_success_vs_human` | The same against cumulative human steps. |
| `curve_success_vs_train` | Cumulative successes against training steps. |
| `curve_human_vs_train` | Cumulative human steps over training. |
| `bars_all_metrics` | Six metrics for every method and task. |

## Metrics (`candidates/all_metrics.csv`)

One row per session: successes per 1k human steps and per 1k training steps; robot-alone successes (count, per 1k
human steps, rate); human steps and human share of steps; training success rate and success over the last third;
no-person success (mean over checkpoints at ≥20k steps on Can, ≥6k on Lift; 30 episodes each); takeovers and mean
takeover length (not logged for the human-decides sessions); human and training steps until the last 20 episodes
first reach 70/80/90% success.

Successes during training include episodes in which the human helped; robot-alone successes and no-person success
do not.
