"""Calibrates the Reward-DAgger-style gate (rlpd/progress.py) on robot rollouts, following the paper's procedure.

  python calibrate_progress_gate.py SESSION OUT.npz [EPISODES_PER_CHECKPOINT]     (run from the code folder, GPU free)

1. Fits the stand-in progress model on the session's demos (same function and seed as training uses).
2. Rolls out the session's saved policies with no person (every 2,000-step checkpoint, EPISODES_PER_CHECKPOINT each,
   default 10: 150 rollouts for a 30,000-step session, as the paper's 150), acting as in training, and records each
   step's progress estimate and the robot's own critic value (the asking rule's score), and the outcome.
3. Grid search (the paper's grid, Section III-B): a failed rollout should trigger the gate, a successful one not.
   Balanced accuracy BA = (TPR + TNR) / 2; among the settings within EPSILON of the best BA, the one with the lowest
   mean trigger time on failed rollouts (a gate that never fires counts as the horizon), as the paper selects.
   Also reports 5-fold cross-validated BA of that selection procedure, and the asking rule's BA on the same rollouts.
"""
import dataclasses
import glob
import itertools
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from rlpd.agent import RLPDAgent  # noqa: E402
from rlpd.data import load_demo_buffer  # noqa: E402
from rlpd.env import POSITION_AND_GRIPPER, download_dataset, read_env_args  # noqa: E402
from rlpd.human import StallTest  # noqa: E402
from rlpd.progress import fit_progress_model, rank_trend  # noqa: E402
from rlpd.train import TrainConfig, make_env  # noqa: E402

SHORT, TAU_SHORT, DROP_MIN = (20, 30, 50, 75, 100), (-0.9, -0.7, -0.5), (0.0, 0.05, 0.10, 0.20)
LONG, TAU_LONG = tuple(range(150, 451, 25)), (-0.2, 0.0, 0.1, 0.3, 0.5)
EPSILON = 0.02
PAPER = (75, -0.9, 0.05, 225, 0.0)

run, out = sys.argv[1].rstrip("/\\"), sys.argv[2]
per_checkpoint = int(sys.argv[3]) if len(sys.argv) > 3 else 10
saved = json.load(open(run + "/config.json"))
config = TrainConfig(**{f.name: saved[f.name] for f in dataclasses.fields(TrainConfig) if f.name in saved})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path = download_dataset(config.dataset)
demos = load_demo_buffer(path, config.success_reward, device, config.num_demos,
                         action_entries=None if config.rotation_actions else POSITION_AND_GRIPPER)
d = demos.split(demos.rows[: len(demos)])
progress_model = fit_progress_model(config.dataset.split("/")[0], d.observations, d.next_observations, d.masks, seed=config.seed)
env = make_env(read_env_args(path), config)

progress, value, success, length = [], [], [], []
checkpoints = [c for c in sorted(glob.glob(run + "/checkpoints/step_*.pt")) if int(c[-10:-3]) > 0 and int(c[-10:-3]) % 2000 == 0]
for c in checkpoints:
    agent = RLPDAgent.from_checkpoint(c, device)
    torch.manual_seed(0)
    for episode in range(per_checkpoint):
        observation, _ = env.reset(seed=1000 + episode)
        phis, values, done = [], [], False
        while not done:
            obs = torch.as_tensor(observation, dtype=torch.float32, device=device)[None]
            with torch.no_grad():
                phis.append(float(progress_model(obs)[0]))
                values.append(float(agent.critic(obs, agent.actor.mode(obs)).mean()))
            action = agent.act(observation, deterministic=False, intended_gripper=bool(saved.get("gripper_intended")))
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        progress.append(phis); value.append(values); success.append(bool(info["is_success"])); length.append(len(phis))
    print(f"{c[-18:]}: {sum(success[-per_checkpoint:])} of {per_checkpoint} succeeded", flush=True)

horizon = config.horizon
P = np.full((len(progress), horizon), np.nan)
for i, p in enumerate(progress):
    P[i, :len(p)] = p
success, length = np.array(success), np.array(length)
np.savez(out, progress=P, success=success, length=length, value=np.array([np.pad(v, (0, horizon - len(v)), constant_values=np.nan) for v in value]))


def windows_trend(L):
    """rho at each step (NaN until the window is full or after the episode ends), and the drop below the window max."""
    rho, drop = np.full(P.shape, np.nan), np.full(P.shape, np.nan)
    for i in range(len(P)):
        n = length[i]
        if n < L:
            continue
        w = np.lib.stride_tricks.sliding_window_view(P[i, :n], L)
        rho[i, L - 1:n] = rank_trend(w)
        drop[i, L - 1:n] = w.max(-1) - w[:, -1]
    return rho, drop


short = {L: windows_trend(L) for L in SHORT}
long_ = {L: windows_trend(L)[0] for L in LONG}


def evaluate(cfg, rows):
    ls, ts, dm, ll, tl = cfg
    rho_s, drop = short[ls]
    fire = ((rho_s[rows] < ts) & (drop[rows] >= dm)) | (long_[ll][rows] < tl)
    fired = fire.any(1)
    first = np.where(fired, fire.argmax(1), horizon)
    fail = ~success[rows]
    tpr = fired[fail].mean() if fail.any() else np.nan
    tnr = (~fired[~fail]).mean() if (~fail).any() else np.nan
    return 0.5 * (tpr + tnr), tpr, tnr, (first[fail] / horizon).mean() if fail.any() else np.nan


def select(rows):
    scores = {cfg: evaluate(cfg, rows) for cfg in itertools.product(SHORT, TAU_SHORT, DROP_MIN, LONG, TAU_LONG) if cfg[0] < cfg[3]}
    best = max(s[0] for s in scores.values())
    ok = [cfg for cfg, s in scores.items() if s[0] >= best - EPSILON]
    return min(ok, key=lambda cfg: scores[cfg][3]), best


everything = np.arange(len(P))
chosen, best = select(everything)
ba, tpr, tnr, t = evaluate(chosen, everything)
print(f"\n{len(P)} rollouts, {int(success.sum())} succeeded; progress model on successes: rank correlation of progress with time, median "
      f"{np.median([rank_trend(P[i, :length[i]][None])[0] for i in np.flatnonzero(success)]):.2f}")
print(f"selected (short, tau_short, drop_min, long, tau_long) = {chosen}: BA {ba:.2f} (TPR {tpr:.2f}, TNR {tnr:.2f}), mean trigger time on failures {t:.2f} of the horizon; best BA {best:.2f}")
ba, tpr, tnr, t = evaluate(PAPER, everything)
print(f"the paper's setting {PAPER}: BA {ba:.2f} (TPR {tpr:.2f}, TNR {tnr:.2f}), mean trigger time {t:.2f}")
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(len(P)), 5)
held = []
for k in range(5):
    train = np.concatenate([f for j, f in enumerate(folds) if j != k])
    cfg, _ = select(train)
    held.append(evaluate(cfg, folds[k])[0])
print(f"5-fold cross-validated BA of the selection: {np.nanmean(held):.2f} (folds {', '.join(f'{h:.2f}' for h in held)})")
# The asking rule (our method) on the same rollouts, as a reference for how hard the task's failures are to flag.
for stall, drop in ((30, 0.5), (20, 1.0)):
    fired = []
    for i in range(len(P)):
        rule = StallTest(stall, drop, 3)
        rule.reset(value[i][0])
        fired.append(any(rule.step(v) for v in value[i]))
    fired = np.array(fired)
    print(f"asking rule (stall {stall}, drop {drop}) on the robot's own critic: BA {0.5 * (fired[~success].mean() + (~fired[success]).mean()):.2f} "
          f"(TPR {fired[~success].mean():.2f}, TNR {(~fired[success]).mean():.2f})")
