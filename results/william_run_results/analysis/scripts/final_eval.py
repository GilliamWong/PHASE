"""How good is a session's final policy on its own?  Run from the code folder, and only while no live session is open:

  python D:/599J_colab/scripts_2026-12-08/final_eval.py RUN [EPISODES] [CHECKPOINT_STEP]

Rolls out the saved policy with no person, in the session's own environment (same rotation and start settings),
acting as it does in training (sampled actions), so the episodes differ even from a fixed start. Prints the
success rate and the time successful episodes took. This is the unbiased counterpart of "success of episodes the
person never touched", which only covers episodes the person chose to leave alone.
"""
import dataclasses
import glob
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from rlpd.agent import RLPDAgent  # noqa: E402
from rlpd.env import download_dataset, read_env_args  # noqa: E402
from rlpd.train import TrainConfig, make_env  # noqa: E402

run = sys.argv[1].rstrip("/\\")
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 30
saved = json.load(open(run + "/config.json"))
config = TrainConfig(**{f.name: saved[f.name] for f in dataclasses.fields(TrainConfig) if f.name in saved})
checkpoints = sorted(glob.glob(run + "/checkpoints/step_*.pt"))
path = f"{run}/checkpoints/step_{int(sys.argv[3]):07d}.pt" if len(sys.argv) > 3 else checkpoints[-1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent = RLPDAgent.from_checkpoint(path, device)
env = make_env(read_env_args(download_dataset(config.dataset)), config)
torch.manual_seed(0)
np.random.seed(0)

lengths, successes = [], []
for episode in range(episodes):
    observation, _ = env.reset(seed=1000 + episode)
    done = False
    while not done:
        action = agent.act(observation, deterministic=False, intended_gripper=bool(saved.get("gripper_intended")))
        observation, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    lengths.append(info["episode"]["l"])
    successes.append(bool(info["is_success"]))
lengths, successes = np.array(lengths, dtype=float).reshape(-1), np.array(successes)
took = lengths[successes] / 20.0
print(f"{run[-52:]} | checkpoint {path[-15:-3]} | rotation {config.rotation}, fixed start {config.fixed_start}")
print(f"  no person, {episodes} episodes: succeeded {int(successes.sum())} of {episodes} ({successes.mean():.0%}); "
      + (f"time to success mean {took.mean():.1f} s, median {np.median(took):.1f} s (fastest {took.min():.1f}, slowest {took.max():.1f})" if successes.any() else "no successes"))
