"""Saves the robot's own critic value of every saved step of each session, for the figures that replay the asking
rule. V(s) is the ensemble-mean Q of the actor's mean action (rlpd/human.py critic_value), from the checkpoint
saved at the start of the step's 2,000-step block, as ask_retune.py does. The live session used its critic as it
was at that very step, so these values approximate the ones the live rule saw (asking_rule.py compares them).

Needs torch on the CPU and all 16 checkpoints per session. Run from the repository root, with no live session open:
  python results/visualizations/scripts/critic_values.py
Writes results/visualizations/data/critic_values/<session>.npy (one float32 per step, steps 0 to 29,999); sessions
already done are skipped.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; set before torch loads

import numpy as np
import torch

sys.path.insert(0, ".")  # the repository root, for rlpd
from live_sessions import OBS, SESSIONS, STEPS, critic_value_path, read_buffer
from rlpd.agent import RLPDAgent

BLOCK = 2000  # steps between checkpoints
torch.set_num_threads(4)

for spec in SESSIONS:
    path = critic_value_path(spec)
    if os.path.exists(path):
        print(f"{spec.person} {spec.mode}: already saved")
        continue
    obs = torch.as_tensor(read_buffer(spec.folder)[:STEPS, :OBS].copy())
    value = np.zeros(len(obs), np.float32)
    for start in range(0, len(obs), BLOCK):
        agent = RLPDAgent.from_checkpoint(f"{spec.checkpoints}/step_{start:07d}.pt", torch.device("cpu"))
        with torch.no_grad():
            block = obs[start:start + BLOCK]
            value[start:start + BLOCK] = agent.critic(block, agent.actor.mode(block)).mean(0).flatten().numpy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, value)
    print(f"{spec.person} {spec.mode}: {len(value)} values, median {np.median(value):.2f}, range {value.min():.2f} to {value.max():.2f}")
