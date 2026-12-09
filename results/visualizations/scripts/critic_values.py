"""Saves the robot's own critic value of every saved step of each session, for the figures that replay the asking
rule or look at the value around takeovers. V(s) is the ensemble-mean Q of the actor's mean action
(rlpd/human.py critic_value), from the checkpoint saved at the start of the step's 2,000-step block, as ask_retune.py
does. The live session used its critic as it was at that very step, so these values approximate the ones it saw.

Sessions: the six Can sessions, Ben's four Lift sessions, and William's finished Lift sessions. RLIF's critic is
trained on another reward (-1 per takeover, no success reward), so its values are on another scale; a
Reward-DAgger-style policy does not use its critic (it is trained, but the actor learns by cloning only).

Needs torch on the CPU and all checkpoints. Run from the repository root; it refuses while a live session is open:
  python results/visualizations/scripts/critic_values.py
Writes results/visualizations/data/critic_values/<session>.npy (one float32 per step); sessions already done are
skipped.
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; set before torch loads

import numpy as np

from live_sessions import (LAYOUTS, LIFT_SESSIONS, SESSIONS, critic_value_path, finished_lift_sessions, live_session_running,
                           read_buffer)

BLOCK = 2000  # steps between checkpoints


def main():
    todo = [spec for spec in SESSIONS + LIFT_SESSIONS + finished_lift_sessions("William")
            if not os.path.exists(critic_value_path(spec))]
    if not todo:
        print("all critic values already saved")
        return
    if live_session_running():
        sys.exit("a live session is running: not loading torch now")
    import torch
    sys.path.insert(0, ".")  # the repository root, for rlpd
    from rlpd.agent import RLPDAgent
    torch.set_num_threads(4)
    for spec in todo:
        layout = LAYOUTS[spec.task]
        obs = torch.as_tensor(read_buffer(spec.folder)[:layout.steps, :layout.obs].copy())
        value = np.zeros(len(obs), np.float32)
        for start in range(0, len(obs), BLOCK):
            agent = RLPDAgent.from_checkpoint(f"{spec.checkpoints}/step_{start:07d}.pt", torch.device("cpu"))
            with torch.no_grad():
                block = obs[start:start + BLOCK]
                value[start:start + BLOCK] = agent.critic(block, agent.actor.mode(block)).mean(0).flatten().numpy()
        path = critic_value_path(spec)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, value)
        print(f"{spec.person} {spec.task} {spec.method}: {len(value)} values, median {np.median(value):.2f}, "
              f"range {value.min():.2f} to {value.max():.2f}")


if __name__ == "__main__":
    main()
