"""Measures how often a corrector rescues a learner from the states where the
synthetic human takes over, rather than from fresh starts: the write-up's
calibration of the corrector on takeover states.

Each episode, a learner checkpoint (from early in a training run) acts with
sampled actions, as during training, until the progress gate fires; the
corrector then controls until the episode ends. Per corrector, reports the
share of episodes with a takeover, the share of takeovers that end in
success, and the mean steps from takeover to success. Episode e uses seed
--seed + e for the environment and the learner's sampling, so every corrector
faces the same learner trajectories up to its takeover.

Usage:
    python -m scripts.evaluate_takeovers --dataset=lift/ph --learner=<ckpt> \\
        --progress_reference=<ckpt> --corrector <ckpt> [<ckpt> ...] [--corrector_deterministic]
"""

import argparse
import csv
import os

import numpy as np
import torch

from rlpd.agent import RLPDAgent
from rlpd.env import download_dataset, read_env_args
from rlpd.human import HumanConfig, SyntheticHuman, critic_value
from rlpd.operator import load_corrector
from rlpd.train import TrainConfig, make_env


def rescue_rate(args, corrector_path: str) -> dict:
    device = torch.device("cpu")
    env = make_env(read_env_args(download_dataset(args.dataset)), TrainConfig(dataset=args.dataset))
    learner = RLPDAgent.from_checkpoint(args.learner, device)
    corrector = load_corrector(corrector_path, device)
    config = HumanConfig(
        corrector=(corrector_path,),
        gate="progress",
        intervention_rate=0.0,
        progress_reference=args.progress_reference,
        progress_threshold=args.progress_threshold,
        full_takeover_prob=1.0,  # the corrector keeps control once it takes over
        corrector_deterministic=args.corrector_deterministic,
        keyboard_threshold=args.keyboard_threshold,
        hold_steps=args.hold_steps,
    )
    value = critic_value(RLPDAgent.from_checkpoint(args.progress_reference, device))
    takeovers, rescues, steps_to_success = 0, 0, []
    for episode in range(args.episodes):
        seed = args.seed + episode
        torch.manual_seed(seed)
        human = SyntheticHuman(config, [corrector], np.random.default_rng(seed), value)
        observation, _ = env.reset(seed=seed)
        takeover_step = None
        done, step = False, 0
        while not done:
            action = human.act(observation)
            if action is None:
                action = learner.act(observation)
            elif takeover_step is None:
                takeover_step = step
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
        if takeover_step is not None:
            takeovers += 1
            if info["is_success"]:
                rescues += 1
                steps_to_success.append(step - takeover_step)
    env.close()
    return {
        "corrector": corrector_path,
        "deterministic": args.corrector_deterministic,
        "keyboard_threshold": args.keyboard_threshold,
        "hold_steps": args.hold_steps,
        "episodes": args.episodes,
        "takeover_share": takeovers / args.episodes,
        "rescue_rate": rescues / takeovers if takeovers else float("nan"),
        "rescue_se": float(np.sqrt(rescues / takeovers * (1 - rescues / takeovers) / takeovers)) if takeovers else float("nan"),
        "mean_steps_to_success": float(np.mean(steps_to_success)) if steps_to_success else float("nan"),
        "learner": args.learner,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--learner", required=True, help="checkpoint that acts until the takeover")
    parser.add_argument("--corrector", nargs="+", required=True)
    parser.add_argument("--progress_reference", required=True)
    parser.add_argument("--progress_threshold", type=float, default=-1.58)
    parser.add_argument("--corrector_deterministic", action="store_true", help="mean actions (default: sampled)")
    parser.add_argument("--keyboard_threshold", type=float, default=0.0, help="see HumanConfig")
    parser.add_argument("--hold_steps", type=int, default=1, help="see HumanConfig")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="", help="CSV to append results to")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    for path in args.corrector:
        row = rescue_rate(args, path)
        print(f"{path}: takeovers in {row['takeover_share']:.2f} of episodes, rescued {row['rescue_rate']:.2f} "
              f"(+- {row["rescue_se"]:.2f}), {row['mean_steps_to_success']:.0f} steps to success", flush=True)
        if args.out:
            new = not os.path.exists(args.out)
            with open(args.out, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
