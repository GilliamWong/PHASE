"""Behavior-clones one operator's demonstrations from a Robomimic multi-human
(MH) dataset into an RLPD actor, to act as a simulated human corrector.

The MH datasets label each demo by operator ("better_operator_1" ...
"worse_operator_2", 50 demos each) and by quality group ("better", "okay",
"worse", 100 each), with "<mask>_train" / "<mask>_valid" splits. A cloned
operator keeps real teleoperation style (noise, speed, mistakes, its own way
of solving the task), which the RL-trained correctors lack; the idea of
distilling recorded human behavior into a simulated human follows
i-Sim2Real (Abeyruwan et al., 2022).

The actor is trained by log-likelihood on the "<filter>_train" demos, so its
std learns the operator's spread; use it with --no-corrector_deterministic to
keep that spread. Checkpoints are saved every --checkpoint_interval steps and
picked by success (scripts/evaluate_checkpoints.py --stochastic), not by
validation log-likelihood: saturated gripper actions (exactly +-1) have
log-densities near +11, so a few badly fit validation states dominate it.
validation.csv also logs the validation MSE of the mean action.

Usage: python -m scripts.train_operator_bc --dataset=lift/mh --filter=better_operator_1
Writes runs/<run name>/: config.json, checkpoints/step_<step>.pt (loadable as
--corrector) and validation.csv.
"""

import argparse
import csv
import json
import os

import torch

from rlpd.agent import AgentConfig, RLPDAgent
from rlpd.data import load_demo_buffer
from rlpd.env import download_dataset


def validation_metrics(agent: RLPDAgent, observations, actions) -> dict:
    with torch.no_grad():
        log_probs = agent.actor.log_prob(observations, actions, agent.config.bc_action_eps)
        _, std = agent.actor(observations)
        mean_action = agent.actor.mode(observations)
    return {
        "valid_loss": -log_probs.mean().item(),
        "valid_median_loss": -log_probs.median().item(),
        "valid_mse": ((mean_action - actions) ** 2).sum(-1).mean().item(),
        "valid_mean_log_std": std.log().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="a multi-human dataset, e.g. lift/mh")
    parser.add_argument(
        "--filter", required=True,
        help="an operator or group mask, e.g. better_operator_1; 'all' pools every operator's demos",
    )
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--checkpoint_interval", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log_dir", default="runs")
    parser.add_argument("--run_name", default="", help="default: operator_bc_<filter>_<task>_<quality>")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)  # small networks: the CPU is enough
    device = torch.device("cpu")
    path = download_dataset(args.dataset)
    splits = {}
    for split in ("train", "valid"):
        # The datasets' own "train"/"valid" masks cover every operator.
        mask = split if args.filter == "all" else f"{args.filter}_{split}"
        buffer = load_demo_buffer(path, 10.0, device, filter_key=mask)
        splits[split] = buffer.split(buffer.rows[: len(buffer)])
    train, valid = splits["train"], splits["valid"]

    obs_dim, action_dim = train.observations.shape[1], train.actions.shape[1]
    agent = RLPDAgent(obs_dim, action_dim, AgentConfig(), device)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.lr)

    run_name = args.run_name or f"operator_bc_{args.filter}_{args.dataset.replace('/', '_')}"
    run_dir = os.path.join(args.log_dir, run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "train_transitions": len(train.rewards), "valid_transitions": len(valid.rewards)}, f, indent=2)

    rows = []
    for step in range(1, args.steps + 1):
        index = torch.randint(len(train.rewards), (args.batch_size,))
        loss = -agent.actor.log_prob(
            train.observations[index], train.actions[index], agent.config.bc_action_eps
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % args.eval_interval == 0:
            rows.append({"step": step, "train_loss": loss.item(),
                         **validation_metrics(agent, valid.observations, valid.actions)})
        if step % args.checkpoint_interval == 0:
            torch.save(
                {"step": step, **agent.checkpoint()},
                os.path.join(run_dir, "checkpoints", f"step_{step:07d}.pt"),
            )

    with open(os.path.join(run_dir, "validation.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    last = rows[-1]
    print(f"{run_name}: {len(train.rewards)} train / {len(valid.rewards)} valid transitions; "
          f"final valid MSE {last['valid_mse']:.3f}, median loss {last['valid_median_loss']:.2f}, "
          f"mean log std {last['valid_mean_log_std']:.2f}")


if __name__ == "__main__":
    main()
