"""Clones one Robomimic multi-human operator (or a group, or 'all') into a
recurrent policy (rlpd/operator.py: LSTM + Gaussian mixture, Robomimic's
BC-RNN), as a simulated human corrector; see scripts/train_operator_bc.py
for the MLP version and the dataset's operator masks.

Trains by log-likelihood on random windows of --horizon consecutive steps
within single "<filter>_train" demos. Checkpoints (every
--checkpoint_interval steps) load as --corrector; pick one by its rescue
rate (scripts/evaluate_takeovers.py).

Usage: python -m scripts.train_operator_rnn --dataset=can/mh --filter=better_operator_1
Writes runs/<run name>/: config.json, checkpoints/step_<step>.pt, validation.csv.
"""

import argparse
import csv
import dataclasses
import json
import os

import torch

from rlpd.data import load_demo_buffer
from rlpd.env import download_dataset
from rlpd.operator import OperatorConfig, RNNOperator


def windows(split, horizon: int):
    """Observations and actions, and the start indices of every window of
    horizon steps that lies within one demo."""
    new_demo = torch.ones_like(split.masks, dtype=torch.bool)
    new_demo[1:] = (split.masks[:-1] == 0) | (split.next_observations[:-1] != split.observations[1:]).any(-1)
    demo = new_demo.cumsum(0)
    last = len(demo) - horizon
    starts = torch.nonzero(demo[: last + 1] == demo[horizon - 1 :]).flatten()
    return split.observations, split.actions, starts


def batch(observations, actions, starts, horizon: int, size: int):
    picked = starts[torch.randint(len(starts), (size,))]
    index = picked[:, None] + torch.arange(horizon)
    return observations[index], actions[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--filter", required=True, help="an operator or group mask, or 'all'")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--checkpoint_interval", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log_dir", default="runs")
    parser.add_argument("--run_name", default="", help="default: operator_rnn_<filter>_<task>_<quality>")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    path = download_dataset(args.dataset)
    data = {}
    for split in ("train", "valid"):
        mask = split if args.filter == "all" else f"{args.filter}_{split}"
        buffer = load_demo_buffer(path, 10.0, device, filter_key=mask)
        data[split] = windows(buffer.split(buffer.rows[: len(buffer)]), args.horizon)

    obs_dim, action_dim = data["train"][0].shape[1], data["train"][1].shape[1]
    operator = RNNOperator(obs_dim, action_dim, OperatorConfig(horizon=args.horizon))
    optimizer = torch.optim.Adam(operator.parameters(), lr=args.lr)
    run_name = args.run_name or f"operator_rnn_{args.filter}_{args.dataset.replace('/', '_')}"
    run_dir = os.path.join(args.log_dir, run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "operator": dataclasses.asdict(operator.config),
                   "train_windows": len(data["train"][2]), "valid_windows": len(data["valid"][2])}, f, indent=2)

    valid_obs, valid_act = batch(*data["valid"], args.horizon, 2000)  # a fixed validation sample
    rows = []
    for step in range(1, args.steps + 1):
        observations, actions = batch(*data["train"], args.horizon, args.batch_size)
        dist, _ = operator.distribution(observations)
        loss = -dist.log_prob(actions).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(operator.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_interval == 0:
            with torch.no_grad():
                valid_dist, _ = operator.distribution(valid_obs)
                valid_loss = -valid_dist.log_prob(valid_act).mean().item()
                valid_mse = ((valid_dist.mean - valid_act) ** 2).sum(-1).mean().item()
            rows.append({"step": step, "train_loss": loss.item(), "valid_loss": valid_loss, "valid_mse": valid_mse})
        if step % args.checkpoint_interval == 0:
            torch.save({"step": step, **operator.checkpoint()},
                       os.path.join(run_dir, "checkpoints", f"step_{step:07d}.pt"))

    with open(os.path.join(run_dir, "validation.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{run_name}: {len(data['train'][2])} train windows; final train loss {rows[-1]['train_loss']:.2f}, "
          f"valid loss {rows[-1]['valid_loss']:.2f}, valid MSE {rows[-1]['valid_mse']:.3f}")


if __name__ == "__main__":
    main()
