"""Where a meta-learned run clones and shapes: its allocator's BC weight on
each human action, and (with --meta_shaping) its shaping scale c(s), grouped
by PHASE's notion of where a state is.

For each run (python -m scripts.analyze_meta_weights runs/<glob>), loads the
final checkpoint and saved buffer, and rebuilds what PHASE knew at the end of
training: D_good (the demos plus the robot-controlled states after the last
takeover of each successful episode) and, for --shape_all_interventions
runs, the shaping support (every state after a takeover). The support of
runs labelled by a PHASE rule is not rebuilt, so their Phi-based rows are
skipped. Then prints, over the intervention rows:
  - the BC weight by PHASE label (recovery = 1, cruise = 0), when the run has
    PHASE labels;
  - the BC weight by distance to D_good, in multiples of epsilon (near < 1);
  - the shaping scale over all buffer states, by Phi(s) bin, with its spread;
  - with --bc_progress, the robot's own progress moves it clones: their share
    of all BC weight, their weight by where the move led (closer to D_good,
    or closer only to human-visited states) and by distance to D_good;
  - for meta runs, the BC weight against the critic's advantage of the
    cloned action (Q of it minus Q of the policy's mean action, averaged
    over the critics), human and robot rows separately: does the allocator
    follow the advantage, or clone at full strength regardless?
Needs runs made with --checkpoint_model --checkpoint_buffer. CPU only.
"""
import argparse
import dataclasses
import glob
import json
import os

import numpy as np
import torch

from rlpd.agent import RLPDAgent
from rlpd.data import TransitionBuffer, load_demo_buffer
from rlpd.env import download_dataset
from rlpd.phase import Phase, PhaseConfig

DISTANCE_BINS = [0.0, 1.0, 2.0, 4.0, np.inf]  # multiples of epsilon
PHI_BINS = [0.0, 0.01, 0.1, 0.5, 1.0001]


def load_run(run_dir, device):
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    checkpoint = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "step_*.pt")))[-1]
    agent = RLPDAgent.from_checkpoint(checkpoint, device)
    parts = sorted(glob.glob(os.path.join(run_dir, "buffer", "step_*.pt")))
    rows = torch.cat([torch.load(p, map_location=device) for p in parts])
    return config, agent, rows


def build_phase(config, rows, buffer_split, device):
    """PHASE as it stood at the end of training (see the module docstring)."""
    demos = load_demo_buffer(
        download_dataset(config["dataset"]), config["success_reward"], device, config["num_demos"],
        as_interventions=config["demos_as_interventions"],
    )
    demo_batch = demos.split(demos.rows[: len(demos)])
    new_demo = torch.ones_like(demo_batch.masks, dtype=torch.bool)
    new_demo[1:] = (demo_batch.masks[:-1] == 0) | (
        demo_batch.next_observations[:-1] != demo_batch.observations[1:]
    ).any(dim=-1)
    fields = {f.name for f in dataclasses.fields(PhaseConfig)}
    phase_config = PhaseConfig(**{k: v for k, v in config.items() if k in fields})
    phase_config = dataclasses.replace(phase_config, phase=True)
    phase = Phase(
        phase_config, task=config["dataset"].split("/")[0], demo_observations=demo_batch.observations,
        capacity=len(rows) + 1, discount=config["discount"], demo_ids=new_demo.cumsum(0),
    )
    batch = buffer_split(rows)
    # Episodes end at a termination (mask 0) or where a row does not continue
    # the previous one (a truncation). As in training, a terminated episode
    # adds the robot's states after its last takeover to D_good.
    ends = (batch.masks == 0) | torch.cat([
        (batch.next_observations[:-1] != batch.observations[1:]).any(-1), torch.ones(1, dtype=torch.bool)
    ])
    start = 0
    for end in torch.nonzero(ends).flatten().tolist():
        if batch.masks[end] == 0:
            episode = slice(start, end + 1)
            human = torch.nonzero(batch.interventions[episode] > 0).flatten()
            after = start + (int(human[-1]) + 1 if len(human) else 0)
            if after <= end:
                phase.add_good(batch.observations[after : end + 1].cpu().numpy())
        start = end + 1
    has_support = config.get("shape_all_interventions", False)
    if has_support:
        human = batch.interventions > 0
        phase.support.add(phase.features(batch.next_observations[human]))
    return phase, has_support


def by_advantage(name, weights, advantages):
    """Weight by advantage quintile, the share of rows with positive
    advantage, and the rank correlation of weight with advantage."""
    if len(weights) < 50:
        return
    rank = lambda x: x.argsort().argsort().float()
    corr = torch.corrcoef(torch.stack([rank(weights), rank(advantages)]))[0, 1]
    print(f"   {name}: advantage > 0 on {float((advantages > 0).float().mean()):.2f} of rows; "
          f"rank correlation of weight with advantage {float(corr):.2f}")
    edges = torch.quantile(advantages, torch.linspace(0, 1, 6))
    for i in range(5):
        inside = (advantages >= edges[i]) & ((advantages < edges[i + 1]) if i < 4 else (advantages <= edges[i + 1]))
        w = weights[inside]
        print(f"     advantage [{edges[i]:+7.3f},{edges[i + 1]:+7.3f}]: n={int(inside.sum()):6d} weight mean {w.mean():6.2f} "
              f"median {w.median():6.2f}, at >= 90% of max {float((w >= 0.9 * w.new_tensor(MAX_WEIGHT[0])).float().mean()):.2f}")


MAX_WEIGHT = [20.0]


def grouped(values, keys, bins):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        inside = (keys >= lo) & (keys < hi)
        if inside.any():
            v = values[inside]
            out.append(f"[{lo:g},{hi:g}): n={int(inside.sum()):6d} mean {v.mean():6.2f} median {v.median():6.2f}")
    return out


def analyze(run_dir, device):
    config, agent, rows = load_run(run_dir, device)
    if agent.allocator is None and agent.config.bc_weighting != "progress":
        print(f"{run_dir}: not a meta-weighted or progress run, skipped")
        return
    # Only its row layout is used, to split saved rows into fields.
    split = TransitionBuffer(agent.obs_dim, agent.action_dim, 1, device).split
    batch = split(rows)
    phase, has_support = build_phase(config, rows, split, device)
    if agent.shaping_net is not None:
        agent.potential = phase.potential if has_support else None
    if agent.shaping_net is not None or agent.config.allocator_dgood_input:
        agent.region = phase.good_distance
    progress = agent.config.bc_progress or agent.config.bc_weighting == "progress"
    if progress or agent.config.allocator_dgood_input or agent.config.allocator_progress_input:
        # The allocator's closeness inputs.
        agent.closeness, agent.good_closeness = phase.closeness, phase.good_closeness
    if progress:
        agent.demo_rows = 0  # saved buffer rows are all online
        if agent.allocator is not None:
            agent.meta_updates.fill_(10**9)  # past any warm-up, as at the end of training
    human = batch.interventions > 0
    human_rows = rows[human]
    MAX_WEIGHT[0] = agent.config.bc_weight_max
    print(f"== {os.path.basename(run_dir)}: {int(human.sum())} intervention rows, "
          f"D_good {len(phase.good)} states, epsilon {phase.epsilon:.3f}")
    needs_potential = agent.shaping_net is not None and agent.config.meta_hints
    if needs_potential and agent.potential is None:
        print("   (allocator needs Phi(s), whose support was not rebuilt; BC weights skipped)")
    else:
        with torch.no_grad():
            weights = torch.cat([agent.bc_weights(split(chunk)) for chunk in human_rows.split(4096)])
        human_batch = split(human_rows)
        if human_batch.bc.any():
            for label, name in ((1.0, "recovery (PHASE clones)"), (0.0, "cruise (PHASE shapes)")):
                w = weights[human_batch.bc == label]
                if len(w):
                    print(f"   BC weight, {name:24s} n={len(w):6d} mean {w.mean():6.2f} median {w.median():6.2f} "
                          f"above 1: {(w > 1).float().mean():.2f}")
        if agent.allocator is not None:
            advantage = torch.cat([agent._advantages(split(c)).mean(0) for c in human_rows.split(4096)])
            by_advantage("human rows", weights, advantage)
        distance = torch.cat([phase.good.min_distance(phase.features(c)) for c in human_batch.observations.split(4096)])
        print("   BC weight by distance to D_good (x epsilon):")
        for line in grouped(weights, distance / phase.epsilon, DISTANCE_BINS):
            print("     " + line)
        if progress:
            robot_rows = rows[~human]
            with torch.no_grad():
                robot_weights, human_gains, good_gains, robot_distance = [], [], [], []
                for chunk in robot_rows.split(4096):
                    chunk_batch = split(chunk)
                    robot_weights.append(agent.bc_weights(chunk_batch))
                    gains = agent._progress_gains(chunk_batch)
                    human_gains.append(gains[0])
                    good_gains.append(gains[1])
                    robot_distance.append(phase.good.min_distance(phase.features(chunk_batch.observations)))
            robot_w, human_gain, good_gain = torch.cat(robot_weights), torch.cat(human_gains), torch.cat(good_gains)
            robot_distance = torch.cat(robot_distance)
            margin = agent.config.progress_margin
            cloned = robot_w > 0
            total = robot_w.sum() + weights.sum()
            print(f"   robot progress moves: {int(cloned.sum())} of {len(robot_w)} robot rows eligible; "
                  f"share of all BC weight {float(robot_w.sum() / total):.2f}")
            toward_good = good_gain > margin
            only_human = (human_gain > margin) & ~toward_good
            for mask, name in ((cloned & toward_good, "closer to D_good"), (cloned & only_human, "closer only to human states")):
                w = robot_w[mask]
                if len(w):
                    print(f"   robot BC weight, {name:28s} n={len(w):6d} mean {w.mean():6.2f} median {w.median():6.2f} "
                          f"share of robot weight {float(w.sum() / robot_w.sum()):.2f}")
            if agent.allocator is not None:
                eligible_rows = robot_rows[cloned]
                advantage = torch.cat([agent._advantages(split(c)).mean(0) for c in eligible_rows.split(4096)])
                by_advantage("robot progress rows", robot_w[cloned], advantage)
            print("   robot BC weight by distance to D_good (x epsilon):")
            for line in grouped(robot_w[cloned], robot_distance[cloned] / phase.epsilon, DISTANCE_BINS):
                print("     " + line)
    if agent.shaping_net is not None and has_support:
        with torch.no_grad():
            states = batch.observations
            phi = torch.cat([phase.potential(c) for c in states.split(4096)])
            scales = torch.cat([agent._shaping_scales(s, p) for s, p in zip(states.split(4096), phi.split(4096))])
        print(f"   shaping scale c(s) over all {len(states)} states: mean {scales.mean():.4f} std {scales.std():.4f} "
              f"min {scales.min():.4f} max {scales.max():.4f}")
        for line in grouped(scales, phi, PHI_BINS):
            print("     Phi " + line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for pattern in args.runs:
        for run_dir in sorted(glob.glob(pattern)):
            analyze(run_dir, torch.device("cpu"))


if __name__ == "__main__":
    main()
