"""Unpacks a results.tgz from scripts/colab_driver.sh / colab_monitor.sh into
runs/, keeping only complete runs where the comparison scripts look.

A run is complete if it saved its final checkpoint (step_<max_steps>.pt) or,
when it does not checkpoint at max_steps, logged an evaluation at max_steps.
Incomplete runs (a crash, or a time limit) go to runs/_killed/, which the
comparison scripts do not search, so a crashed attempt and its rerun (same
name and seed, different start time) are never averaged together. The VM's
job logs go to runs/_local_logs/colab/<archive name>/. Two complete runs
with the same name and seed are reported, not resolved.

Usage: python -m scripts.import_colab_results results.tgz [--runs runs] [--dry-run]
"""

import argparse
import collections
import json
import os
import re
import shutil
import tarfile
import tempfile

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def is_complete(run_dir: str) -> bool:
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    max_steps = config["max_steps"]
    if config.get("checkpoint_model") and max_steps % config.get("checkpoint_interval", 1) == 0:
        return os.path.exists(os.path.join(run_dir, "checkpoints", f"step_{max_steps:07d}.pt"))
    events = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    events.Reload()
    if "evaluation/success" not in events.Tags()["scalars"]:
        return False
    return any(e.step >= max_steps for e in events.Scalars("evaluation/success"))


def run_key(name: str):
    """(run name, seed) from a folder name <run_name>_<task>_<quality>_s<seed>_<time>."""
    match = re.fullmatch(r"(.+)_[a-z]+_[a-z]+_s(\d+)_\d{8}-\d{6}", name)
    return (match.group(1), int(match.group(2))) if match else (name, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    label = os.path.basename(args.archive).split(".")[0]
    with tempfile.TemporaryDirectory() as staging:
        with tarfile.open(args.archive) as tar:
            tar.extractall(staging, filter="data")
        complete, incomplete, skipped = [], [], []
        for name in sorted(os.listdir(os.path.join(staging, "runs"))):
            path = os.path.join(staging, "runs", name)
            if not os.path.isdir(path):
                continue
            if not os.path.exists(os.path.join(path, "config.json")):
                skipped.append(name)  # not a training run, e.g. an uploaded corrector's checkpoints
                continue
            (complete if is_complete(path) else incomplete).append(name)
        by_key = collections.defaultdict(list)
        for name in complete:
            by_key[run_key(name)].append(name)
        duplicates = {key: names for key, names in by_key.items() if len(names) > 1}
        existing = [n for n in complete if os.path.exists(os.path.join(args.runs, n))]

        print(f"{len(complete)} complete, {len(incomplete)} incomplete (to {args.runs}/_killed)")
        for name in incomplete:
            print("  incomplete:", name)
        for name in skipped:
            print("  skipped, not a training run:", name)
        for key, names in duplicates.items():
            print("  DUPLICATE complete runs for", key, names)
        for name in existing:
            print("  already in runs/, skipped:", name)
        if args.dry_run:
            return
        os.makedirs(os.path.join(args.runs, "_killed"), exist_ok=True)
        for name in complete:
            if name not in existing:
                shutil.move(os.path.join(staging, "runs", name), os.path.join(args.runs, name))
        for name in incomplete:
            target = os.path.join(args.runs, "_killed", name)
            if not os.path.exists(target):
                shutil.move(os.path.join(staging, "runs", name), target)
        if os.path.isdir(os.path.join(staging, "logs")):
            log_dir = os.path.join(args.runs, "_local_logs", "colab", label)
            os.makedirs(os.path.dirname(log_dir), exist_ok=True)
            shutil.copytree(staging, log_dir, ignore=shutil.ignore_patterns("runs"), dirs_exist_ok=True)


if __name__ == "__main__":
    main()
