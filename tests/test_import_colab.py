"""Checks that importing Colab results keeps crashed attempts out of runs/."""

import json
import os
import sys
import tarfile

from torch.utils.tensorboard import SummaryWriter

from scripts import import_colab_results


def _run(root, name, max_steps, checkpoint_steps=(), eval_steps=(), checkpoint_interval=20_000):
    path = os.path.join(root, "runs", name)
    os.makedirs(os.path.join(path, "checkpoints"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"max_steps": max_steps, "checkpoint_model": bool(checkpoint_steps),
                   "checkpoint_interval": checkpoint_interval}, f)
    for step in checkpoint_steps:
        open(os.path.join(path, "checkpoints", f"step_{step:07d}.pt"), "w").close()
    if eval_steps:
        writer = SummaryWriter(path)
        for step in eval_steps:
            writer.add_scalar("evaluation/success", 0.5, step)
        writer.close()


def test_crashed_attempts_go_to_killed_and_complete_runs_to_runs(tmp_path, monkeypatch):
    # Catches a crashed attempt (same name and seed as its rerun) landing in
    # runs/, where the comparison scripts would pick or average it.
    staging = tmp_path / "staging"
    _run(staging, "arm_lift_ph_s43_20261201-010000", 100_000, checkpoint_steps=(20_000,))  # crashed at 27k
    _run(staging, "arm_lift_ph_s43_20261201-030000", 100_000, checkpoint_steps=(20_000, 100_000))  # its rerun
    _run(staging, "pilot_lift_ph_s43_20261201-020000", 3_000, eval_steps=(1_500, 3_000))  # no final checkpoint
    os.makedirs(staging / "logs")
    (staging / "logs" / "arm_s43.log").write_text("Traceback ...")
    archive = tmp_path / "results.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "runs", arcname="runs")
        tar.add(staging / "logs", arcname="logs")
    runs = tmp_path / "runs"
    os.makedirs(runs)

    monkeypatch.setattr(sys, "argv", ["import", str(archive), "--runs", str(runs)])
    import_colab_results.main()

    assert sorted(p for p in os.listdir(runs) if not p.startswith("_")) == [
        "arm_lift_ph_s43_20261201-030000", "pilot_lift_ph_s43_20261201-020000"]
    assert os.listdir(runs / "_killed") == ["arm_lift_ph_s43_20261201-010000"]
    assert (runs / "_local_logs" / "colab" / "results" / "logs" / "arm_s43.log").exists()


def test_dry_run_moves_nothing(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    _run(staging, "arm_lift_ph_s43_20261201-010000", 100_000, checkpoint_steps=(100_000,))
    archive = tmp_path / "results.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(staging / "runs", arcname="runs")
    runs = tmp_path / "runs"
    os.makedirs(runs)
    monkeypatch.setattr(sys, "argv", ["import", str(archive), "--runs", str(runs), "--dry-run"])
    import_colab_results.main()
    assert os.listdir(runs) == []
