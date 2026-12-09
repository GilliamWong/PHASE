"""How noisy is the robot's action, per output?  python noise_check.py RUN STEP   (run from the code folder)
Standard deviation of each action output before squashing, on the robot's own steps of the 2,000 steps before STEP."""
import glob, sys
import numpy as np, torch
sys.path.insert(0, ".")
from rlpd.agent import RLPDAgent
run, step = sys.argv[1], int(sys.argv[2])
agent = RLPDAgent.from_checkpoint(f"{run}/checkpoints/step_{step:07d}.pt", torch.device("cpu")); o, a = agent.obs_dim, agent.action_dim
files = sorted(glob.glob(run + "/buffer/step_*.pt")); rows = torch.cat([torch.load(f, map_location="cpu") for f in files])
rows = rows[max(0, step - 2000):step]; rows = rows[rows[:, o + a + 2] == 0]
with torch.no_grad():
    mean, std = agent.actor(rows[:, :o])
    torch.manual_seed(0); sample = torch.tanh(mean + std * torch.randn_like(mean)); mode = torch.tanh(mean)
import json
intended = bool(json.load(open(run + "/config.json")).get("gripper_intended"))
flip = 0.0 if intended else float(((sample[:, -1] > 0) != (mode[:, -1] > 0)).float().mean())  # --gripper_intended sends the intended side
s = std.mean(0).numpy()
rotation = f", rotation {s[3:6].mean():.2f}" if a == 7 else ""
print(f"{run[-44:]:44s} @{step:>6d}: std arm {s[:3].mean():.2f}{rotation}, gripper {s[-1]:.2f} | gripper command sent opposite to intended {flip:.1%} of steps"
      f"{' (intended gripper sent)' if intended else ''} | arm move off intended by {(sample[:, :3] - mode[:, :3]).abs().mean():.2f} (of 1.0)")
