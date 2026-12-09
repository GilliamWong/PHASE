"""A state-based stand-in for Reward-DAgger's progress model, and its gate.

Reward-DAgger (Li, Korkmaz and Biyik, arXiv 2610.04054, 2026) asks for help
when a pretrained progress model's estimate stops rising. Its model,
Robometer-4B, reads camera images and the task's instruction; these tasks run
on low-dimensional states, so ProgressModel stands in for it: a small network
trained once, before any live step, to map a state's task features (those of
rlpd.phase.TASK_FEATURES: object-minus-gripper vector, gripper width, object
position; no orientation) to how far through its demonstration the state is,
from 0 at the first step to 1 at the last. It is frozen afterwards, as
Robometer is during a run.

SpearmanGate is the paper's rule (Eqs. 2-4), unchanged: over the last
`short` estimates, the rank correlation with time is below `tau_short` and the
estimate has dropped at least `drop_min` below the window's maximum; or over
the last `long` estimates, the rank correlation is below `tau_long`. Each part
waits until its window is full.
"""

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from rlpd.phase import TASK_FEATURES


class ProgressModel(nn.Module):
    """Task progress in [0, 1] from a state."""

    def __init__(self, task: str, feature_mean: torch.Tensor, feature_std: torch.Tensor, hidden: int = 256):
        super().__init__()
        self.task = task
        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_std", feature_std)
        dim = feature_mean.shape[-1]
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = (TASK_FEATURES[self.task](observations) - self.feature_mean) / self.feature_std
        return torch.sigmoid(self.net(features))[..., 0]


def demo_progress(observations: torch.Tensor, next_observations: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Each demo step's place in its demo, from 0 (first step) to 1 (last). Demos are stored in order; one
    starts after a terminal step or wherever a step does not continue the previous one."""
    new_demo = torch.ones_like(masks, dtype=torch.bool)
    new_demo[1:] = (masks[:-1] == 0) | (next_observations[:-1] != observations[1:]).any(dim=-1)
    demo_id = torch.cumsum(new_demo.long(), 0) - 1
    starts = torch.nonzero(new_demo).flatten()
    lengths = torch.bincount(demo_id)
    position = torch.arange(len(masks), device=masks.device) - starts[demo_id]
    return position.float() / (lengths[demo_id] - 1).clamp(min=1).float()


def fit_progress_model(task: str, observations: torch.Tensor, next_observations: torch.Tensor, masks: torch.Tensor,
                       steps: int = 4000, batch_size: int = 1024, seed: int = 0) -> ProgressModel:
    """Trains a ProgressModel on demos (tensors on one device, in demo order) and returns it frozen. The same
    demos and seed give the same model whatever the caller's random state."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    targets = demo_progress(observations, next_observations, masks)
    features = TASK_FEATURES[task](observations)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ProgressModel(task, features.cpu().mean(0), features.cpu().std(0).clamp(min=1e-6))
    model = model.to(observations.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        index = torch.randint(len(observations), (batch_size,), generator=generator).to(observations.device)
        loss = ((model(observations[index]) - targets[index]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.requires_grad_(False)
    return model.eval()


def rank_trend(windows: np.ndarray) -> np.ndarray:
    """Spearman's rank correlation of each row of windows with time (ties ranked by their average, as the
    paper's Spearman correlation does); 0 for a constant row, where it is undefined."""
    ranks = rankdata(windows, axis=-1)
    ranks = ranks - ranks.mean(-1, keepdims=True)
    time = np.arange(windows.shape[-1]) - (windows.shape[-1] - 1) / 2
    spread = np.sqrt((ranks ** 2).sum(-1) * (time ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (ranks * time).sum(-1) / spread
    return np.where(spread > 0, rho, 0.0)


class SpearmanGate:
    """Reward-DAgger's request rule over one episode's progress estimates (see the module docstring)."""

    def __init__(self, short: int, tau_short: float, drop_min: float, long: int, tau_long: float):
        if not 0 < short < long or not tau_short < tau_long:
            raise ValueError("the gate needs 0 < short < long and tau_short < tau_long")
        self.short, self.tau_short, self.drop_min, self.long, self.tau_long = short, tau_short, drop_min, long, tau_long
        self.reset()

    def reset(self):
        self._progress = []

    @staticmethod
    def _trend(window) -> float:
        return float(rank_trend(np.asarray(window)[None])[0])

    def step(self, progress: float) -> bool:
        """Records this step's estimate; True when the rule fires."""
        self._progress.append(float(progress))
        fires = False
        if len(self._progress) >= self.short:
            window = self._progress[-self.short:]
            fires = self._trend(window) < self.tau_short and max(window) - window[-1] >= self.drop_min
        if not fires and len(self._progress) >= self.long:
            fires = self._trend(self._progress[-self.long:]) < self.tau_long
        return fires
