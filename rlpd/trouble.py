"""A learned predictor of near-term trouble, for a robot that asks for help.

Trained online from what happens after each of the robot's own steps:
"trouble" if within the next `horizon` steps a human takes over (asked or
not) or the episode fails in the robot's hands, "fine" if it keeps control
for that long without failing or succeeds. A request the human ignores, after
which the robot carries on, is therefore a "fine" example, and a takeover the
robot did not ask for a "trouble" one it missed.

Every score is given before its outcome is known. That alone does not make
the scored steps an honest test: a warning makes the robot ask, asking
brings a takeover, and the takeover would count as the warning having been
right. So only steps the caller marks as judged enter the record: those of
episodes in which the predictor had no say. (It trains on every step.) It
keeps two records of `window` judged steps each, one per decision it may
take part in, earns a power from each separately, and loses it again if that
record slips:

  warns(score)   over the steps where the fixed rule had not fired: those it
                 scored at least this high were trouble at least
                 `warn_precision` of the time, and at least halfway between
                 how often such steps are trouble anyway and always; and
                 over that record, which must hold `min_support` steps of
                 each kind, it ranked trouble above fine at least
                 `min_ranking` of the time (early in training nearly every
                 step is followed by trouble, and a predictor that flags
                 everything must not count as right): ask before the fixed
                 rule would;
  clears(score)  over the steps where the fixed rule had fired: those it
                 scored at most this low were trouble at most `clear_rate`
                 of the time: drop the fixed rule's request.

Until a power is earned the matching test is never true.
"""
import collections
import math
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn


class TroublePredictor:
    def __init__(
        self,
        dim: int,
        capacity: int,
        device: torch.device,
        horizon: int = 40,
        window: int = 2000,
        warn_precision: float = 0.6,
        clear_rate: float = 0.05,
        min_support: int = 50,
        min_ranking: float = 0.7,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 0,
    ):
        if horizon < 1 or window < 2 * min_support or not 0 < clear_rate < warn_precision < 1:
            raise ValueError("need horizon >= 1, window >= 2 * min_support and 0 < clear_rate < warn_precision < 1")
        self.horizon, self.window = horizon, window
        self.warn_precision, self.clear_rate, self.min_support = warn_precision, clear_rate, min_support
        self.min_ranking = min_ranking
        self._batch_size = batch_size
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self._net = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        for layer in self._net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, generator=generator)
                nn.init.zeros_(layer.bias)
        self._net.to(device)
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=lr, weight_decay=1e-4)
        self._sampler = torch.Generator(device=device).manual_seed(seed)
        # Labelled steps, by label, for training.
        self._examples = {label: torch.zeros((capacity, dim), device=device) for label in (0, 1)}
        self._counts = {0: 0, 1: 0}
        # The robot's steps whose outcome is not known yet: (features, score, steps since, fixed rule fired, judged).
        self._pending = collections.deque()
        # (score, label) of the latest labelled steps, by whether the fixed rule had fired.
        self._records = {fired: collections.deque(maxlen=window) for fired in (False, True)}
        self.warn_above, self.clear_below = math.inf, -math.inf

    @torch.no_grad()
    def step(self, features: torch.Tensor, stuck: bool = False, judged: bool = True) -> float:
        """Scores the state of a step the robot is about to take (higher:
        more likely trouble) and remembers it until its outcome is known.
        stuck: the fixed rule has fired at this step. judged: the predictor
        has no say in this episode, so the step's outcome is a fair test of
        its score. Steps that have gone `horizon` steps without trouble
        become "fine"."""
        for entry in self._pending:
            entry[2] += 1
        while self._pending and self._pending[0][2] >= self.horizon:
            self._label(self._pending.popleft(), 0)
        score = float(self._net(features[None])[0, 0])
        self._pending.append([features, score, 0, stuck, judged])
        return score

    def takeover(self):
        """A human has taken over: the robot's steps still waiting were trouble."""
        self._resolve(1)

    def end_episode(self, failed: bool):
        """The episode ended in the robot's hands: its steps still waiting
        were trouble if it failed, fine if it succeeded."""
        self._resolve(int(failed))
        self._rate_record()

    def warns(self, score: float) -> bool:
        return score >= self.warn_above

    def clears(self, score: float) -> bool:
        return score <= self.clear_below

    def update(self) -> Optional[float]:
        """One training step on a batch with equal numbers of "trouble" and
        "fine" steps; nothing (None) until both kinds exist."""
        if min(self._counts.values()) == 0:
            return None
        half = self._batch_size // 2
        rows = [self._examples[label][torch.randint(self._counts[label], (half,), generator=self._sampler,
                                                    device=self._examples[label].device)] for label in (0, 1)]
        targets = torch.cat([torch.zeros(half), torch.ones(half)]).to(rows[0].device)
        loss = nn.functional.binary_cross_entropy_with_logits(self._net(torch.cat(rows)).squeeze(-1), targets)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        return float(loss.detach())

    def stats(self) -> Dict[str, float]:
        """Its record: the labelled steps so far, how well it ranks trouble
        above fine over both records (0.5: chance; NaN without both kinds),
        and whether each power is earned."""
        scores, labels = (np.concatenate(parts) for parts in zip(self._record_arrays(False), self._record_arrays(True)))
        return dict(
            trouble_steps=float(self._counts[1]), fine_steps=float(self._counts[0]),
            ranking=_ranking(scores, labels), warns=float(math.isfinite(self.warn_above)),
            clears=float(math.isfinite(self.clear_below)),
        )

    def _resolve(self, label: int):
        while self._pending:
            self._label(self._pending.popleft(), label)

    def _label(self, entry, label: int):
        features, score, _, stuck, judged = entry
        if self._counts[label] < len(self._examples[label]):
            self._examples[label][self._counts[label]] = features
            self._counts[label] += 1
        if judged:
            self._records[stuck].append((score, label))

    def _record_arrays(self, stuck: bool):
        if not self._records[stuck]:
            return np.zeros(0), np.zeros(0)
        scores, labels = zip(*self._records[stuck])
        return np.asarray(scores), np.asarray(labels, dtype=float)

    def _rate_record(self):
        """Sets the two thresholds from the records (see the module's
        docstring), each over at least min_support steps; otherwise that
        power is off."""
        self.warn_above, self.clear_below = math.inf, -math.inf
        scores, labels = self._record_arrays(True)  # the fixed rule had fired: may its request be dropped?
        if len(scores) >= self.min_support:
            counts = np.arange(1, len(scores) + 1)
            lowest_first = np.argsort(scores)
            rate = np.cumsum(labels[lowest_first]) / counts
            good = np.flatnonzero((rate <= self.clear_rate) & (counts >= self.min_support))
            if len(good):
                self.clear_below = float(scores[lowest_first][good[-1]])
        scores, labels = self._record_arrays(False)  # it had not: should the robot ask anyway?
        both_kinds = min(labels.sum(), len(labels) - labels.sum()) >= self.min_support
        if both_kinds and _ranking(scores, labels) >= self.min_ranking:
            counts = np.arange(1, len(scores) + 1)
            highest_first = np.argsort(-scores)
            precision = np.cumsum(labels[highest_first]) / counts
            needed = max(self.warn_precision, (1.0 + labels.mean()) / 2)
            # A score cannot both clear and warn. Clearing is held to the
            # stricter standard, so warnings start above what is cleared.
            good = np.flatnonzero((precision >= needed) & (counts >= self.min_support)
                                  & (scores[highest_first] > self.clear_below))
            if len(good):
                self.warn_above = float(scores[highest_first][good[-1]])


def _ranking(scores: np.ndarray, labels: np.ndarray) -> float:
    """The chance that a trouble step is scored above a fine one (AUC)."""
    positive = labels > 0
    if positive.all() or not positive.any():
        return float("nan")
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) / (positive.sum() * (~positive).sum()))
